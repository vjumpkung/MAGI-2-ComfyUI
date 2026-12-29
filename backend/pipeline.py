"""Execution stages for MAGI-2 W4A8 streaming (shared by ComfyUI nodes and cli_test.py)."""

from __future__ import annotations

import gc
import hashlib
import importlib.machinery
import math
import os
import re
try:
    import resource
except ImportError:
    resource = None  # Windows
import sys
import tempfile
import time
import types
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageDraw

from .paths import find_audio_stats, find_tokenizer_dir
from .prompt_format import maybe_render_enhancer_json, normalize_r2v_tags
from .qwen_w4a8 import W4A8JointTextEncoder, install_feature_capture
from .w4a8_ops import (
    StreamingMagi2Wrapper,
    attention_with_sinks_sdpa,
    chunked_hyper_post,
    chunked_hyper_pre,
    chunked_post_adapter_forward,
    chunked_pre_adapter_forward,
)

normalize_r2v_prompt = normalize_r2v_tags

VRAM_PRESETS = [
    "Auto (Detect GPU)",
    "8-12 GB (Ultra Low VRAM)",
    "16 GB (Low VRAM)",
    "24 GB (Balanced)",
    "32 GB (Fast)",
    "Manual",
]


@dataclass(frozen=True)
class SwapConfig:
    """Memory, streaming, and kernel settings passed from MAGI2W4A8BlockSwap to Loader."""

    vram_preset: str = "Auto (Detect GPU)"
    experts_per_batch: int = 64
    token_chunk: int = 1024
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: float = 0.0
    vram_cache_gb: float = 0.0
    direct_io: bool = True


def _sdpa_flash_attn_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale=None, **kwargs
) -> torch.Tensor:
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        scale=softmax_scale, enable_gqa=(q.shape[2] != k.shape[2]),
    )
    return out.transpose(1, 2)


def ensure_magi2_imports(magi2_code_dir: Path | str) -> None:
    """Add ``SandAI-org/MAGI-2`` to sys.path and shim flash_attn with exact SDPA LSE sinks."""
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    code_dir = str(Path(magi2_code_dir).expanduser().resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    injected_stub = False
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            stub = types.ModuleType("flash_attn")
            stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
            stub.flash_attn_func = _sdpa_flash_attn_func
            sys.modules["flash_attn"] = stub
            injected_stub = True
    try:
        import inference.model.magi2 as magi2_mod  # type: ignore
        import inference.model.ear_vae as ear_vae_mod  # type: ignore
    finally:
        if injected_stub:
            sys.modules.pop("flash_attn", None)

    if not getattr(magi2_mod, "_magi2_w4a8_sinks_patched", False):
        if injected_stub or getattr(sys.modules.get("flash_attn"), "flash_attn_func", None) is None:
            magi2_mod.attention_with_sinks = attention_with_sinks_sdpa
            ear_vae_mod.flash_attn_func = _sdpa_flash_attn_func
        from .attention import dispatch
        magi2_mod.attention_with_sinks = dispatch(magi2_mod.attention_with_sinks)
        magi2_mod._magi2_w4a8_sinks_patched = True

    if not getattr(magi2_mod, "_magi2_w4a8_mhc_patched", False):
        magi2_mod.HyperConnection.post = staticmethod(chunked_hyper_post)
        magi2_mod.HyperConnection.pre = chunked_hyper_pre
        magi2_mod._magi2_w4a8_mhc_patched = True

    if not getattr(magi2_mod, "_magi2_w4a8_adapter_patched", False):
        magi2_mod.PreAdapter.forward = chunked_pre_adapter_forward
        magi2_mod.PostAdapter.forward = chunked_post_adapter_forward
        magi2_mod._magi2_w4a8_adapter_patched = True


def _get_comfy_mm():
    try:
        import comfy.model_management as mm  # type: ignore

        return mm
    except ImportError:
        return None


def get_device() -> torch.device:
    mm = _get_comfy_mm()
    if mm is not None:
        return mm.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_interrupted() -> None:
    mm = _get_comfy_mm()
    if mm is not None:
        mm.throw_exception_if_processing_interrupted()


def free_memory(device: torch.device, unload_models: bool = True) -> None:
    mm = _get_comfy_mm()
    if mm is not None:
        if unload_models:
            try:
                mm.unload_all_models()
            except Exception:
                pass
        try:
            mm.soft_empty_cache()
        except Exception:
            pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def mem_str(device: torch.device) -> str:
    rss_gib = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_gib = int(line.split()[1]) / (1024**2)
                    break
    except OSError:
        try:
            import psutil  # type: ignore

            rss_gib = psutil.Process().memory_info().rss / (1024**3)
        except Exception:
            pass
    peak_ram_gib = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)) if resource is not None else rss_gib
    if device.type == "cuda":
        cur_vram = torch.cuda.memory_allocated(device) / (1024**3)
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3)
        return f"VRAM={cur_vram:.2f}/{peak_vram:.2f} GiB (cur/peak) | RAM={rss_gib:.2f}/{peak_ram_gib:.2f} GiB (rss/peak)"
    return f"RAM={rss_gib:.2f}/{peak_ram_gib:.2f} GiB (rss/peak)"


def resolve_swap(swap: SwapConfig, device: torch.device) -> tuple[float, int, int, int]:
    """Return ``(vram_cache_gb, experts_per_batch, token_chunk, recommended_tile_size)``."""
    preset = swap.vram_preset
    if preset == "Manual":
        return float(swap.vram_cache_gb), int(swap.experts_per_batch), int(swap.token_chunk), 0
    if preset == "8-12 GB (Ultra Low VRAM)":
        return 0.0, 16, 512, 256
    if preset == "16 GB (Low VRAM)":
        return 0.0, 64, 512, 512
    if preset == "24 GB (Balanced)":
        return 14.0, 64, 1024, 512
    if preset == "32 GB (Fast)":
        return 21.0, 128, 1024, 0

    free_gb = 0.0
    if device.type == "cuda":
        mm = _get_comfy_mm()
        if mm is not None:
            try:
                free_gb = mm.get_free_memory(device) / (1024**3)
            except Exception:
                free_gb = 0.0
        if free_gb <= 0.0:
            try:
                free_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            except Exception:
                free_gb = 16.0
    if free_gb < 14.0:
        return 0.0, 16, 512, 256
    if free_gb < 20.0:
        return 0.0, 64, 512, 512
    if free_gb < 28.0:
        return 14.0, 64, 1024, 512
    if free_gb < 40.0:
        return 21.0, 128, 1024, 0
    return float(min(78, int(free_gb - 14))), 128, 1024, 0


_MAGI2_RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
_MAGI2_USER_PROMPT_LABEL = "User Prompt:"
_MAGI2_MAX_PROMPT_TOKENS = 16384


def _flatten_clip_tokens(tok_dict: dict) -> tuple[str, list]:
    key_name = next(iter(tok_dict))
    flat = [tok for chunk in tok_dict[key_name] for tok in chunk]
    return key_name, flat


def parse_prompt_batch(prompts_text: str, separator: str = "---") -> list[str]:
    """Split stacked multi-prompt text into 1..16 non-empty prompts."""
    if separator == "---":
        raw_parts = re.split(r"(?m)^\s*---+\s*$", prompts_text)
    elif separator == "blank_line":
        raw_parts = re.split(r"\r?\n\s*\r?\n+", prompts_text)
    elif separator == "newline":
        raw_parts = prompts_text.splitlines()
    else:
        raise ValueError(f"Unsupported prompt separator: {separator!r}")
    prompts = [p.strip() for p in raw_parts if p.strip()]
    if not prompts:
        raise ValueError("Prompt Batch requires at least 1 non-empty prompt.")
    if len(prompts) > 16:
        raise ValueError(f"Prompt Batch supports at most 16 prompts per run (got {len(prompts)}).")
    return prompts


def merge_conds(base: dict | None, extra: dict) -> dict:
    """Concatenate two MAGI2_COND dicts into a single multi-prompt cond (<= 16 clips)."""
    def _unpack(d: dict) -> tuple[list[torch.Tensor], list[str]]:
        texts = list(d.get("texts") or [d["text"]])
        prompts = list(d.get("prompts") or [d.get("prompt", "")] * len(texts))
        return texts, prompts

    texts: list[torch.Tensor] = []
    prompts: list[str] = []
    if base is not None:
        bt, bp = _unpack(base)
        texts.extend(bt)
        prompts.extend(bp)
    et, ep = _unpack(extra)
    texts.extend(et)
    prompts.extend(ep)
    if len(texts) > 16:
        raise ValueError(f"Merged prompt batch exceeds 16 clips (got {len(texts)}).")
    return {"text": texts[0], "texts": texts, "prompt": prompts[0], "prompts": prompts}


def encode_text_native_clip(clip, prompt: str, unload_after: bool = True) -> dict:
    """Encode prompt via a native ComfyUI CLIP (Load CLIP -> Qwen3.5-27B W4A8).

    Applies MAGI-2's exact chat prefix, BPE-isolated newline delimiter, layer -3
    (64-layer hidden_states[-3] == FEATURE_LAYER 61 without final norm), and
    prompt_start slicing.
    """
    for attr in ("clone", "tokenize", "encode_from_tokens"):
        if not callable(getattr(clip, attr, None)):
            raise TypeError(
                f"Expected a native ComfyUI CLIP object with .{attr}() "
                f"(connect Load CLIP with qwen3.5_27b_w4a8_int.safetensors)."
            )

    device = get_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    prompt, was_json = maybe_render_enhancer_json(prompt)
    if was_json:
        print("[MAGI2-W4A8] Rendered MAGI-2 enhancer JSON to official Markdown.", flush=True)

    prefix = f"<|im_start|>user\n{_MAGI2_RULES}{_MAGI2_USER_PROMPT_LABEL}"
    key_name, prefix_toks = _flatten_clip_tokens(clip.tokenize(prefix, skip_template=True))
    _, delim_toks = _flatten_clip_tokens(clip.tokenize("\n", skip_template=True))
    _, prompt_toks = _flatten_clip_tokens(clip.tokenize(prompt, skip_template=True)) if prompt else (key_name, [])
    if len(prompt_toks) > _MAGI2_MAX_PROMPT_TOKENS:
        raise ValueError(
            f"at most {_MAGI2_MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_toks)}"
        )
    _, suffix_toks = _flatten_clip_tokens(clip.tokenize("<|im_end|>\n", skip_template=True))

    tokens = {key_name: [prefix_toks + delim_toks + prompt_toks + suffix_toks]}
    prompt_start = len(prefix_toks) + len(delim_toks)

    c = clip.clone()
    c.clip_layer(-3)
    out = c.encode_from_tokens(tokens)
    cond = out[0] if isinstance(out, (tuple, list)) else out
    if cond.ndim == 2:
        feature = cond[prompt_start:].to(device="cpu", dtype=torch.bfloat16)
    else:
        feature = cond[0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)

    if feature.ndim != 2 or feature.shape[-1] != 5120:
        raise ValueError(
            f"MAGI-2 requires Qwen3.5-27B text features with hidden dim 5120, got {tuple(feature.shape)}. "
            "Load qwen3.5_27b_w4a8_int.safetensors in Load CLIP (type: stable_diffusion / default)."
        )
    if not torch.isfinite(feature).all():
        raise ValueError("the ComfyUI CLIP text encoder returned nonfinite features")

    stats = mem_str(device)
    if unload_after:
        free_memory(device, unload_models=True)
    print(
        f"[MAGI2-W4A8] Text encoded (ComfyUI CLIP): {tuple(feature.shape)} in {time.time() - t0:.1f}s | {stats}",
        flush=True,
    )
    return {"text": feature.contiguous(), "prompt": prompt}


def _load_bf16_text_encoder(text_encoder_path: Path, device: torch.device):
    """Build upstream's BF16 ``JointTextEncoder`` on any supported transformers version."""
    import transformers
    import inference.model.text_encoder as te_mod  # type: ignore

    # Upstream raises on any transformers mismatch, so relax its check only while constructing.
    validated_version = te_mod.TRANSFORMERS_VERSION
    te_mod.TRANSFORMERS_VERSION = transformers.__version__
    try:
        encoder = te_mod.JointTextEncoder(str(text_encoder_path), device=device, offload=True)
    finally:
        te_mod.TRANSFORMERS_VERSION = validated_version
    install_feature_capture(encoder.model, te_mod.FEATURE_LAYER)
    return encoder


def encode_text_batch(
    text_encoder_path: Path | None,
    prompts: list[str],
    code_dir: Path | None,
    tokenizer_override: str = "",
    clip=None,
) -> dict:
    """Encode 1..16 prompts in a single text-encoder load session (built-in W4A8 or native ComfyUI CLIP)."""
    if not prompts:
        raise ValueError("Prompt Batch requires at least 1 prompt.")
    if len(prompts) > 16:
        raise ValueError(f"Prompt Batch supports at most 16 prompts per run (got {len(prompts)}).")

    prompts_norm: list[str] = []
    for p in prompts:
        p_norm, was_json = maybe_render_enhancer_json(p)
        if was_json:
            print("[MAGI2-W4A8] Rendered MAGI-2 enhancer JSON to official Markdown.", flush=True)
        prompts_norm.append(p_norm)
    prompts = prompts_norm

    device = get_device()
    if clip is not None:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        texts = [encode_text_native_clip(clip, p, unload_after=False)["text"] for p in prompts]
        stats = mem_str(device)
        free_memory(device, unload_models=True)
        print(
            f"[MAGI2-W4A8] Prompt batch encoded ({len(prompts)} prompts, CLIP): "
            f"shapes={[tuple(t.shape) for t in texts]} in {time.time() - t0:.1f}s | {stats}",
            flush=True,
        )
        return {"text": texts[0], "texts": texts, "prompt": prompts[0], "prompts": list(prompts)}

    if text_encoder_path is None or code_dir is None:
        raise ValueError("text_encoder_path and code_dir are required when no native CLIP wire is connected.")

    ensure_magi2_imports(code_dir)

    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    is_w4a8 = text_encoder_path.is_file() and text_encoder_path.suffix.lower() == ".safetensors"
    texts: list[torch.Tensor] = []
    if is_w4a8:
        tok_dir = find_tokenizer_dir(text_encoder_path, code_dir, tokenizer_override)
        encoder = W4A8JointTextEncoder(
            qwen_w4a8_path=text_encoder_path,
            tokenizer_dir=tok_dir,
            device=device,
            stream_layers=True,
        )
        try:
            for p in prompts:
                texts.append(encoder.encode(p, []).detach().cpu())
            stats = mem_str(device)
        finally:
            encoder.close()
            del encoder
    else:
        encoder = _load_bf16_text_encoder(text_encoder_path, device)
        try:
            for p in prompts:
                texts.append(encoder.encode(p, []).detach().cpu())
            stats = mem_str(device)
        finally:
            del encoder

    free_memory(device, unload_models=False)
    tag = "W4A8" if is_w4a8 else "BF16"
    print(
        f"[MAGI2-W4A8] Prompt batch encoded ({len(prompts)} prompts, {tag}): "
        f"shapes={[tuple(t.shape) for t in texts]} in {time.time() - t0:.1f}s | {stats}",
        flush=True,
    )
    return {"text": texts[0], "texts": texts, "prompt": prompts[0], "prompts": list(prompts)}


def _ref_temp_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        d = Path(folder_paths.get_temp_directory()) / "magi2_refs"
    except Exception:
        d = Path(tempfile.gettempdir()) / "magi2_refs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_ref_image_tensor(image: torch.Tensor) -> str:
    arr = (image[0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    out = _ref_temp_dir() / f"img_{h.hexdigest()[:16]}.png"
    if not out.is_file():
        Image.fromarray(arr, mode="RGB").save(out)
    return str(out.resolve())


def _save_ref_audio_dict(audio: dict) -> str:
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    if isinstance(wav, torch.Tensor):
        w = wav.detach().cpu().float()
    else:
        w = torch.as_tensor(wav, dtype=torch.float32)
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 1:
        w = w.unsqueeze(0)
    # [C, S] -> [S, C]
    w_np = w.transpose(0, 1).contiguous().numpy().astype(np.float32)
    h = hashlib.sha256()
    h.update(f"{sr}:{w_np.shape}".encode("utf-8"))
    h.update(w_np.tobytes())
    out = _ref_temp_dir() / f"aud_{h.hexdigest()[:16]}.wav"
    if not out.is_file():
        try:
            import soundfile as sf  # type: ignore

            sf.write(str(out), w_np, sr, subtype="FLOAT")
        except ImportError:
            pcm = np.clip(w_np, -1.0, 1.0)
            pcm16 = (pcm * 32767.0).round().astype("<i2")
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(pcm16.shape[1])
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
    return str(out.resolve())


def _save_ref_video_input(video) -> str:
    if isinstance(video, (str, Path)):
        p = Path(video).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Reference video not found: {p}")
        return str(p.resolve())
    if hasattr(video, "get_stream_source"):
        trim = (0, 0)
        if hasattr(video, "get_active_trim_window"):
            try:
                trim = tuple(video.get_active_trim_window())
            except Exception:
                trim = (0, 0)
        src = video.get_stream_source()
        if isinstance(src, (str, Path)) and Path(src).is_file() and tuple(trim) == (0, 0):
            return str(Path(src).resolve())
    if hasattr(video, "save_to"):
        out = _ref_temp_dir() / f"vid_{uuid.uuid4().hex[:16]}.mp4"
        video.save_to(str(out))
        return str(out.resolve())
    raise TypeError(
        f"Unsupported VIDEO reference input of type {type(video).__name__}; connect ComfyUI Load Video or use video_path."
    )


def build_reference_spec(
    prev_refs: dict | None = None,
    image: torch.Tensor | None = None,
    image_2: torch.Tensor | None = None,
    image_3: torch.Tensor | None = None,
    image_4: torch.Tensor | None = None,
    video=None,
    audio: dict | None = None,
    image_path: str = "",
    video_path: str = "",
    audio_path: str = "",
    include_video_audio: bool = True,
) -> dict:
    """Append reference slots (up to 4 images, video[+audio], standalone audio) in official MAGI-2 slot order."""
    groups: list[dict] = list(prev_refs["groups"]) if prev_refs is not None else []

    if image is not None:
        groups.append({"image_path": _save_ref_image_tensor(image)})
    else:
        img_p = image_path.strip()
        if img_p:
            if not Path(img_p).expanduser().is_file():
                raise FileNotFoundError(f"Reference image not found: {img_p}")
            groups.append({"image_path": str(Path(img_p).expanduser().resolve())})

    for extra_img in (image_2, image_3, image_4):
        if extra_img is not None:
            groups.append({"image_path": _save_ref_image_tensor(extra_img)})

    if audio is not None:
        aud_p = _save_ref_audio_dict(audio)
    else:
        aud_p = audio_path.strip()
        if aud_p and not Path(aud_p).expanduser().is_file():
            raise FileNotFoundError(f"Reference audio not found: {aud_p}")
        if aud_p:
            aud_p = str(Path(aud_p).expanduser().resolve())

    if video is not None:
        vid_p = _save_ref_video_input(video)
    else:
        vid_p = video_path.strip()
        if vid_p:
            if not Path(vid_p).expanduser().is_file():
                raise FileNotFoundError(f"Reference video not found: {vid_p}")
            vid_p = str(Path(vid_p).expanduser().resolve())

    if vid_p:
        g: dict[str, str] = {"video_path": vid_p}
        if aud_p:
            g["audio_path"] = aud_p
        elif include_video_audio:
            g["audio_path"] = vid_p
        groups.append(g)
    elif aud_p:
        groups.append({"audio_path": aud_p})

    if not groups:
        raise ValueError("Provide at least one reference image, video, or audio.")

    n_img = sum(1 for g in groups if "image_path" in g)
    n_vid = sum(1 for g in groups if "video_path" in g)
    n_aud = sum(1 for g in groups if "audio_path" in g and "video_path" not in g)
    if n_img > 50:
        raise ValueError(f"MAGI-2 supports at most 50 reference images (got {n_img}).")
    if n_vid > 10:
        raise ValueError(f"MAGI-2 supports at most 10 reference videos (got {n_vid}).")
    if n_aud > 10:
        raise ValueError(f"MAGI-2 supports at most 10 standalone reference audios (got {n_aud}).")
    return {"groups": groups}


def encode_references(
    references: dict,
    vae_path: Path | None,
    audio_decoder_path: Path | None,
    code_dir: Path,
    audio_stats_override: str = "",
) -> dict:
    """Encode R2V image/video references with Wan2.2 VAE and audio references with EAR_VAE."""
    ensure_magi2_imports(code_dir)
    from inference.pipeline.pipeline import _vae_input  # type: ignore
    from inference.pipeline.references import (  # type: ignore
        load_reference_audio,
        parse_groups,
        prepare_reference_image,
        prepare_reference_video,
        split_groups,
    )

    groups = parse_groups(references["groups"])
    images, videos, audios, parents = split_groups(groups)
    own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]

    device = get_device()
    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    check_interrupted()
    t0 = time.time()

    ref_images: list[torch.Tensor] = []
    ref_videos: list[torch.Tensor] = []
    if images or videos:
        if vae_path is None:
            raise ValueError("vae_path is required to encode reference images or videos.")
        from inference.model.vae2_2 import get_vae2_2  # type: ignore

        vae = get_vae2_2(str(vae_path), device, weight_dtype=torch.float32)
        try:
            for p in images:
                check_interrupted()
                ref_images.append(vae.encode(_vae_input(prepare_reference_image(p), device))[0].detach().cpu())
            for p in videos:
                check_interrupted()
                ref_videos.append(vae.encode(_vae_input(prepare_reference_video(p), device))[0].detach().cpu())
        finally:
            del vae
            free_memory(device, unload_models=False)

    ref_audios: list[torch.Tensor] = []
    if audios:
        if audio_decoder_path is None:
            raise ValueError("audio_decoder_path is required to encode reference audio.")
        from inference.model.ear_vae import AudioVAE  # type: ignore

        audio_dir = audio_decoder_path.parent.parent if audio_decoder_path.is_file() else audio_decoder_path
        stats_path = find_audio_stats(audio_dir, code_dir, audio_stats_override)
        audio_vae = AudioVAE(str(audio_dir), str(stats_path), device=device)
        try:
            for path, own in zip(audios, own_track):
                check_interrupted()
                wav = torch.from_numpy(load_reference_audio(path, own_track=own))
                ref_audios.append(audio_vae.encode(wav).detach().cpu())
        finally:
            del audio_vae
            free_memory(device, unload_models=False)

    print(
        f"[MAGI2-W4A8] Encoded R2V references: images={len(ref_images)}, videos={len(ref_videos)}, "
        f"audios={len(ref_audios)} in {time.time() - t0:.1f}s | {mem_str(device)}",
        flush=True,
    )
    return {
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "ref_audios": ref_audios,
        "audio_parents": list(parents),
        "groups": groups,
    }


def encode_text(
    text_encoder_path: Path,
    prompt: str,
    code_dir: Path,
    tokenizer_override: str = "",
    reference_groups: list[dict] | None = None,
) -> dict:
    """Encode prompt (+ optional R2V reference media) with W4A8 Qwen3.5-27B (0.90 GiB VRAM) or BF16 fallback."""
    ensure_magi2_imports(code_dir)
    import transformers
    import inference.model.text_encoder as te_mod  # type: ignore

    prompt, was_json = maybe_render_enhancer_json(prompt)
    if was_json:
        print("[MAGI2-W4A8] Rendered MAGI-2 enhancer JSON to official Markdown.", flush=True)

    groups: list[dict] = []
    if reference_groups:
        from inference.pipeline.references import parse_groups  # type: ignore

        groups = parse_groups(reference_groups)
        norm_prompt = normalize_r2v_tags(prompt)
        if norm_prompt != prompt:
            print("[MAGI2-W4A8] Normalized R2V prompt tags (@Image/@Video/@Audio/@Figure/@Ref -> figure_/video_/audio_/ref_).", flush=True)
            prompt = norm_prompt

    device = get_device()
    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    is_w4a8 = text_encoder_path.is_file() and text_encoder_path.suffix.lower() == ".safetensors"
    if transformers.__version__ != te_mod.TRANSFORMERS_VERSION:
        print(
            f"[MAGI2-W4A8] transformers {transformers.__version__} in use; MAGI-2 was validated with "
            f"{te_mod.TRANSFORMERS_VERSION}, so results may differ slightly.",
            flush=True,
        )
    if is_w4a8:
        tok_dir = find_tokenizer_dir(text_encoder_path, code_dir, tokenizer_override)
        encoder = W4A8JointTextEncoder(
            qwen_w4a8_path=text_encoder_path,
            tokenizer_dir=tok_dir,
            device=device,
            stream_layers=True,
        )
        try:
            text = encoder.encode(prompt, groups)
            stats = mem_str(device)
        finally:
            encoder.close()
            del encoder
    else:
        encoder = _load_bf16_text_encoder(text_encoder_path, device)
        text = encoder.encode(prompt, groups)
        stats = mem_str(device)
        del encoder

    free_memory(device, unload_models=False)
    tag = "W4A8" if is_w4a8 else "BF16"
    rtag = f", refs={len(groups)}" if groups else ""
    print(f"[MAGI2-W4A8] Text encoded ({tag}{rtag}): {tuple(text.shape)} in {time.time() - t0:.1f}s | {stats}", flush=True)
    return {"text": text.detach().cpu(), "prompt": prompt}


def encode_first_frame(
    vae_path: Path,
    image: torch.Tensor | Image.Image,
    width: int,
    height: int,
    code_dir: Path,
) -> torch.Tensor:
    """Encode an opening frame to a CPU Wan2.2 VAE latent ``[C, 1, H//16, W//16]``."""
    ensure_magi2_imports(code_dir)
    from inference.model.vae2_2 import get_vae2_2  # type: ignore
    from inference.pipeline.pipeline import resizecrop  # type: ignore

    device = get_device()
    free_memory(device, unload_models=True)
    check_interrupted()

    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = (image[0].detach().cpu().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")

    vae = get_vae2_2(str(vae_path), device, weight_dtype=torch.float32)
    cropped = resizecrop(pil_img, height, width).resize((width, height), Image.Resampling.LANCZOS)
    img_t = torch.from_numpy(np.asarray(cropped, dtype=np.float32) / 255.0).permute(2, 0, 1)
    img_t = (2.0 * img_t - 1.0)[None, :, None].to(device, dtype=torch.float32)
    lat = vae.encode(img_t)[0].detach().cpu()
    del vae, img_t
    free_memory(device, unload_models=False)
    return lat


def _default_checkpoint_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        base = Path(folder_paths.get_output_directory())
        return base / "magi2_checkpoints"
    except Exception:
        return Path.home() / ".cache" / "magi2_checkpoints"


def _hash_tensor(h, t: torch.Tensor) -> None:
    tc = t.detach().cpu().contiguous()
    h.update(str(tuple(tc.shape)).encode())
    raw = tc.view(-1).view(torch.uint8)
    if raw.numel() > 4096:
        step = max(1, raw.numel() // 4096)
        raw = raw[::step]
    h.update(raw.numpy().tobytes())


def _make_checkpoint_path(
    model_path: Path,
    width: int,
    height: int,
    seconds: float,
    fps: float,
    steps: int,
    seed: int,
    batch_n: int,
    prompt_texts: list[torch.Tensor],
    first_frame: torch.Tensor | None,
    cache_mode: str,
    checkpoint_dir: str | Path | None = None,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "magi2_shifted",
    top_k: int = 8,
    attention_backend: str = "Default",
    ref_latents: dict | None = None,
    loras: list | None = None,
) -> Path:
    h = hashlib.sha256()
    h.update(
        (
            f"{Path(model_path).name}|{width}x{height}|{seconds:g}|{fps:g}|{steps}|{seed}|{batch_n}|{cache_mode}"
            f"|vshift={float(video_shift):g}|ashift={float(audio_shift):g}"
            f"|sampler={sampler_name}|sched={scheduler}|topk={int(top_k)}|attn={attention_backend}"
        ).encode()
    )
    for t in prompt_texts:
        _hash_tensor(h, t)
    if first_frame is not None:
        _hash_tensor(h, first_frame)
    if ref_latents:
        for rk in ("ref_audios", "ref_images", "ref_videos"):
            items = ref_latents.get(rk) or []
            h.update(f"|{rk}={len(items)}".encode())
            for rt in items:
                if torch.is_tensor(rt):
                    _hash_tensor(h, rt)
        h.update(f"|ap={list(ref_latents.get('audio_parents') or [])}".encode())
    if loras:
        for item in loras:
            if isinstance(item, dict):
                lpath = Path(str(item.get("path", ""))).name
                lstr = item.get("strength", item.get("scale", 1.0))
                h.update(f"|lora={lpath}:{float(lstr):g}".encode())
            else:
                h.update(f"|lora={item!r}".encode())
    base = Path(checkpoint_dir) if checkpoint_dir else _default_checkpoint_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / f"magi2_ckpt_{h.hexdigest()[:16]}.pt"


def _save_step_checkpoint(
    path: Path,
    step_done: int,
    videos_cpu: list[torch.Tensor],
    audios_cpu: list[torch.Tensor],
    meta: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {
        "version": 1,
        "step_done": int(step_done),
        "videos": [v.detach().cpu().contiguous() for v in videos_cpu],
        "audios": [a.detach().cpu().contiguous() for a in audios_cpu],
        "meta": dict(meta),
    }
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def _load_step_checkpoint(
    path: Path,
    expected_steps: int,
    batch_n: int,
    video_shape: tuple[int, ...],
    audio_shape: tuple[int, ...],
) -> tuple[int, list[torch.Tensor], list[torch.Tensor]] | None:
    if not path.is_file():
        return None
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return None
        step_done = int(payload.get("step_done", 0))
        meta = payload.get("meta", {}) or {}
        if int(meta.get("steps", -1)) != int(expected_steps) or int(meta.get("batch_n", -1)) != int(batch_n):
            return None
        if not (0 < step_done < int(expected_steps)):
            return None
        vids = payload.get("videos")
        auds = payload.get("audios")
        if not isinstance(vids, list) or not isinstance(auds, list) or len(vids) != batch_n or len(auds) != batch_n:
            return None
        if any(tuple(v.shape) != tuple(video_shape) for v in vids):
            return None
        if any(tuple(a.shape) != tuple(audio_shape) for a in auds):
            return None
        return step_done, vids, auds
    except Exception:
        return None


def _latent_preview_rgb(frame_chw: torch.Tensor) -> Image.Image:
    """Zero-VRAM deterministic latent-to-RGB fallback preview for [C, H, W] video latent."""
    f = frame_chw.detach().float().cpu()
    c, lh, lw = f.shape
    # Group channels into 3 balanced bands and normalize per-channel robustly (2nd..98th percentile)
    b1 = max(1, c // 3)
    b2 = max(b1 + 1, (2 * c) // 3)
    rgb = torch.stack([f[:b1].mean(dim=0), f[b1:b2].mean(dim=0), f[b2:].mean(dim=0)], dim=-1)
    lo = torch.quantile(rgb.reshape(-1, 3), 0.02, dim=0)
    hi = torch.quantile(rgb.reshape(-1, 3), 0.98, dim=0)
    rgb = ((rgb - lo) / (hi - lo).clamp(min=1e-5)).clamp(0.0, 1.0)
    arr = (rgb.numpy() * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    target_w = max(320, lw * 16)
    target_h = max(180, int(round(lh * (target_w / max(1, lw)))))
    return img.resize((target_w, target_h), Image.Resampling.BILINEAR)


def _render_step_preview(
    x0_video_chw: torch.Tensor,
    code_dir: Path,
    device: torch.device,
    step_num: int,
    out_dir: str | Path | None = None,
) -> Image.Image:
    """Render an early preview frame (TurboVAED when >= 3 GiB VRAM free, else zero-VRAM latent RGB)."""
    t_mid = max(0, int(x0_video_chw.shape[1]) // 2)
    frame_c1hw = x0_video_chw[:, t_mid : t_mid + 1].detach()
    img: Image.Image | None = None

    if device.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            if free_b >= 3 * (1024**3):
                from .paths import resolve_asset

                ensure_magi2_imports(code_dir)
                from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore

                vid_dec = resolve_asset("video_decoder", "auto")
                turbo = None
                try:
                    turbo = get_turbo_vaed(str(vid_dec), device, torch.bfloat16)
                    with torch.inference_mode():
                        px = turbo.decode(frame_c1hw.unsqueeze(0).to(device=device, dtype=torch.bfloat16))
                    # px: [1, 3, T_out, H, W] in [-1, 1]
                    fr = ((px[0, :, 0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
                    arr = fr.permute(1, 2, 0).cpu().numpy()
                    img = Image.fromarray(arr, mode="RGB")
                finally:
                    if turbo is not None:
                        del turbo
                    torch.cuda.empty_cache()
        except Exception:
            img = None

    if img is None:
        img = _latent_preview_rgb(frame_c1hw[:, 0])

    if out_dir is not None:
        try:
            pdir = Path(out_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            img.save(str(pdir / f"magi2_preview_step{int(step_num):02d}.jpg"), format="JPEG", quality=90)
        except Exception:
            pass
    return img


def _render_batch_preview(
    x0_videos: list[torch.Tensor],
    seeds: list[int],
    code_dir: Path,
    device: torch.device,
    step_num: int,
    out_dir: str | Path | None = None,
) -> Image.Image:
    """Render all clips of a multi-clip batch into one labeled contact-sheet preview image."""
    if len(x0_videos) == 1:
        return _render_step_preview(x0_videos[0], code_dir, device, step_num, out_dir=out_dir)

    tiles: list[Image.Image] = []
    turbo = None
    try:
        if device.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                if free_b >= 3 * (1024**3):
                    from .paths import resolve_asset

                    ensure_magi2_imports(code_dir)
                    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore

                    vid_dec = resolve_asset("video_decoder", "auto")
                    turbo = get_turbo_vaed(str(vid_dec), device, torch.bfloat16)
            except Exception:
                turbo = None

        for idx, x0_v in enumerate(x0_videos):
            t_mid = max(0, int(x0_v.shape[1]) // 2)
            frame_c1hw = x0_v[:, t_mid : t_mid + 1].detach()
            img: Image.Image | None = None
            if turbo is not None:
                try:
                    with torch.inference_mode():
                        px = turbo.decode(frame_c1hw.unsqueeze(0).to(device=device, dtype=torch.bfloat16))
                    fr = ((px[0, :, 0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
                    img = Image.fromarray(fr.permute(1, 2, 0).cpu().numpy(), mode="RGB")
                except Exception:
                    img = None
            if img is None:
                img = _latent_preview_rgb(frame_c1hw[:, 0])
            draw = ImageDraw.Draw(img)
            lbl = f"#{idx} s={seeds[idx]}"
            draw.rectangle((4, 4, 8 + len(lbl) * 7, 22), fill=(0, 0, 0))
            draw.text((8, 7), lbl, fill=(255, 255, 0))
            tiles.append(img)
    finally:
        if turbo is not None:
            del turbo
            if device.type == "cuda":
                torch.cuda.empty_cache()

    n_b = len(tiles)
    cols = math.ceil(math.sqrt(n_b))
    rows = math.ceil(n_b / cols)
    tw, th = tiles[0].size
    grid = Image.new("RGB", (cols * tw, rows * th), (16, 16, 16))
    for idx, tile in enumerate(tiles):
        if tile.size != (tw, th):
            tile = tile.resize((tw, th), Image.Resampling.BILINEAR)
        r_i, c_i = divmod(idx, cols)
        grid.paste(tile, (c_i * tw, r_i * th))

    if out_dir is not None:
        try:
            pdir = Path(out_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            grid.save(str(pdir / f"magi2_preview_step{int(step_num):02d}.jpg"), format="JPEG", quality=90)
        except Exception:
            pass
    return grid


def _emit_preview(
    progress_cb: Callable | None,
    preview_cb: Callable | None,
    cur: int,
    total: int,
    preview: tuple,
) -> None:
    if preview_cb is not None:
        try:
            preview_cb(cur, total, preview)
        except Exception:
            pass
    if progress_cb is not None:
        try:
            progress_cb(cur, total, preview=preview)
        except TypeError:
            try:
                progress_cb(cur, total, preview)
            except TypeError:
                pass


def sample_latents(
    model_bundle: dict,
    cond: dict,
    width: int,
    height: int,
    seconds: float,
    fps: float,
    steps: int,
    top_k: int,
    seed: int,
    first_frame: torch.Tensor | None = None,
    progress_cb: Callable | None = None,
    cache_mode: str = "Off (Exact)",
    batch_size: int = 1,
    sampler_name: str = "euler",
    scheduler: str = "magi2_shifted",
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    sampler=None,
    sigmas=None,
    ref_latents: dict | None = None,
    attention_backend: str = "Default",
    save_resume_checkpoint: bool = False,
    preview_step: int = 0,
    checkpoint_dir: str | Path | None = None,
    preview_cb: Callable | None = None,
) -> dict:
    """Run joint video + stereo audio denoising with layer-streamed W4A8 MAGI-2."""
    code_dir: Path = model_bundle["code_dir"]
    ensure_magi2_imports(code_dir)
    from inference.common.magi2_config import load_config  # type: ignore
    from inference.model.magi2 import Magi2Transformer  # type: ignore
    from inference.pipeline.data_proxy import References, Sequence  # type: ignore
    from inference.pipeline.pipeline import denoise, latent_lengths, sample_noise  # type: ignore

    device = get_device()
    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    swap: SwapConfig = model_bundle["swap"]
    vram_cache_gb, epb, tchunk, rec_tile = resolve_swap(swap, device)
    model_path: Path = model_bundle["model_path"]
    cfg = load_config(str(code_dir / "configs" / "magi2.json"))
    ec = cfg.evaluation_config

    T, A = latent_lengths(float(seconds), float(fps), ec.vae_stride[0])
    if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // ec.vae_stride[1], width // ec.vae_stride[2]):
        lh, lw = first_frame.shape[-2:]
        raise ValueError(
            f"First frame is {lw * ec.vae_stride[2]}x{lh * ec.vae_stride[1]}, sampler is {width}x{height}. "
            "Match width/height between Encode First Frame and Sampler."
        )

    from .samplers import build_video_sigmas, run_comfy_sampler

    sigmas_sched = build_video_sigmas(int(steps), scheduler=scheduler, video_shift=float(video_shift), sigmas_override=sigmas)
    eff_steps = max(1, int(sigmas_sched.numel()) - 1)
    use_official_euler = (
        sampler is None
        and sigmas is None
        and sampler_name == "euler"
        and scheduler == "magi2_shifted"
        and abs(float(video_shift) - float(ec.shift)) < 1e-6
        and abs(float(audio_shift) - float(ec.audio_shift)) < 1e-6
    )

    prompt_texts = list(cond.get("texts") or [cond["text"]])
    per_prompt_batch = max(1, int(batch_size))
    clip_prompt_idx = [u for u in range(len(prompt_texts)) for _ in range(per_prompt_batch)]
    batch_n = len(clip_prompt_idx)
    if batch_n > 16:
        raise ValueError(
            f"Total batch size (num_prompts={len(prompt_texts)} x batch_size={per_prompt_batch} = {batch_n}) exceeds 16."
        )
    if len(prompt_texts) > 1:
        print(
            f"[MAGI2-W4A8] Multi-prompt batch: {len(prompt_texts)} prompts x {per_prompt_batch} = {batch_n} clips "
            f"(seeds {int(seed)}..{int(seed) + batch_n - 1})",
            flush=True,
        )
    print(
        f"[MAGI2-W4A8] {width}x{height} @ {fps:g} fps, {seconds:g}s ({T} vid / {A} aud latents), "
        f"steps={eff_steps}, sampler={'custom' if sampler is not None else sampler_name}, "
        f"scheduler={'custom' if sigmas is not None else scheduler} (v_shift={video_shift:g}, a_shift={audio_shift:g}), "
        f"top_k={top_k}, seed={seed}, batch={batch_n}, prompts={len(prompt_texts)}, cache={cache_mode} | preset={swap.vram_preset} "
        f"(vram_cache={vram_cache_gb:.0f}G, ram_cache={swap.ram_cache_gb:.0f}G, epb={epb}, chunk={tchunk})",
        flush=True,
    )

    with torch.device("meta"):
        model = Magi2Transformer(cfg.arch_config)
    model.reset_buffers()

    total_layers = len(model.block.layers)
    ticks = [0]

    def _on_layer(_idx: int, _tot: int) -> None:
        ticks[0] += 1
        if progress_cb is not None:
            progress_cb(ticks[0], eff_steps * total_layers)

    wrapper = StreamingMagi2Wrapper(
        model,
        model_path,
        device=device,
        ram_cache_gb=swap.ram_cache_gb,
        vram_cache_gb=vram_cache_gb,
        top_k_override=int(top_k),
        experts_per_batch=epb,
        token_chunk=tchunk,
        prefetch=swap.prefetch,
        fast_grouped_mm=swap.fast_grouped_mm,
        interrupt_cb=check_interrupted,
        layer_progress_cb=_on_layer,
        direct_io=swap.direct_io,
        cache_mode=cache_mode,
        total_steps=eff_steps,
        batch_size=batch_n,
        loras=model_bundle.get("loras"),
    )

    step_counter = [0]
    step_t0 = [time.time()]
    orig_forward = model.forward

    def _timed_forward(*args, **kwargs):
        check_interrupted()
        t_s = time.time()
        out = orig_forward(*args, **kwargs)
        step_counter[0] += 1
        print(f"[MAGI2-W4A8] Step {step_counter[0]:02d}/{steps:02d} in {time.time() - t_s:.1f}s | {mem_str(device)}", flush=True)
        return out

    model.forward = _timed_forward

    grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
    if ref_latents is not None:
        refs_obj = References(
            audios=[t.to(device) for t in ref_latents.get("ref_audios", [])],
            images=[t.to(device) for t in ref_latents.get("ref_images", [])],
            videos=[t.to(device) for t in ref_latents.get("ref_videos", [])],
            audio_parents=list(ref_latents.get("audio_parents", [])),
        )
    else:
        refs_obj = References(audios=[], images=[], videos=[], audio_parents=[])
    seqs_unique = [
        Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=float(fps),
            stride=ec.vae_stride[0],
            audio_len=A,
            text=t.to(device),
            refs=refs_obj,
            device=device,
        )
        for t in prompt_texts
    ]
    clip_seqs = [seqs_unique[u] for u in clip_prompt_idx]
    seq_lens = [s.valid for s in seqs_unique]
    tok_desc = str(seq_lens[0]) if len(set(seq_lens)) == 1 else f"{min(seq_lens)}-{max(seq_lens)} (var)"
    print(f"[MAGI2-W4A8] Denoising {tok_desc} tokens (batch={batch_n}, prompts={len(seqs_unique)}) ...", flush=True)
    from .attention import backend
    attention_token = backend.set(attention_backend)
    ckpt_path: Path | None = None
    if save_resume_checkpoint and (use_official_euler or (sampler is None and sigmas is None and sampler_name == "euler")):
        ckpt_path = _make_checkpoint_path(
            model_path, width, height, seconds, fps, eff_steps, seed, batch_n,
            prompt_texts, first_frame, cache_mode, checkpoint_dir=checkpoint_dir,
            video_shift=float(video_shift), audio_shift=float(audio_shift),
            sampler_name=sampler_name, scheduler=scheduler, top_k=int(top_k),
            attention_backend=attention_backend, ref_latents=ref_latents,
            loras=model_bundle.get("loras"),
        )
    preview_out_dir: Path | None = Path(checkpoint_dir) if checkpoint_dir else (ckpt_path.parent if ckpt_path is not None else None)
    try:
        print(f"[MAGI2-W4A8] Attention: {attention_backend}", flush=True)
        if use_official_euler and batch_n == 1:
            from inference.pipeline.pipeline import _shift  # type: ignore

            schedule = torch.linspace(1.0, 0.0, eff_steps + 1, dtype=torch.float32)
            video_ts, audio_ts = _shift(schedule, float(video_shift)), _shift(schedule, float(audio_shift))
            ff_dev = None if first_frame is None else first_frame.to(device)

            def _hold_single(x: torch.Tensor) -> torch.Tensor:
                return x if ff_dev is None else torch.cat([ff_dev.to(x), x[:, 1:]], dim=1)

            video_lat = sample_noise((1, ec.z_dim, *grid), seed=int(seed), stream="base_video", device=device)[0]
            audio_lat = sample_noise((1, A, 64), seed=int(seed), stream="base_audio", device=device)[0]
            start_step = 0
            if ckpt_path is not None:
                loaded = _load_step_checkpoint(ckpt_path, eff_steps, 1, tuple(video_lat.shape), tuple(audio_lat.shape))
                if loaded is not None:
                    start_step, l_vids, l_auds = loaded
                    video_lat = l_vids[0].to(device)
                    audio_lat = l_auds[0].to(device)
                    wrapper._step_idx = start_step
                    ticks[0] = start_step * total_layers
                    step_counter[0] = start_step
                    print(f"[MAGI2-W4A8] Resuming from checkpoint at step {start_step + 1}/{eff_steps} ({ckpt_path.name})", flush=True)

            for i in range(start_step, eff_steps):
                check_interrupted()
                video_lat = _hold_single(video_lat)
                video_t = video_ts[i].repeat(T)
                if ff_dev is not None:
                    video_t[0] = 0
                v_video, v_audio = clip_seqs[0].forward(model, video_lat, video_t, audio_lat, audio_t=float(audio_ts[i]))
                if int(preview_step) > 0 and (
                    i + 1 == int(preview_step)
                    or (i + 1 > int(preview_step) and (i + 1 - int(preview_step)) % 2 == 0)
                ):
                    try:
                        x0_hat = _hold_single(video_lat - v_video * video_ts[i].to(video_lat.device))
                        p_img = _render_step_preview(x0_hat, code_dir, device, i + 1, out_dir=preview_out_dir)
                        _emit_preview(progress_cb, preview_cb, ticks[0], eff_steps * total_layers, ("JPEG", p_img, 512))
                        print(f"[MAGI2-W4A8] Preview rendered at step {i + 1:02d}/{eff_steps:02d}", flush=True)
                    except Exception as exc:
                        print(f"[MAGI2-W4A8] Preview failed at step {i + 1:02d} (non-fatal): {exc}", flush=True)
                video_lat = _hold_single(video_lat - v_video * (video_ts[i] - video_ts[i + 1]).to(video_lat.device))
                audio_lat = audio_lat - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio_lat.device)
                print(f"[magi2] step {i + 1}/{eff_steps}", flush=True)
                if ckpt_path is not None:
                    _save_step_checkpoint(
                        ckpt_path,
                        i + 1,
                        [video_lat],
                        [audio_lat],
                        {"steps": eff_steps, "batch_n": 1, "seed": int(seed), "width": int(width), "height": int(height)},
                    )
            if ckpt_path is not None:
                ckpt_path.unlink(missing_ok=True)
            video_cpus = [video_lat.detach().cpu()]
            audio_cpus = [audio_lat.detach().cpu()]
        elif not use_official_euler:
            # Native ComfyUI SAMPLER & SIGMAS path (supports batch_size=1..16 + multi-prompt + all samplers!)
            from inference.model.magi2 import ForwardContext, TEXT  # type: ignore
            from inference.pipeline.data_proxy import sinusoidal_embedding_1d, tokens  # type: ignore

            ff_dev = None if first_frame is None else first_frame.to(device)
            videos = [
                sample_noise((1, ec.z_dim, *grid), seed=int(seed) + b, stream="base_video", device=device)[0]
                for b in range(batch_n)
            ]
            audios = [
                sample_noise((1, A, 64), seed=int(seed) + b, stream="base_audio", device=device)[0]
                for b in range(batch_n)
            ]
            if batch_n > 1:
                ropes_u = [model.pre_adapter.rope(s.coords) for s in seqs_unique]
                ctxs_u = [ForwardContext(s.modality, s.valid) for s in seqs_unique]
                trows_u = [s.text[: int((s.modality == TEXT).sum())] for s in seqs_unique]
                ropes = [ropes_u[u] for u in clip_prompt_idx]
                ctxs = [ctxs_u[u] for u in clip_prompt_idx]
                text_rows_list = [trows_u[u] for u in clip_prompt_idx]
            else:
                ropes_u = ctxs_u = trows_u = ropes = ctxs = text_rows_list = None
            t_grid, h_grid, w_grid = clip_seqs[0].grid
            nfe_counter = [0]

            def _eval_vel(v_list: list[torch.Tensor], sigma_v: float, a_list: list[torch.Tensor], sigma_a: float):
                check_interrupted()
                t_s = time.time()
                video_t = torch.full((T,), float(sigma_v), dtype=torch.float32, device=device)
                if ff_dev is not None:
                    video_t[0] = 0.0
                if batch_n == 1:
                    vv, av = clip_seqs[0].forward(model, v_list[0], video_t, a_list[0], audio_t=float(sigma_a))
                    nfe_counter[0] += 1
                    return [vv], [av]

                hiddens_cpu: list[torch.Tensor] = []
                pin_ok = device.type == "cuda"
                tf_cache: dict[int, torch.Tensor] = {}
                for b in range(batch_n):
                    u = clip_prompt_idx[b]
                    seq_b = clip_seqs[b]
                    if u not in tf_cache:
                        raw_t = torch.zeros(seq_b.total, device=device)
                        raw_t[: seq_b.V] = video_t.repeat_interleave(seq_b.V // video_t.numel())
                        if seq_b.A:
                            raw_t[seq_b.V : seq_b.V + seq_b.A] = float(sigma_a)
                        tf_u = sinusoidal_embedding_1d(ec.data_proxy_config.time_channel_dim, raw_t)
                        tf_u[seq_b.valid :] = 0
                        tf_cache[u] = tf_u
                    time_features = tf_cache[u]
                    x_b = seq_b.static_x.clone()
                    x_b[: seq_b.V, : v_list[b].shape[0]] = tokens(v_list[b]).float()
                    if seq_b.A:
                        x_b[seq_b.V : seq_b.V + seq_b.A, : a_list[b].shape[1]] = a_list[b].float()
                    hid_b = model.pre_adapter(x_b, text_rows_list[b], seq_b.modality)
                    hid_b[:, : time_features.shape[-1]] = time_features.to(hid_b.dtype)
                    hp = hid_b[ctxs[b].perm]
                    hb_cpu = torch.empty(hp.shape, dtype=hp.dtype, device="cpu", pin_memory=pin_ok)
                    hb_cpu.copy_(hp, non_blocking=pin_ok)
                    hiddens_cpu.append(hb_cpu)
                    del x_b, hid_b, hp
                del tf_cache
                if pin_ok:
                    torch.cuda.current_stream(device).synchronize()

                hiddens_cpu = wrapper.run_batched_step(hiddens_cpu, ropes, ctxs)
                vv_out: list[torch.Tensor] = []
                av_out: list[torch.Tensor] = []
                for b in range(batch_n):
                    seq_b = clip_seqs[b]
                    hid_b = hiddens_cpu[b].to(device)[ctxs[b].inv_perm]
                    out_b = model.post_adapter(hid_b, seq_b.modality)
                    vv_out.append(out_b[: seq_b.V, : v_list[b].shape[0]].reshape(t_grid, h_grid, w_grid, -1).permute(3, 0, 1, 2))
                    av_out.append(out_b[seq_b.V : seq_b.V + seq_b.A])
                    del hid_b, out_b
                del hiddens_cpu
                nfe_counter[0] += 1
                dt = time.time() - t_s
                print(
                    f"[MAGI2-W4A8] NFE {nfe_counter[0]:02d} ({batch_n} clips, sigma={sigma_v:.4f}) in {dt:.1f}s "
                    f"({dt / batch_n:.1f}s/clip) | {mem_str(device)}",
                    flush=True,
                )
                return vv_out, av_out

            out_vids, out_auds = run_comfy_sampler(
                eval_velocity_fn=_eval_vel,
                videos=videos,
                audios=audios,
                sigmas=sigmas_sched,
                video_shift=float(video_shift),
                audio_shift=float(audio_shift),
                first_frame=ff_dev,
                sampler_name=sampler_name,
                sampler_override=sampler,
                seed=int(seed),
                device=device,
            )
            video_cpus = [v.detach().cpu() for v in out_vids]
            audio_cpus = [a.detach().cpu() for a in out_auds]
            del videos, audios, out_vids, out_auds, ropes_u, ctxs_u, trows_u, ropes, ctxs, text_rows_list
        else:
            from inference.model.magi2 import ForwardContext, TEXT  # type: ignore
            from inference.pipeline.data_proxy import sinusoidal_embedding_1d, tokens  # type: ignore
            from inference.pipeline.pipeline import _shift  # type: ignore

            schedule = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32)
            video_ts, audio_ts = _shift(schedule, ec.shift), _shift(schedule, ec.audio_shift)
            ff_dev = None if first_frame is None else first_frame.to(device)

            def _hold(x: torch.Tensor) -> torch.Tensor:
                return x if ff_dev is None else torch.cat([ff_dev.to(x), x[:, 1:]], dim=1)

            videos = [
                _hold(sample_noise((1, ec.z_dim, *grid), seed=int(seed) + b, stream="base_video", device=device)[0])
                for b in range(batch_n)
            ]
            audios = [
                sample_noise((1, A, 64), seed=int(seed) + b, stream="base_audio", device=device)[0]
                for b in range(batch_n)
            ]
            ropes_u = [model.pre_adapter.rope(s.coords) for s in seqs_unique]
            ctxs_u = [ForwardContext(s.modality, s.valid) for s in seqs_unique]
            trows_u = [s.text[: int((s.modality == TEXT).sum())] for s in seqs_unique]
            ropes = [ropes_u[u] for u in clip_prompt_idx]
            ctxs = [ctxs_u[u] for u in clip_prompt_idx]
            text_rows_list = [trows_u[u] for u in clip_prompt_idx]
            t_grid, h_grid, w_grid = clip_seqs[0].grid
            start_step = 0
            if ckpt_path is not None:
                loaded = _load_step_checkpoint(ckpt_path, int(steps), batch_n, tuple(videos[0].shape), tuple(audios[0].shape))
                if loaded is not None:
                    start_step, l_vids, l_auds = loaded
                    videos = [v.to(device) for v in l_vids]
                    audios = [a.to(device) for a in l_auds]
                    wrapper._step_idx = start_step
                    ticks[0] = start_step * total_layers
                    print(f"[MAGI2-W4A8] Resuming batched run from checkpoint at step {start_step + 1}/{steps} ({ckpt_path.name})", flush=True)

            for i in range(start_step, int(steps)):
                check_interrupted()
                t_s = time.time()
                video_t = video_ts[i].repeat(T)
                if ff_dev is not None:
                    video_t[0] = 0
                vt_dev = video_t.float().to(device)

                # Build all B pre-adapter hidden states in pinned CPU RAM (29x faster D2H/H2D!)
                pin_ok = device.type == "cuda"
                hiddens_cpu: list[torch.Tensor] = []
                tf_cache: dict[int, torch.Tensor] = {}
                for b in range(batch_n):
                    u = clip_prompt_idx[b]
                    seq_b = clip_seqs[b]
                    if u not in tf_cache:
                        raw_t = torch.zeros(seq_b.total, device=device)
                        raw_t[: seq_b.V] = vt_dev.repeat_interleave(seq_b.V // vt_dev.numel())
                        if seq_b.A:
                            raw_t[seq_b.V : seq_b.V + seq_b.A] = float(audio_ts[i])
                        tf_u = sinusoidal_embedding_1d(ec.data_proxy_config.time_channel_dim, raw_t)
                        tf_u[seq_b.valid :] = 0
                        tf_cache[u] = tf_u
                    time_features = tf_cache[u]
                    x_b = seq_b.static_x.clone()
                    x_b[: seq_b.V, : videos[b].shape[0]] = tokens(videos[b]).float()
                    if seq_b.A:
                        x_b[seq_b.V : seq_b.V + seq_b.A, : audios[b].shape[1]] = audios[b].float()
                    hid_b = model.pre_adapter(x_b, text_rows_list[b], seq_b.modality)
                    hid_b[:, : time_features.shape[-1]] = time_features.to(hid_b.dtype)
                    hp = hid_b[ctxs[b].perm]
                    hb_cpu = torch.empty(hp.shape, dtype=hp.dtype, device="cpu", pin_memory=pin_ok)
                    hb_cpu.copy_(hp, non_blocking=pin_ok)
                    hiddens_cpu.append(hb_cpu)
                    del x_b, hid_b, hp
                del tf_cache
                if pin_ok:
                    torch.cuda.current_stream(device).synchronize()

                # Run ALL B clips through every layer loading each layer/head from SSD ONCE!
                hiddens_cpu = wrapper.run_batched_step(hiddens_cpu, ropes, ctxs)

                # Post-adapter & Euler update per clip
                dv = (video_ts[i] - video_ts[i + 1]).to(device)
                da = (audio_ts[i] - audio_ts[i + 1]).to(device)
                want_preview = int(preview_step) > 0 and (
                    i + 1 == int(preview_step)
                    or (i + 1 > int(preview_step) and (i + 1 - int(preview_step)) % 2 == 0)
                )
                x0_hats: list[torch.Tensor] = []
                for b in range(batch_n):
                    seq_b = clip_seqs[b]
                    hid_b = hiddens_cpu[b].to(device)[ctxs[b].inv_perm]
                    out_b = model.post_adapter(hid_b, seq_b.modality)
                    v_vel = out_b[: seq_b.V, : videos[b].shape[0]].reshape(t_grid, h_grid, w_grid, -1).permute(3, 0, 1, 2)
                    a_vel = out_b[seq_b.V : seq_b.V + seq_b.A]
                    if want_preview:
                        x0_hats.append(_hold(videos[b] - v_vel * video_ts[i].to(device)).detach().cpu())
                    videos[b] = _hold(videos[b] - v_vel * dv)
                    audios[b] = audios[b] - a_vel * da
                    del hid_b, out_b, v_vel, a_vel
                del hiddens_cpu
                if want_preview and x0_hats:
                    try:
                        p_img = _render_batch_preview(
                            x0_hats,
                            [int(seed) + b for b in range(batch_n)],
                            code_dir,
                            device,
                            i + 1,
                            out_dir=preview_out_dir,
                        )
                        _emit_preview(
                            progress_cb,
                            preview_cb,
                            ticks[0],
                            eff_steps * total_layers,
                            ("JPEG", p_img, 768 if batch_n > 1 else 512),
                        )
                        print(f"[MAGI2-W4A8] Preview rendered ({batch_n} clip(s)) at step {i + 1:02d}/{steps:02d}", flush=True)
                    except Exception as exc:
                        print(f"[MAGI2-W4A8] Preview failed at step {i + 1:02d} (non-fatal): {exc}", flush=True)
                del x0_hats

                if ckpt_path is not None:
                    _save_step_checkpoint(
                        ckpt_path,
                        i + 1,
                        videos,
                        audios,
                        {"steps": int(steps), "batch_n": batch_n, "seed": int(seed), "width": int(width), "height": int(height)},
                    )
                dt = time.time() - t_s
                print(
                    f"[MAGI2-W4A8] Step {i + 1:02d}/{steps:02d} ({batch_n} clips) in {dt:.1f}s "
                    f"({dt / batch_n:.1f}s/clip) | {mem_str(device)}",
                    flush=True,
                )
            if ckpt_path is not None:
                ckpt_path.unlink(missing_ok=True)
            video_cpus = [v.detach().cpu() for v in videos]
            audio_cpus = [a.detach().cpu() for a in audios]
            del videos, audios, ropes_u, ctxs_u, trows_u, ropes, ctxs, text_rows_list
    finally:
        backend.reset(attention_token)
        wrapper.close()
        del clip_seqs, seqs_unique, model, wrapper
        free_memory(device, unload_models=False)

    print(f"[MAGI2-W4A8] Denoising finished in {(time.time() - step_t0[0]) / 60:.1f} min | {mem_str(device)}.", flush=True)
    return {
        "video_lat": video_cpus[0],
        "audio_lat": audio_cpus[0],
        "video_lats": video_cpus,
        "audio_lats": audio_cpus,
        "batch_size": batch_n,
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "model_path": model_path,
        "code_dir": code_dir,
        "recommended_tile_size": rec_tile,
    }


def _tile_weight_1d(length: int, overlap: int, is_start: bool, is_end: bool) -> torch.Tensor:
    w = torch.ones(length, dtype=torch.float32)
    ov = min(overlap, length // 2)
    if ov > 0:
        ramp = torch.linspace(0.0, 1.0, ov + 2, dtype=torch.float32)[1:-1]
        if not is_start:
            w[:ov] = ramp
        if not is_end:
            w[-ov:] = ramp.flip(0)
    return w


def _decode_video_tiled(
    turbo,
    video_lat: torch.Tensor,
    device: torch.device,
    spatial_stride: int = 16,
    tile_size: int = 0,
) -> torch.Tensor:
    """Spatial tiled TurboVAED decode with feathered overlap blending and OOM auto-retry."""
    _, _, _, h_lat, w_lat = video_lat.shape
    h_px, w_px = h_lat * spatial_stride, w_lat * spatial_stride
    cur_tile = int(tile_size)

    while True:
        check_interrupted()
        try:
            if cur_tile <= 0 or (h_px <= cur_tile and w_px <= cur_tile):
                return turbo.decode(video_lat.to(device, torch.bfloat16))[0].detach().cpu()

            tile_lat = max(4, cur_tile // spatial_stride)
            ov_lat = max(2, tile_lat // 8)
            step_lat = max(1, tile_lat - ov_lat)

            y_starts = list(range(0, max(1, h_lat - tile_lat + 1), step_lat))
            if y_starts[-1] + tile_lat < h_lat:
                y_starts.append(max(0, h_lat - tile_lat))
            x_starts = list(range(0, max(1, w_lat - tile_lat + 1), step_lat))
            if x_starts[-1] + tile_lat < w_lat:
                x_starts.append(max(0, w_lat - tile_lat))

            accum: torch.Tensor | None = None
            weight_acc: torch.Tensor | None = None
            for yi, y0 in enumerate(y_starts):
                y1 = min(y0 + tile_lat, h_lat)
                wy = _tile_weight_1d((y1 - y0) * spatial_stride, ov_lat * spatial_stride, yi == 0, yi == len(y_starts) - 1)
                for xi, x0 in enumerate(x_starts):
                    check_interrupted()
                    x1 = min(x0 + tile_lat, w_lat)
                    wx = _tile_weight_1d((x1 - x0) * spatial_stride, ov_lat * spatial_stride, xi == 0, xi == len(x_starts) - 1)
                    patch = turbo.decode(video_lat[:, :, :, y0:y1, x0:x1].to(device, torch.bfloat16))[0].detach().float().cpu()
                    w2d = (wy[:, None] * wx[None, :])[None, None, :, :]
                    if accum is None:
                        accum = torch.zeros(patch.shape[0], patch.shape[1], h_px, w_px, dtype=torch.float32)
                        weight_acc = torch.zeros(1, 1, h_px, w_px, dtype=torch.float32)
                    py0, py1 = y0 * spatial_stride, y1 * spatial_stride
                    px0, px1 = x0 * spatial_stride, x1 * spatial_stride
                    accum[:, :, py0:py1, px0:px1].add_(patch * w2d)
                    weight_acc[:, :, py0:py1, px0:px1].add_(w2d)
                    del patch

            assert accum is not None and weight_acc is not None
            return (accum / weight_acc.clamp(min=1e-6)).to(torch.bfloat16)
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            next_tile = 512 if cur_tile <= 0 else cur_tile // 2
            if next_tile < 128:
                raise
            print(f"[MAGI2-W4A8] TurboVAED OOM at tile_size={cur_tile}; retrying with tile_size={next_tile} ...", flush=True)
            cur_tile = next_tile


def decode_samples(
    samples: dict,
    video_decoder_path: Path,
    audio_decoder_path: Path,
    tile_size: int = 512,
    audio_stats_override: str = "",
    clip_index: int = 0,
) -> tuple[torch.Tensor, dict, float]:
    """Decode MAGI-2 latents into ComfyUI ``(IMAGE, AUDIO, FLOAT fps)`` with frame-accurate audio."""
    code_dir: Path = samples["code_dir"]
    ensure_magi2_imports(code_dir)
    from inference.common.magi2_config import load_config  # type: ignore
    from inference.model.ear_vae import AudioVAE  # type: ignore
    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore
    from inference.pipeline.pipeline import tail_frames  # type: ignore

    device = get_device()
    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cfg = load_config(str(code_dir / "configs" / "magi2.json"))
    ec = cfg.evaluation_config
    stats_path = find_audio_stats(samples["model_path"], code_dir, audio_stats_override)

    # Support either EAR_VAE folder or direct .pyt file
    audio_dir = audio_decoder_path.parent.parent if audio_decoder_path.is_file() else audio_decoder_path
    use_tile = int(samples.get("recommended_tile_size", 512)) if int(tile_size) < 0 else int(tile_size)
    fps_f = float(samples["fps"])

    vid_lats = samples.get("video_lats")
    aud_lats = samples.get("audio_lats")
    if vid_lats and aud_lats:
        cidx = max(0, min(int(clip_index), len(vid_lats) - 1))
        sel_vid = vid_lats[cidx]
        sel_aud = aud_lats[cidx]
    else:
        sel_vid = samples["video_lat"]
        sel_aud = samples["audio_lat"]

    print(f"[MAGI2-W4A8] Decoding video (tile_size={use_tile}) + stereo audio ...", flush=True)
    turbo = get_turbo_vaed(str(video_decoder_path), device, torch.bfloat16)
    vid = _decode_video_tiled(turbo, sel_vid[None], device, spatial_stride=ec.vae_stride[1], tile_size=use_tile)
    del turbo
    free_memory(device, unload_models=False)

    frames = vid.float().mul(0.5).add(0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu()
    tail = tail_frames(fps_f)
    if tail > 0:
        frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)

    audio_vae = AudioVAE(str(audio_dir), str(stats_path), device=device)
    waveform = audio_vae.decode(sel_aud.to(device)).float().cpu()  # [2, S]
    sr = int(audio_vae.sample_rate)
    stats = mem_str(device)
    del audio_vae
    free_memory(device, unload_models=False)

    # Trim audio strictly to exact video frame duration for CreateVideo sync
    target_samples = round(frames.shape[0] * sr / fps_f)
    waveform = waveform[..., :target_samples].contiguous()
    print(f"[MAGI2-W4A8] Decode done | frames={tuple(frames.shape)} | audio={tuple(waveform.shape)}@{sr}Hz | {stats}", flush=True)
    return frames, {"waveform": waveform.unsqueeze(0), "sample_rate": sr}, fps_f


def decode_samples_batch(
    samples: dict,
    video_decoder_path: Path,
    audio_decoder_path: Path,
    tile_size: int = 512,
    audio_stats_override: str = "",
) -> tuple[list[torch.Tensor], list[dict], float]:
    """Decode ALL clips in a MAGI-2 batch loading TurboVAED and AudioVAE once each."""
    code_dir: Path = samples["code_dir"]
    ensure_magi2_imports(code_dir)
    from inference.common.magi2_config import load_config  # type: ignore
    from inference.model.ear_vae import AudioVAE  # type: ignore
    from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore
    from inference.pipeline.pipeline import tail_frames  # type: ignore

    device = get_device()
    free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cfg = load_config(str(code_dir / "configs" / "magi2.json"))
    ec = cfg.evaluation_config
    stats_path = find_audio_stats(samples["model_path"], code_dir, audio_stats_override)
    audio_dir = audio_decoder_path.parent.parent if audio_decoder_path.is_file() else audio_decoder_path
    use_tile = int(samples.get("recommended_tile_size", 512)) if int(tile_size) < 0 else int(tile_size)
    fps_f = float(samples["fps"])
    tail = tail_frames(fps_f)

    vid_lats = list(samples.get("video_lats") or [samples["video_lat"]])
    aud_lats = list(samples.get("audio_lats") or [samples["audio_lat"]])
    n_clips = len(vid_lats)

    print(f"[MAGI2-W4A8] Batch decoding {n_clips} clips (tile_size={use_tile}) ...", flush=True)
    images_list: list[torch.Tensor] = []
    turbo = get_turbo_vaed(str(video_decoder_path), device, torch.bfloat16)
    try:
        for i, vlat in enumerate(vid_lats):
            check_interrupted()
            vid = _decode_video_tiled(turbo, vlat[None], device, spatial_stride=ec.vae_stride[1], tile_size=use_tile)
            frames = vid.float().mul(0.5).add(0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu()
            if tail > 0:
                frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)
            images_list.append(frames)
            del vid
    finally:
        del turbo
        free_memory(device, unload_models=False)

    audios_list: list[dict] = []
    audio_vae = AudioVAE(str(audio_dir), str(stats_path), device=device)
    try:
        sr = int(audio_vae.sample_rate)
        for i, alat in enumerate(aud_lats):
            check_interrupted()
            waveform = audio_vae.decode(alat.to(device)).float().cpu()
            target_samples = round(images_list[i].shape[0] * sr / fps_f)
            waveform = waveform[..., :target_samples].contiguous()
            audios_list.append({"waveform": waveform.unsqueeze(0), "sample_rate": sr})
        stats = mem_str(device)
    finally:
        del audio_vae
        free_memory(device, unload_models=False)

    print(
        f"[MAGI2-W4A8] Batch decode done ({n_clips} clips) | "
        f"frames={tuple(images_list[0].shape)} | {stats}",
        flush=True,
    )
    return images_list, audios_list, fps_f
