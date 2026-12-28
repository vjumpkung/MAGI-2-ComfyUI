"""Execution stages for MAGI-2 W4A8 streaming (shared by ComfyUI nodes and cli_test.py)."""

from __future__ import annotations

import gc
import importlib.machinery
import os
try:
    import resource
except ImportError:
    resource = None  # Windows
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from .paths import find_audio_stats, find_tokenizer_dir
from .qwen_w4a8 import W4A8JointTextEncoder, install_feature_capture
from .w4a8_ops import StreamingMagi2Wrapper, attention_with_sinks_sdpa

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

    if getattr(magi2_mod, "_magi2_w4a8_sinks_patched", False):
        return
    if injected_stub or getattr(sys.modules.get("flash_attn"), "flash_attn_func", None) is None:
        magi2_mod.attention_with_sinks = attention_with_sinks_sdpa
        ear_vae_mod.flash_attn_func = _sdpa_flash_attn_func
    magi2_mod._magi2_w4a8_sinks_patched = True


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


def encode_text(
    text_encoder_path: Path,
    prompt: str,
    code_dir: Path,
    tokenizer_override: str = "",
) -> dict:
    """Encode prompt with W4A8 Qwen3.5-27B (0.90 GiB VRAM) or BF16 fallback directory."""
    ensure_magi2_imports(code_dir)
    import transformers
    import inference.model.text_encoder as te_mod  # type: ignore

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
            text = encoder.encode(prompt, [])
            stats = mem_str(device)
        finally:
            encoder.close()
            del encoder
    else:
        # Upstream raises on any transformers mismatch, so relax its check only while constructing.
        validated_version = te_mod.TRANSFORMERS_VERSION
        te_mod.TRANSFORMERS_VERSION = transformers.__version__
        try:
            encoder = te_mod.JointTextEncoder(str(text_encoder_path), device=device, offload=True)
        finally:
            te_mod.TRANSFORMERS_VERSION = validated_version
        install_feature_capture(encoder.model, te_mod.FEATURE_LAYER)
        text = encoder.encode(prompt, [])
        stats = mem_str(device)
        del encoder

    free_memory(device, unload_models=False)
    tag = "W4A8" if is_w4a8 else "BF16"
    print(f"[MAGI2-W4A8] Text encoded ({tag}): {tuple(text.shape)} in {time.time() - t0:.1f}s | {stats}", flush=True)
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
    progress_cb: Callable[[int, int], None] | None = None,
    cache_mode: str = "Off (Exact)",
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

    print(
        f"[MAGI2-W4A8] {width}x{height} @ {fps:g} fps, {seconds:g}s ({T} vid / {A} aud latents), "
        f"steps={steps}, top_k={top_k}, seed={seed}, cache={cache_mode} | preset={swap.vram_preset} "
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
            progress_cb(ticks[0], int(steps) * total_layers)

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
        total_steps=int(steps),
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
    seq = Sequence(
        ec.data_proxy_config,
        grid=grid,
        fps=float(fps),
        stride=ec.vae_stride[0],
        audio_len=A,
        text=cond["text"].to(device),
        refs=References(audios=[], images=[], videos=[], audio_parents=[]),
        device=device,
    )
    print(f"[MAGI2-W4A8] Denoising {seq.valid} tokens ...", flush=True)
    try:
        video_lat, audio_lat = denoise(
            model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=int(seed), stream="base_video", device=device)[0],
            audio=sample_noise((1, A, 64), seed=int(seed), stream="base_audio", device=device)[0],
            first_frame=None if first_frame is None else first_frame.to(device),
            steps=int(steps),
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        video_cpu = video_lat.detach().cpu()
        audio_cpu = audio_lat.detach().cpu()
    finally:
        wrapper.close()
        del seq, model, wrapper
        free_memory(device, unload_models=False)

    print(f"[MAGI2-W4A8] Denoising finished in {(time.time() - step_t0[0]) / 60:.1f} min | {mem_str(device)}.", flush=True)
    return {
        "video_lat": video_cpu,
        "audio_lat": audio_cpu,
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

    print(f"[MAGI2-W4A8] Decoding video (tile_size={use_tile}) + stereo audio ...", flush=True)
    turbo = get_turbo_vaed(str(video_decoder_path), device, torch.bfloat16)
    vid = _decode_video_tiled(turbo, samples["video_lat"][None], device, spatial_stride=ec.vae_stride[1], tile_size=use_tile)
    del turbo
    free_memory(device, unload_models=False)

    frames = vid.float().mul(0.5).add(0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu()
    tail = tail_frames(fps_f)
    if tail > 0:
        frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)

    audio_vae = AudioVAE(str(audio_dir), str(stats_path), device=device)
    waveform = audio_vae.decode(samples["audio_lat"].to(device)).float().cpu()  # [2, S]
    sr = int(audio_vae.sample_rate)
    stats = mem_str(device)
    del audio_vae
    free_memory(device, unload_models=False)

    # Trim audio strictly to exact video frame duration for CreateVideo sync
    target_samples = round(frames.shape[0] * sr / fps_f)
    waveform = waveform[..., :target_samples].contiguous()
    print(f"[MAGI2-W4A8] Decode done | frames={tuple(frames.shape)} | audio={tuple(waveform.shape)}@{sr}Hz | {stats}", flush=True)
    return frames, {"waveform": waveform.unsqueeze(0), "sample_rate": sr}, fps_f
