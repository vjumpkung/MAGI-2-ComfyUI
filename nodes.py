"""ComfyUI bindings for MAGI-2 W4A8. Importing never opens weights or initializes CUDA."""

from __future__ import annotations

from .backend.paths import (
    choices_for,
    find_magi2_code_dir,
    is_valid_magi2_checkpoint,
    register_comfy_folders,
    resolve_asset,
)

register_comfy_folders()

_VRAM_PRESETS = [
    "Auto (Detect GPU)",
    "8-12 GB (Ultra Low VRAM)",
    "16 GB (Low VRAM)",
    "24 GB (Balanced)",
    "32 GB (Fast)",
    "Manual",
]


def _check_dimensions(width: int | None, height: int | None) -> bool | str:
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048 (got {value})."
    return True


def _dimension_inputs() -> dict:
    return {
        "width": ("INT", {
            "default": 640, "min": 64, "max": 2048, "step": 16,
            "tooltip": "Output width (multiple of 16). Recommended: 640 (fast 352p), 896 (540p), 1280 (720p).",
        }),
        "height": ("INT", {
            "default": 352, "min": 64, "max": 2048, "step": 16,
            "tooltip": "Output height (multiple of 16). Recommended: 352 (fast 352p), 512 (540p), 720 (720p).",
        }),
    }


class MAGI2W4A8BlockSwap:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Configure GPU preset, NVMe streaming, RAM/VRAM caching, and Triton grouped MoE batching for low-cost PCs."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vram_preset": (_VRAM_PRESETS, {
                    "default": "Auto (Detect GPU)",
                    "tooltip": "Auto queries ComfyUI free VRAM and selects safe cache, expert batch, chunk, and tile sizes. Choose Manual to use explicit values below.",
                }),
                "experts_per_batch": ("INT", {
                    "default": 64, "min": 8, "max": 256, "step": 8,
                    "tooltip": "Active MoE experts unpacked per Triton batch (Manual mode). Lower to 16-32 on 8-12 GB cards.",
                }),
                "token_chunk": ("INT", {
                    "default": 1024, "min": 256, "max": 4096, "step": 256,
                    "tooltip": "Row chunk size for dense and shared/modality FFNs (Manual mode). Lower to 512 if OOM occurs.",
                }),
                "prefetch": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Read the next MoE head on a background thread into pinned host RAM while the GPU computes the current head.",
                }),
                "fast_grouped_mm": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use Triton grouped GEMM + activation-side Hadamard (18.7x faster MoE). Automatically falls back to comfy_kitchen CUDA if Triton is unavailable.",
                }),
                "ram_cache_gb": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 512.0, "step": 1.0,
                    "tooltip": "Pin up to this many GiB of packed layers in host RAM to avoid NVMe thrashing across steps. Auto-capped to leave >= 8 GiB free RAM (cgroup-aware).",
                }),
                "vram_cache_gb": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 512.0, "step": 1.0,
                    "tooltip": "Keep packed MoE layers permanently on GPU (Manual mode). Leave 0 on 8-16 GB cards.",
                }),
                "direct_io": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Linux 12-thread O_DIRECT pinned streaming bypasses OS page-cache thrashing for 2.2x-2.6x faster NVMe reads. Automatically falls back on Windows/tmpfs.",
                }),
            }
        }

    def settings(
        self,
        vram_preset: str,
        experts_per_batch: int,
        token_chunk: int,
        prefetch: bool,
        fast_grouped_mm: bool,
        ram_cache_gb: float,
        vram_cache_gb: float,
        direct_io: bool = True,
    ):
        from .backend.pipeline import SwapConfig

        return (
            SwapConfig(
                vram_preset=vram_preset,
                experts_per_batch=int(experts_per_batch),
                token_chunk=int(token_chunk),
                prefetch=bool(prefetch),
                fast_grouped_mm=bool(fast_grouped_mm),
                ram_cache_gb=float(ram_cache_gb),
                vram_cache_gb=float(vram_cache_gb),
                direct_io=bool(direct_io),
            ),
        )


class MAGI2W4A8ModelLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Load a MAGI-2 W4A8 checkpoint (single .safetensors file or w4a8_sharded/ directory) without loading the whole model into RAM."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (choices_for("model"), {
                    "tooltip": "Select magi2_w4a8_int.safetensors or w4a8_sharded/ inside models/magi2/ or models/diffusion_models/.",
                }),
            },
            "optional": {
                "swap": ("MAGI2_SWAP", {
                    "tooltip": "Optional memory settings node. When unconnected, Auto (Detect GPU) is used.",
                }),
                "magi2_code_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to cloned SandAI-org/MAGI-2 repo. Leave empty to auto-detect.",
                }),
                "model_path_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional direct path to a checkpoint on an external NVMe SSD.",
                }),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None, model_path_override=""):
        if model is None and not model_path_override:
            return "Select a MAGI-2 W4A8 model or provide model_path_override."
        try:
            p = resolve_asset("model", model or "", model_path_override)
            if not is_valid_magi2_checkpoint(p):
                return f"Expected a .safetensors file or sharded directory with model.safetensors.index.json: {p}"
        except Exception as exc:
            return str(exc)
        return True

    def load(
        self,
        model: str,
        swap=None,
        magi2_code_dir: str = "",
        model_path_override: str = "",
    ):
        from .backend.pipeline import SwapConfig

        model_path = resolve_asset("model", model, model_path_override)
        if not is_valid_magi2_checkpoint(model_path):
            raise FileNotFoundError(f"Invalid MAGI-2 checkpoint: {model_path}")
        code_dir = find_magi2_code_dir(magi2_code_dir)
        return ({
            "model_path": model_path,
            "code_dir": code_dir,
            "swap": swap if swap is not None else SwapConfig(),
        },)


class MAGI2W4A8TextEncode:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode prompt using streamed W4A8 Qwen3.5-27B (0.90 GiB peak VRAM, cached by ComfyUI across seed changes)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder": (choices_for("text_encoder"), {
                    "tooltip": "auto prefers qwen3.5_27b_w4a8_int.safetensors (0.90 GiB VRAM) over BF16 (49.3 GiB).",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A red fox walks across fresh snow beside a quiet pine forest at sunrise. Soft wind moves through the pines with gentle crunching footsteps. No music or speech.",
                }),
            },
            "optional": {
                "tokenizer_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to Qwen3.5-27B config/tokenizer JSON folder. Leave empty to auto-detect.",
                }),
                "magi2_code_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to SandAI-org/MAGI-2 repo. Leave empty to auto-detect.",
                }),
            },
        }

    def encode(
        self,
        text_encoder: str,
        prompt: str,
        tokenizer_dir: str = "",
        magi2_code_dir: str = "",
    ):
        from .backend.pipeline import encode_text

        te_path = resolve_asset("text_encoder", text_encoder)
        code_dir = find_magi2_code_dir(magi2_code_dir)
        return (encode_text(te_path, prompt, code_dir, tokenizer_override=tokenizer_dir),)


class MAGI2W4A8EncodeFrame:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_FIRST_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode an opening image with Wan2.2 VAE for Image-to-Video. Match width/height with Sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": (choices_for("vae"), {
                    "tooltip": "Wan2.2_VAE.pth inside models/magi2/ or models/vae/.",
                }),
                "image": ("IMAGE",),
                **_dimension_inputs(),
            },
            "optional": {
                "magi2_code_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to SandAI-org/MAGI-2 repo. Leave empty to auto-detect.",
                }),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None):
        return _check_dimensions(width, height)

    def encode(self, vae: str, image, width: int, height: int, magi2_code_dir: str = ""):
        from .backend.pipeline import encode_first_frame

        vae_path = resolve_asset("vae", vae)
        code_dir = find_magi2_code_dir(magi2_code_dir)
        return (encode_first_frame(vae_path, image, int(width), int(height), code_dir),)


_CACHE_MODES = [
    "Off (Exact)",
    "Fast (1.5x)",
    "Turbo (1.9x)",
]


class MAGI2W4A8Sampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "sample"
    DESCRIPTION = "Generate synchronized video + stereo audio latents with Triton grouped MoE, per-layer progress, and instant Cancel."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MAGI2_MODEL",),
                "cond": ("MAGI2_COND",),
                **_dimension_inputs(),
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "fps": ([12.5, 25.0], {"default": 12.5}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 32}),
                "top_k": ("INT", {"default": 8, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "cache_mode": (_CACHE_MODES, {
                    "default": "Off (Exact)",
                    "tooltip": "First-Block Residual Cache: skips all 36 MoE layers on low-drift middle steps (0 GiB extra VRAM). Fast ~1.5x, Turbo ~1.9x.",
                }),
            },
            "optional": {
                "first_frame": ("MAGI2_FIRST_FRAME",),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and float(fps) not in (12.5, 25.0):
            return "Choose 12.5 or 25.0 fps."
        return _check_dimensions(width, height)

    def sample(
        self,
        model: dict,
        cond: dict,
        width: int,
        height: int,
        seconds: float,
        fps: float,
        steps: int,
        top_k: int,
        seed: int,
        cache_mode: str = "Off (Exact)",
        first_frame=None,
    ):
        from .backend.pipeline import sample_latents

        pbar = None
        try:
            from comfy.utils import ProgressBar  # type: ignore

            pbar = ProgressBar(40 * int(steps))
        except ImportError:
            pass

        def _on_progress(cur: int, total: int) -> None:
            if pbar is not None:
                pbar.update_absolute(cur, total)

        return (
            sample_latents(
                model, cond, int(width), int(height), float(seconds), float(fps),
                int(steps), int(top_k), int(seed),
                first_frame=first_frame, progress_cb=_on_progress, cache_mode=cache_mode,
            ),
        )


class MAGI2W4A8Decode:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "Decode video (tiled TurboVAED with OOM auto-retry) and frame-synced 44.1 kHz stereo audio. Connect to CreateVideo -> SaveVideo."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("MAGI2_SAMPLES",),
                "video_decoder": (choices_for("video_decoder"), {
                    "tooltip": "turbo_vae folder inside models/magi2/ or models/vae/.",
                }),
                "audio_decoder": (choices_for("audio_decoder"), {
                    "tooltip": "ear_vae folder or ear_vae_44k.pyt inside models/magi2/ or models/vae/.",
                }),
                "tile_size": ("INT", {
                    "default": -1, "min": -1, "max": 2048, "step": 128,
                    "tooltip": "-1 uses GPU preset default, 0 decodes full frame, 256/512 enables smooth feathered tiling (auto-halves on OOM).",
                }),
            },
            "optional": {
                "audio_stats_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to audio_latent_stats.safetensors. Leave empty to auto-detect.",
                }),
            },
        }

    def decode(
        self,
        samples: dict,
        video_decoder: str,
        audio_decoder: str,
        tile_size: int = -1,
        audio_stats_override: str = "",
    ):
        from .backend.pipeline import decode_samples

        vid_path = resolve_asset("video_decoder", video_decoder)
        aud_path = resolve_asset("audio_decoder", audio_decoder)
        return decode_samples(samples, vid_path, aud_path, tile_size=int(tile_size), audio_stats_override=audio_stats_override)


_REGISTRY = [
    (MAGI2W4A8BlockSwap, "MAGI-2 W4A8 · Memory & Swap"),
    (MAGI2W4A8ModelLoader, "MAGI-2 W4A8 · Load Model"),
    (MAGI2W4A8TextEncode, "MAGI-2 W4A8 · Text Encode"),
    (MAGI2W4A8EncodeFrame, "MAGI-2 W4A8 · Encode First Frame"),
    (MAGI2W4A8Sampler, "MAGI-2 W4A8 · Sampler"),
    (MAGI2W4A8Decode, "MAGI-2 W4A8 · Decode Video & Audio"),
]

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
