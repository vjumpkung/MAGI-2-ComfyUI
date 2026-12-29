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
                    "tooltip": "12-thread unbuffered pinned NVMe streaming (Linux O_DIRECT / Windows FILE_FLAG_NO_BUFFERING) bypasses OS page-cache thrashing for 2.2x-2.6x faster reads. Automatically falls back if unsupported.",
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
                    "tooltip": "Select magi2_w4a8_int.safetensors or w4a8_sharded/ inside models/diffusion_models/ (models/magi2/ also supported).",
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
                    "tooltip": "Optional direct path to a single .safetensors file, a w4a8_sharded/ folder, or model.safetensors.index.json on an external NVMe SSD.",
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
                    "tooltip": "auto prefers qwen3.5_27b_w4a8_int.safetensors (0.90 GiB VRAM) over BF16 (49.3 GiB). Ignored when a native CLIP wire is connected.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A red fox walks across fresh snow beside a quiet pine forest at sunrise. Soft wind moves through the pines with gentle crunching footsteps. No music or speech.",
                    "tooltip": "Natural prose, 3-part prompt, or official MAGI-2 enhancer JSON (auto-rendered to Markdown). When references is connected, @ImageN/@FigureN -> figure_N, @VideoN -> video_N, @AudioN -> audio_N, @RefN -> ref_N automatically.",
                }),
            },
            "optional": {
                "clip": ("CLIP", {
                    "tooltip": "Optional native ComfyUI Load CLIP wire (load qwen3.5_27b_w4a8_int.safetensors from models/text_encoders/). Applies MAGI-2's chat template, layer -3, and prompt slicing automatically. Leave unconnected to use the built-in 0.90 GiB VRAM streaming loader.",
                }),
                "references": ("MAGI2_REF_SPEC", {
                    "tooltip": "Optional R2V reference media chain from MAGI-2 W4A8 · Reference Media (R2V). Automatically converts @ImageN/@FigureN/@VideoN/@AudioN/@RefN tags to MAGI-2 slot labels. Requires the built-in W4A8 Qwen3.5-27B encoder (leave clip unconnected).",
                }),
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
        clip=None,
        references=None,
        tokenizer_dir: str = "",
        magi2_code_dir: str = "",
    ):
        from .backend.pipeline import encode_text, encode_text_native_clip

        if clip is not None:
            if references is not None:
                raise ValueError(
                    "Reference-to-Video (R2V) requires the built-in W4A8 Qwen3.5-27B text encoder (vision tower). "
                    "Leave the native CLIP wire unconnected when using R2V references."
                )
            return (encode_text_native_clip(clip, prompt),)
        te_path = resolve_asset("text_encoder", text_encoder)
        code_dir = find_magi2_code_dir(magi2_code_dir)
        ref_groups = references["groups"] if references is not None else None
        return (encode_text(te_path, prompt, code_dir, tokenizer_override=tokenizer_dir, reference_groups=ref_groups),)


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
                    "tooltip": "Wan2.2_VAE.pth inside models/vae/ (models/magi2/ also supported).",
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
    "Expert Reuse (1.5x, Live Attn)",
]

_MAGI2_SAMPLERS = [
    "euler",
    "euler_ancestral",
    "heun",
    "heunpp2",
    "dpm_2",
    "dpmpp_2s_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_3m_sde",
    "res_multistep",
    "res_multistep_ancestral",
    "uni_pc",
    "uni_pc_bh2",
    "deis",
    "ipndm",
    "er_sde",
    "sa_solver",
]

_MAGI2_SCHEDULERS = [
    "magi2_shifted",
    "simple",
    "normal",
    "sgm_uniform",
    "beta",
    "karras",
    "exponential",
    "ddim_uniform",
    "linear_quadratic",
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
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.5}),
                "fps": ([12.5, 25.0], {"default": 12.5}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 32}),
                "top_k": ("INT", {"default": 8, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "cache_mode": (_CACHE_MODES, {
                    "default": "Off (Exact)",
                    "tooltip": "MoE step caching (0 GiB extra VRAM): Fast/Turbo skip MoE layers via First-Block Residual Cache; Expert Reuse (1.5x, Live Attn) reuses MoE routed outputs every 2nd step after warmup while keeping Attention + Shared/Modality MLP + Audio live (10 MoE SSD reads out of 16).",
                }),
                "batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 16,
                    "tooltip": "Layer-shared multi-clip batching: generates N videos (seeds seed..seed+N-1) reading the 256 GiB model from SSD ONCE per step (~0 extra VRAM, huge per-video speedup!).",
                }),
            },
            "optional": {
                "first_frame": ("MAGI2_FIRST_FRAME",),
                "sampler_name": (_MAGI2_SAMPLERS, {
                    "default": "euler",
                    "tooltip": "Sampling algorithm via ComfyUI's native sampler registry (ignored when a SAMPLER wire is connected).",
                }),
                "scheduler": (_MAGI2_SCHEDULERS, {
                    "default": "magi2_shifted",
                    "tooltip": "Noise schedule (ignored when a SIGMAS wire is connected). magi2_shifted is Sand AI's official shifted schedule.",
                }),
                "video_shift": ("FLOAT", {
                    "default": 7.0, "min": 0.5, "max": 15.0, "step": 0.5,
                    "tooltip": "Video flow-matching time shift (official default: 7.0).",
                }),
                "audio_shift": ("FLOAT", {
                    "default": 3.0, "min": 0.5, "max": 15.0, "step": 0.5,
                    "tooltip": "Audio flow-matching time shift (official default: 3.0).",
                }),
                "sampler": ("SAMPLER", {
                    "tooltip": "Optional native ComfyUI SAMPLER wire (e.g. KSamplerSelect, ClownsharKSampler, Res4Lyf). Overrides sampler_name.",
                }),
                "sigmas": ("SIGMAS", {
                    "tooltip": "Optional native ComfyUI SIGMAS wire (e.g. BasicScheduler, BetaSamplingScheduler, SplitSigmas). Overrides steps & scheduler.",
                }),
                "attention_backend": (["Default", "Flash H8", "SageAttention", "Sol Sparse"], {
                    "default": "Default",
                    "tooltip": "Default keeps native attention. Flash H8 reduces temporary VRAM. SageAttention 2 and experimental Comfy Kitchen Sol Sparse approximate attention and may alter motion or audio.",
                }),
                "ref_latents": ("MAGI2_REF_LATENTS", {
                    "tooltip": "Optional encoded R2V references from MAGI-2 W4A8 · Encode References (R2V).",
                }),
                "save_resume_checkpoint": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Atomically save latents after every denoising step (~3-6 MB) and auto-resume matching runs after a crash or cancel. Deleted automatically on completion.",
                }),
                "preview_step": ("INT", {
                    "default": 0, "min": 0, "max": 64,
                    "tooltip": "Render a live ComfyUI preview starting at this step (e.g. 5 or 6) and every 2 steps after, so bad seeds can be cancelled early. 0 disables.",
                }),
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
        batch_size: int = 1,
        first_frame=None,
        sampler_name: str = "euler",
        scheduler: str = "magi2_shifted",
        video_shift: float = 7.0,
        audio_shift: float = 3.0,
        sampler=None,
        sigmas=None,
        ref_latents=None,
        attention_backend="Default",
        save_resume_checkpoint: bool = False,
        preview_step: int = 0,
    ):
        from .backend.pipeline import sample_latents

        pbar = None
        try:
            from comfy.utils import ProgressBar  # type: ignore

            pbar = ProgressBar(40 * int(steps))
        except ImportError:
            pass

        def _on_progress(cur: int, total: int, preview=None) -> None:
            if pbar is not None:
                if preview is not None:
                    pbar.update_absolute(cur, total, preview=preview)
                else:
                    pbar.update_absolute(cur, total)

        return (
            sample_latents(
                model, cond, int(width), int(height), float(seconds), float(fps),
                int(steps), int(top_k), int(seed),
                first_frame=first_frame, progress_cb=_on_progress, cache_mode=cache_mode, batch_size=int(batch_size),
                sampler_name=sampler_name, scheduler=scheduler,
                video_shift=float(video_shift), audio_shift=float(audio_shift),
                sampler=sampler, sigmas=sigmas, ref_latents=ref_latents,
                attention_backend=attention_backend,
                save_resume_checkpoint=bool(save_resume_checkpoint),
                preview_step=int(preview_step),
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
                    "tooltip": "turbo_vae folder inside models/vae/ (models/magi2/ also supported).",
                }),
                "audio_decoder": (choices_for("audio_decoder"), {
                    "tooltip": "ear_vae folder or ear_vae_44k.pyt inside models/vae/ (models/magi2/ also supported).",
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
                "clip_index": ("INT", {
                    "default": 0, "min": 0, "max": 15,
                    "tooltip": "Which clip to decode when Sampler batch_size > 1 (0..batch_size-1).",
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
        clip_index: int = 0,
    ):
        from .backend.pipeline import decode_samples

        vid_path = resolve_asset("video_decoder", video_decoder)
        aud_path = resolve_asset("audio_decoder", audio_decoder)
        return decode_samples(samples, vid_path, aud_path, tile_size=int(tile_size), audio_stats_override=audio_stats_override, clip_index=int(clip_index))


_DEFAULT_BATCH_PROMPTS = """A red fox walks across fresh snow beside a quiet pine forest at sunrise. Soft wind and gentle crunching footsteps. No music or speech.
---
A cyberpunk street vendor flips steaming noodles under glowing neon signs in steady evening rain. Sizzling wok and distant traffic hum. No music.
---
An armored knight walks slowly through a misty ancient courtyard as wind whistles through stone arches and crows call overhead. No music."""


class MAGI2W4A8PromptBatch:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode_batch"
    DESCRIPTION = "Stack 1..16 distinct prompts into one MAGI2_COND so Sampler reads the 256 GiB model from SSD ONCE per step for all prompts together."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder": (choices_for("text_encoder"), {
                    "tooltip": "auto prefers qwen3.5_27b_w4a8_int.safetensors (0.90 GiB VRAM). Ignored when a native CLIP wire is connected.",
                }),
                "prompts": ("STRING", {
                    "multiline": True,
                    "default": _DEFAULT_BATCH_PROMPTS,
                    "tooltip": "Enter up to 16 prompts separated by the chosen separator (default: a line containing '---').",
                }),
                "separator": (["---", "blank_line", "newline"], {
                    "default": "---",
                    "tooltip": "How to split prompts: '---' (line with three dashes), 'blank_line' (empty line), or 'newline' (one prompt per line).",
                }),
            },
            "optional": {
                "clip": ("CLIP", {
                    "tooltip": "Optional native ComfyUI Load CLIP wire (qwen3.5_27b_w4a8_int.safetensors). Leave unconnected for built-in 0.90 GiB streaming loader.",
                }),
                "cond_append": ("MAGI2_COND", {
                    "tooltip": "Optional previous MAGI2_COND to append these prompts to (up to 16 total clips).",
                }),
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

    def encode_batch(
        self,
        text_encoder: str,
        prompts: str,
        separator: str = "---",
        clip=None,
        cond_append=None,
        tokenizer_dir: str = "",
        magi2_code_dir: str = "",
    ):
        from .backend.pipeline import encode_text_batch, merge_conds, parse_prompt_batch

        prompt_list = parse_prompt_batch(prompts, separator=separator)
        if clip is not None:
            res = encode_text_batch(None, prompt_list, None, clip=clip)
        else:
            te_path = resolve_asset("text_encoder", text_encoder)
            code_dir = find_magi2_code_dir(magi2_code_dir)
            res = encode_text_batch(te_path, prompt_list, code_dir, tokenizer_override=tokenizer_dir)
        if cond_append is not None:
            res = merge_conds(cond_append, res)
        return (res,)


class MAGI2W4A8DecodeBatch:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "decode_all"
    DESCRIPTION = "Decode ALL clips from a multi-prompt or batch_size > 1 run in one pass (loads TurboVAED & EAR_VAE once). Connect directly to CreateVideo -> SaveVideo."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("MAGI2_SAMPLES",),
                "video_decoder": (choices_for("video_decoder"), {
                    "tooltip": "turbo_vae folder inside models/vae/ (models/magi2/ also supported).",
                }),
                "audio_decoder": (choices_for("audio_decoder"), {
                    "tooltip": "ear_vae folder or ear_vae_44k.pyt inside models/vae/ (models/magi2/ also supported).",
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

    def decode_all(
        self,
        samples: dict,
        video_decoder: str,
        audio_decoder: str,
        tile_size: int = -1,
        audio_stats_override: str = "",
    ):
        from .backend.pipeline import decode_samples_batch

        vid_path = resolve_asset("video_decoder", video_decoder)
        aud_path = resolve_asset("audio_decoder", audio_decoder)
        return decode_samples_batch(
            samples, vid_path, aud_path, tile_size=int(tile_size), audio_stats_override=audio_stats_override
        )


class MAGI2W4A8ReferenceMedia:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_REF_SPEC",)
    RETURN_NAMES = ("references",)
    FUNCTION = "build"
    DESCRIPTION = "Add up to 4 reference images, a video (native Load Video or path, optionally with its audio), or standalone audio (native Load Audio or path). Chain nodes via prev_refs (official max: 50 images, 10 videos, 10 audios) in order: ref_1, ref_2, ... (or figure_1, video_1, audio_1)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "prev_refs": ("MAGI2_REF_SPEC", {
                    "tooltip": "Optional previous Reference Media node to chain additional slots (up to MAGI-2's official 50 images, 10 videos, 10 audios).",
                }),
                "image": ("IMAGE", {
                    "tooltip": "Optional reference image #1 tensor (takes precedence over image_path).",
                }),
                "image_2": ("IMAGE", {
                    "tooltip": "Optional reference image #2 tensor.",
                }),
                "image_3": ("IMAGE", {
                    "tooltip": "Optional reference image #3 tensor.",
                }),
                "image_4": ("IMAGE", {
                    "tooltip": "Optional reference image #4 tensor.",
                }),
                "video": ("VIDEO", {
                    "tooltip": "Optional native ComfyUI Load Video wire (2-30 s; takes precedence over video_path).",
                }),
                "audio": ("AUDIO", {
                    "tooltip": "Optional native ComfyUI Load Audio wire (takes precedence over audio_path). Paired with video when both are set, otherwise standalone.",
                }),
                "image_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional file path to a reference image (used when image socket is unconnected).",
                }),
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional file path to a reference video (2-30 s; used when video socket is unconnected).",
                }),
                "audio_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional file path to a reference audio file (2-30 s; used when audio socket is unconnected).",
                }),
                "include_video_audio": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "When video / video_path is provided without a separate audio input/path, also pass the video's own audio track (auto-skipped if silent).",
                }),
            },
        }

    def build(
        self,
        prev_refs=None,
        image=None,
        image_2=None,
        image_3=None,
        image_4=None,
        video=None,
        audio=None,
        image_path: str = "",
        video_path: str = "",
        audio_path: str = "",
        include_video_audio: bool = True,
    ):
        from .backend.pipeline import build_reference_spec

        return (
            build_reference_spec(
                prev_refs=prev_refs,
                image=image,
                image_2=image_2,
                image_3=image_3,
                image_4=image_4,
                video=video,
                audio=audio,
                image_path=image_path,
                video_path=video_path,
                audio_path=audio_path,
                include_video_audio=bool(include_video_audio),
            ),
        )


class MAGI2W4A8EncodeReferences:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_REF_LATENTS",)
    RETURN_NAMES = ("ref_latents",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode chained R2V references (images/videos via Wan2.2 VAE, audio via EAR_VAE 44.1 kHz) for MAGI-2 W4A8 · Sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "references": ("MAGI2_REF_SPEC",),
                "vae": (choices_for("vae"), {
                    "tooltip": "Wan2.2_VAE.pth inside models/vae/ (models/magi2/ also supported) for image/video references.",
                }),
                "audio_decoder": (choices_for("audio_decoder"), {
                    "tooltip": "ear_vae folder or ear_vae_44k.pyt inside models/vae/ (models/magi2/ also supported) for audio references.",
                }),
            },
            "optional": {
                "audio_stats_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to audio_latent_stats.safetensors. Leave empty to auto-detect.",
                }),
                "magi2_code_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to SandAI-org/MAGI-2 repo. Leave empty to auto-detect.",
                }),
            },
        }

    def encode(
        self,
        references: dict,
        vae: str,
        audio_decoder: str,
        audio_stats_override: str = "",
        magi2_code_dir: str = "",
    ):
        from .backend.pipeline import encode_references

        vae_path = resolve_asset("vae", vae)
        aud_path = resolve_asset("audio_decoder", audio_decoder)
        code_dir = find_magi2_code_dir(magi2_code_dir)
        return (
            encode_references(
                references,
                vae_path=vae_path,
                audio_decoder_path=aud_path,
                code_dir=code_dir,
                audio_stats_override=audio_stats_override,
            ),
        )


class MAGI2W4A8PromptFormat:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "format"
    DESCRIPTION = "Convert MAGI-2 Prompt Guide @tags (@ImageN/@VideoN/@AudioN -> figure_N/video_N/audio_N), render official enhancer JSON to Markdown, or assemble structured 3-part prompts."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Paste a Prompt Guide prompt (with @Image1/@Video1/@Audio1 tags) or an official MAGI-2 enhancer JSON caption.",
                }),
                "convert_at_tags": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Convert @ImageN/@FigureN -> figure_N, @VideoN -> video_N, @AudioN -> audio_N, @RefN -> ref_N (email-safe).",
                }),
                "render_json_to_markdown": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Detect official MAGI-2 enhancer JSON (global_layer/dynamic_layer or global_caption/shot_timeline) and render it to exact MAGI-2 Markdown.",
                }),
            },
            "optional": {
                "visual_and_subject": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Style, setting, lighting, and subject description (or R2V identity anchors).",
                }),
                "action_and_camera": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Chronological motion beats and camera movement matching the target clip duration.",
                }),
                "audio_and_dialogue": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Spoken dialogue in quotes, SFX, ambience, or 'No music or speech.'",
                }),
                "constraints": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional continuity or negative/style constraints.",
                }),
            },
        }

    def format(
        self,
        prompt: str = "",
        convert_at_tags: bool = True,
        render_json_to_markdown: bool = True,
        visual_and_subject: str = "",
        action_and_camera: str = "",
        audio_and_dialogue: str = "",
        constraints: str = "",
    ):
        from .backend.prompt_format import format_magi2_prompt

        return (
            format_magi2_prompt(
                prompt=prompt,
                visual_and_subject=visual_and_subject,
                action_and_camera=action_and_camera,
                audio_and_dialogue=audio_and_dialogue,
                constraints=constraints,
                convert_at_tags=bool(convert_at_tags),
                render_json_to_markdown=bool(render_json_to_markdown),
            ),
        )


class MAGI2W4A8LoadLoRA:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    DESCRIPTION = "Attach a MAGI-2 LoRA (e.g. 6-step Reflow distillation LoRA) in activation space. Chain multiple nodes to stack LoRAs."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MAGI2_MODEL",),
                "lora": (choices_for("lora"), {
                    "tooltip": "LoRA .safetensors under ComfyUI/models/loras/ or ComfyUI/models/magi2/loras/.",
                }),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "lora_path_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional direct path to a LoRA .safetensors file outside ComfyUI's models/loras folder.",
                }),
            },
        }

    def load_lora(self, model: dict, lora: str, strength: float = 1.0, lora_path_override: str = ""):
        lora_path = resolve_asset("lora", lora, lora_path_override)
        out = dict(model)
        out["loras"] = [*model.get("loras", []), {"path": lora_path, "strength": float(strength)}]
        return (out,)


_REGISTRY = [
    (MAGI2W4A8BlockSwap, "MAGI-2 W4A8 · Memory & Swap"),
    (MAGI2W4A8ModelLoader, "MAGI-2 W4A8 · Load Model"),
    (MAGI2W4A8LoadLoRA, "MAGI-2 W4A8 · Load LoRA"),
    (MAGI2W4A8TextEncode, "MAGI-2 W4A8 · Text Encode"),
    (MAGI2W4A8PromptFormat, "MAGI-2 W4A8 · Prompt Formatter"),
    (MAGI2W4A8PromptBatch, "MAGI-2 W4A8 · Prompt Batch"),
    (MAGI2W4A8ReferenceMedia, "MAGI-2 W4A8 · Reference Media (R2V)"),
    (MAGI2W4A8EncodeReferences, "MAGI-2 W4A8 · Encode References (R2V)"),
    (MAGI2W4A8EncodeFrame, "MAGI-2 W4A8 · Encode First Frame"),
    (MAGI2W4A8Sampler, "MAGI-2 W4A8 · Sampler"),
    (MAGI2W4A8Decode, "MAGI-2 W4A8 · Decode Video & Audio"),
    (MAGI2W4A8DecodeBatch, "MAGI-2 W4A8 · Decode Batch (All Clips)"),
]

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
