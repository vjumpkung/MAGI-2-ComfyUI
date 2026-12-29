#!/usr/bin/env python3
"""Standalone CLI runner exercising the exact MAGI-2-ComfyUI backend pipeline."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
pkg = importlib.import_module(_HERE.name)
pipeline = importlib.import_module(f"{_HERE.name}.backend.pipeline")


def save_mp4(images: torch.Tensor, audio: dict, fps: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = (images.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    wav = audio["waveform"][0].numpy().T  # [S, 2]
    sr = int(audio["sample_rate"])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name
    try:
        sf.write(wav_path, wav, sr)
        _, h, w, _ = frames.shape
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
            "-i", wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, input=frames.tobytes(), check=True)
    finally:
        Path(wav_path).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", required=True, help="Path to magi2_w4a8_int.safetensors or w4a8_sharded/ directory.")
    ap.add_argument("--magi2-dir", required=True, help="Path to cloned SandAI-org/MAGI-2 repository.")
    ap.add_argument("--qwen-w4a8", default="", help="Path to qwen3.5_27b_w4a8_int.safetensors (0.90 GiB VRAM).")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--resolution", default="540p", choices=["352p", "540p", "720p"])
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--vram-cache-gb", type=float, default=0.0)
    ap.add_argument("--experts-per-batch", type=int, default=64)
    ap.add_argument("--token-chunk", type=int, default=1024)
    ap.add_argument("--tile-size", type=int, default=-1)
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--no-direct-io", action="store_true")
    ap.add_argument("--cache-mode", default="Off (Exact)", choices=["Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)"])
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="magi2_shifted")
    ap.add_argument("--video-shift", type=float, default=7.0)
    ap.add_argument("--audio-shift", type=float, default=3.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    _PRESETS = {
        "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384), "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
        "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (768, 576), "3:4": (576, 768), "1:1": (672, 672), "21:9": (1024, 432)},
        "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1104, 832), "3:4": (832, 1104), "1:1": (960, 960), "21:9": (1472, 624)},
    }
    if args.width > 0 and args.height > 0:
        width, height = args.width, args.height
    else:
        width, height = _PRESETS[args.resolution][args.aspect_ratio]

    prompt = Path(args.prompt_file).read_text().strip() if args.prompt_file else args.prompt
    code_dir = Path(args.magi2_dir).expanduser().resolve()
    unet_path = Path(args.unet).expanduser().resolve()
    te_path = Path(args.qwen_w4a8).expanduser().resolve() if args.qwen_w4a8 else code_dir / "ckpt" / "text_encoder"

    swap = pipeline.SwapConfig(
        vram_preset="Manual",
        experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk,
        prefetch=not args.no_prefetch,
        fast_grouped_mm=not args.no_triton,
        ram_cache_gb=args.ram_cache_gb,
        vram_cache_gb=args.vram_cache_gb,
        direct_io=not args.no_direct_io,
    )
    model_bundle = {"model_path": unet_path, "code_dir": code_dir, "swap": swap}

    t0 = time.time()
    cond = pipeline.encode_text(te_path, prompt, code_dir)
    first_frame = None
    if args.image:
        from PIL import Image

        first_frame = pipeline.encode_first_frame(
            code_dir / "ckpt" / "vae" / "Wan2.2_VAE.pth",
            Image.open(args.image),
            width, height, code_dir,
        )
    samples = pipeline.sample_latents(
        model_bundle, cond, width, height, args.seconds, args.fps, args.steps, args.top_k, args.seed,
        first_frame=first_frame, cache_mode=args.cache_mode, batch_size=args.batch_size,
        sampler_name=args.sampler, scheduler=args.scheduler,
        video_shift=args.video_shift, audio_shift=args.audio_shift,
    )
    out_p = Path(args.output)
    n_clips = int(samples.get("batch_size", 1))
    last_images = None
    last_audio = None
    for ci in range(n_clips):
        images, audio, out_fps = pipeline.decode_samples(
            samples,
            code_dir / "ckpt" / "turbo_vae",
            code_dir / "ckpt" / "ear_vae",
            tile_size=args.tile_size,
            clip_index=ci,
        )
        dst = out_p if n_clips == 1 else out_p.with_name(f"{out_p.stem}_{ci:02d}{out_p.suffix}")
        save_mp4(images, audio, out_fps, dst)
        last_images, last_audio = images, audio
        print(f"[DONE] Saved {dst} | clip={ci+1}/{n_clips} | frames={tuple(images.shape)} | audio={tuple(audio['waveform'].shape)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[DONE] Finished {n_clips} clip(s) | total={time.time() - t0:.1f}s | per_clip={(time.time() - t0) / n_clips:.1f}s | last_stage_peak_vram={peak:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
