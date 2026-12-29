#!/usr/bin/env python3
"""Download MAGI-2 W4A8 weights (sharded or single file) into standard ComfyUI model folders."""

from __future__ import annotations

import argparse
from pathlib import Path

MAIN_REPO = "Alissonerdx/MAGI-2-ComfyUI"
QWEN_REPO = "Qwen/Qwen3.5-27B"
TURBO_VAE_REPO = "sand-ai/MAGI-2-TurboVAED"
EAR_VAE_REPO = "earlab/EAR_VAE"
WAN_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"


def _default_models_root() -> Path:
    here = Path(__file__).resolve().parent
    # If placed inside ComfyUI/custom_nodes/<ext>/, default straight to ComfyUI/models
    if here.parent.name == "custom_nodes":
        return here.parent.parent / "models"
    return Path.cwd() / "models"


def _build_plan(base: Path, standard_layout: bool, quant: str, fmt: str, skip_te: bool, skip_aux: bool) -> list[dict]:
    if standard_layout:
        diff_dir = base / "diffusion_models"
        te_dir = base / "text_encoders"
        tok_dir = te_dir / "Qwen3.5-27B"
        vae_dir = base / "vae"
    else:
        # Flat layout for external NVMe folders passed via model_path_override
        diff_dir = base
        te_dir = base
        tok_dir = base / "text_encoder"
        vae_dir = base

    plan: list[dict] = []
    if quant == "qtip2":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 QTIP TCQ 2-bit sharded (38 shards + model.safetensors.index.json, ~128 GiB, ~3.46 GiB/shard)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["qtip_2bit_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 QTIP TCQ 2-bit single file (127.84 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_qtip_2bit.safetensors",
                "local_dir": diff_dir,
            })
    elif fmt == "sharded":
        plan.append({
            "kind": "snapshot",
            "label": "MAGI-2 W4A8 sharded (41 shards + model.safetensors.index.json, ~256 GiB)",
            "repo_id": MAIN_REPO,
            "allow_patterns": ["w4a8_sharded/**"],
            "local_dir": diff_dir,
        })
    else:
        plan.append({
            "kind": "file",
            "label": "MAGI-2 W4A8 single file (256.09 GiB)",
            "repo_id": MAIN_REPO,
            "filename": "magi2_w4a8_int.safetensors",
            "local_dir": diff_dir,
        })

    plan.append({
        "kind": "file",
        "label": "Audio latent normalization stats (672 B)",
        "repo_id": MAIN_REPO,
        "filename": "audio_latent_stats.safetensors",
        "local_dir": diff_dir,
    })

    if not skip_te:
        plan.append({
            "kind": "file",
            "label": "Qwen3.5-27B W4A8 text encoder (17.00 GiB, 0.90 GiB VRAM streamed)",
            "repo_id": MAIN_REPO,
            "filename": "qwen3.5_27b_w4a8_int.safetensors",
            "local_dir": te_dir,
        })

    if not skip_aux:
        plan.extend([
            {
                "kind": "snapshot",
                "label": "Qwen3.5-27B tokenizer/config JSONs only (no BF16 shards)",
                "repo_id": QWEN_REPO,
                "allow_patterns": ["*.jinja", "*.json", "*.txt", "tokenizer.model"],
                "ignore_patterns": ["*.safetensors", "*.safetensors.index.json", "*.bin"],
                "local_dir": tok_dir,
            },
            {
                "kind": "snapshot",
                "label": "TurboVAED video decoder",
                "repo_id": TURBO_VAE_REPO,
                "local_dir": vae_dir / "turbo_vae",
            },
            {
                "kind": "snapshot",
                "label": "EAR_VAE 44.1 kHz stereo audio decoder",
                "repo_id": EAR_VAE_REPO,
                "allow_patterns": ["pretrained_weight/ear_vae_44k.pyt", "*.json", "config/**"],
                "local_dir": vae_dir / "ear_vae",
            },
            {
                "kind": "file",
                "label": "Wan2.2_VAE.pth (for Image-to-Video first frame)",
                "repo_id": WAN_VAE_REPO,
                "filename": "Wan2.2_VAE.pth",
                "local_dir": vae_dir,
            },
        ])
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download MAGI-2 weights (QTIP TCQ 2-bit or W4A8) into standard ComfyUI folders."
    )
    ap.add_argument(
        "--quant",
        choices=["qtip2", "w4a8"],
        default="qtip2",
        help="Quantization variant: 'qtip2' (127.84 GiB, 3x faster, recommended for <=32 GB VRAM, default) or 'w4a8' (256.09 GiB, highest fidelity).",
    )
    ap.add_argument(
        "--format",
        choices=["sharded", "single"],
        default="sharded",
        help="Download 'sharded' (default, resumable ~3.5 GiB shards) or 'single' unified .safetensors file.",
    )
    ap.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Custom flat destination folder (e.g. external NVMe SSD). Omit to use standard ComfyUI/models/{diffusion_models,text_encoders,vae}.",
    )
    ap.add_argument("--skip-text-encoder", action="store_true", help="Skip qwen3.5_27b_w4a8_int.safetensors.")
    ap.add_argument("--skip-aux", action="store_true", help="Skip tokenizer JSONs, TurboVAED, EAR_VAE, and Wan2.2_VAE.pth.")
    ap.add_argument("--dry-run", action="store_true", help="Show what would be downloaded without touching the network.")
    args = ap.parse_args()

    standard_layout = args.dir is None
    base = _default_models_root().resolve() if standard_layout else args.dir.expanduser().resolve()
    plan = _build_plan(base, standard_layout, args.quant, args.format, args.skip_text_encoder, args.skip_aux)

    layout_label = "standard ComfyUI folders" if standard_layout else "custom flat folder"
    print(f"MAGI-2 ({args.quant}/{args.format}) download plan ({layout_label}) -> {base}")
    for i, item in enumerate(plan, 1):
        print(f"  [{i}/{len(plan)}] {item['label']}")
        print(f"        repo={item['repo_id']} -> {item['local_dir']}")

    if args.dry_run:
        print("\n[dry-run] No files were downloaded.")
        return 0

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    for i, item in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] Downloading: {item['label']} ...", flush=True)
        local_dir = Path(item["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        if item["kind"] == "file":
            hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["filename"],
                local_dir=str(local_dir),
            )
        else:
            kwargs = {
                "repo_id": item["repo_id"],
                "local_dir": str(local_dir),
            }
            if "allow_patterns" in item:
                kwargs["allow_patterns"] = item["allow_patterns"]
            if "ignore_patterns" in item:
                kwargs["ignore_patterns"] = item["ignore_patterns"]
            snapshot_download(**kwargs)

    if args.quant == "qtip2":
        selected = "qtip_2bit_sharded" if args.format == "sharded" else "magi2_qtip_2bit.safetensors"
    else:
        selected = "w4a8_sharded" if args.format == "sharded" else "magi2_w4a8_int.safetensors"
    print("\n[DONE] Ready! In ComfyUI -> 'MAGI-2 W4A8 · Load Model':")
    if standard_layout:
        print(f"  - Restart ComfyUI and select: {selected}")
    else:
        print(f"  - Paste in model_path_override: {base / selected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
