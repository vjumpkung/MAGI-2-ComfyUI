"""Model auto-discovery and path resolution across ComfyUI's native folder_paths."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULTS = {
    "model": "magi2_w4a8_int.safetensors",
    "text_encoder": "qwen3.5_27b_w4a8_int.safetensors",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae",
    "vae": "Wan2.2_VAE.pth",
    "lora": "magi2_reflow_6step.safetensors",
}


def register_comfy_folders() -> None:
    """Register dedicated ``models/magi2`` folder inside ComfyUI without failing standalone."""
    try:
        import folder_paths  # type: ignore

        magi2_dir = os.path.join(folder_paths.models_dir, "magi2")
        if "magi2" not in folder_paths.folder_names_and_paths:
            folder_paths.folder_names_and_paths["magi2"] = ([magi2_dir], folder_paths.supported_pt_extensions)
    except Exception:
        pass


def _folder_roots(categories: tuple[str, ...]) -> list[Path]:
    roots: list[Path] = []
    try:
        import folder_paths  # type: ignore

        for cat in categories:
            try:
                roots.extend(Path(p) for p in folder_paths.get_folder_paths(cat))
            except KeyError:
                pass
        base = Path(folder_paths.models_dir)
        for cat in categories:
            roots.append(base / cat)
    except Exception:
        pass
    seen: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    return seen


def magi2_roots() -> list[Path]:
    return _folder_roots(("magi2",))


def discover_models(kind: str) -> dict[str, Path]:
    """Scan configured ComfyUI model folders for MAGI-2 assets without opening weights."""
    result: dict[str, Path] = {}
    if kind == "model":
        roots = _folder_roots(("diffusion_models", "magi2"))
    elif kind == "text_encoder":
        roots = _folder_roots(("text_encoders", "clip", "magi2"))
    elif kind in ("video_decoder", "audio_decoder", "vae"):
        roots = _folder_roots(("vae", "magi2"))
    elif kind == "lora":
        roots = _folder_roots(("loras", "magi2"))
        roots.extend([r / "loras" for r in _folder_roots(("magi2",))])
    else:
        raise KeyError(f"Unknown MAGI-2 asset kind: {kind}")

    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
            if child.name.startswith("."):
                continue
            ok = False
            if kind == "model":
                if child.is_file() and child.suffix.lower() == ".safetensors" and "magi" in child.name.lower():
                    ok = True
                elif child.is_dir() and (child / "model.safetensors.index.json").is_file():
                    ok = True
            elif kind == "text_encoder":
                if child.is_file() and child.suffix.lower() == ".safetensors" and "qwen" in child.name.lower():
                    ok = True
                elif child.is_dir() and (child / "config.json").is_file() and (
                    (child / "tokenizer.json").is_file() or (child / "tokenizer_config.json").is_file()
                ):
                    ok = True
            elif kind == "video_decoder":
                ok = child.is_dir() and (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child.is_dir() and (child / "pretrained_weight" / "ear_vae_44k.pyt").is_file()
                )
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            elif kind == "lora":
                ok = child.is_file() and child.suffix.lower() == ".safetensors"
            if ok:
                result.setdefault(child.name, child)
    return result


def choices_for(kind: str) -> list[str]:
    """Return sorted UI dropdown options; keeps defaults openable even before downloading."""
    preferred = DEFAULTS[kind]
    options = sorted(discover_models(kind), key=lambda s: (s != preferred, s.casefold()))
    if kind == "text_encoder":
        return list(dict.fromkeys(["auto", *options, preferred]))
    return options or [preferred]


def resolve_asset(kind: str, name: str, override: str = "") -> Path:
    """Resolve a dropdown name or explicit override path (safe for external NVMe SSDs)."""
    if override and override.strip():
        p = Path(override.strip()).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"MAGI-2 {kind} override not found: {p}")
        return p

    options = discover_models(kind)
    if kind == "text_encoder" and name == "auto":
        # Prefer quantized W4A8 Qwen3.5-27B file if present (0.90 GiB VRAM vs 49.3 GiB BF16)
        w4 = [p for k, p in options.items() if p.is_file() and "w4a8" in k.lower()]
        if w4:
            return w4[0]
        if options:
            return next(iter(options.values()))
        raise FileNotFoundError(
            "No Qwen3.5-27B text encoder found in models/text_encoders (or models/magi2)."
        )

    if name in options:
        return options[name]

    # Also allow passing a direct absolute/relative path in standalone CLI or custom graphs
    direct = Path(name).expanduser()
    if direct.exists():
        return direct.resolve()

    raise FileNotFoundError(
        f"MAGI-2 {kind} {name!r} was not found under {', '.join(str(r) for r in _folder_roots(('diffusion_models', 'text_encoders', 'vae', 'magi2')))}."
    )


def find_magi2_code_dir(override: str = "") -> Path:
    """Auto-locate the cloned ``SandAI-org/MAGI-2`` repository."""
    candidates: list[Path] = []
    if override and override.strip():
        candidates.append(Path(override.strip()).expanduser())
    env_dir = os.environ.get("MAGI2_CODE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend([
        repo_root / "MAGI-2",
        repo_root.parent / "MAGI-2",
        repo_root.parent.parent / "MAGI-2",
        Path("/app/workspace/MAGI-2"),
    ])
    for cand in candidates:
        if (cand / "configs" / "magi2.json").is_file() and (cand / "inference" / "model" / "magi2.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate SandAI-org/MAGI-2 repo (configs/magi2.json). "
        "Clone it next to ComfyUI or set magi2_code_dir / MAGI2_CODE_DIR."
    )


def find_tokenizer_dir(text_encoder_path: Path, code_dir: Path, override: str = "") -> Path:
    """Locate Qwen3.5-27B tokenizer/config JSON directory (does NOT require BF16 shards)."""
    candidates: list[Path] = []
    if override and override.strip():
        candidates.append(Path(override.strip()).expanduser())
    if text_encoder_path.is_dir():
        candidates.append(text_encoder_path)
    else:
        candidates.append(text_encoder_path.parent)
        candidates.append(text_encoder_path.parent / "text_encoder")
    candidates.append(code_dir / "ckpt" / "text_encoder")
    for root in _folder_roots(("text_encoders", "clip", "magi2")):
        candidates.append(root / "Qwen3.5-27B")
        candidates.append(root / "text_encoder")
    for cand in candidates:
        if cand.is_dir() and (cand / "config.json").is_file() and (
            (cand / "tokenizer.json").is_file() or (cand / "tokenizer_config.json").is_file()
        ):
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate Qwen3.5-27B tokenizer/config JSON files. "
        "Place config.json + tokenizer files in models/text_encoders/Qwen3.5-27B (or models/magi2/text_encoder) or pass tokenizer_dir."
    )


def find_audio_stats(model_path: Path, code_dir: Path, override: str = "") -> Path:
    """Locate ``audio_latent_stats.safetensors``."""
    candidates: list[Path] = []
    if override and override.strip():
        candidates.append(Path(override.strip()).expanduser())
    if model_path.is_dir():
        candidates.append(model_path / "audio_latent_stats.safetensors")
        candidates.append(model_path.parent / "audio_latent_stats.safetensors")
    else:
        candidates.append(model_path.parent / "audio_latent_stats.safetensors")
        candidates.append(model_path.parent.parent / "audio_latent_stats.safetensors")
    for root in _folder_roots(("diffusion_models", "vae", "magi2")):
        candidates.append(root / "audio_latent_stats.safetensors")
    candidates.append(code_dir / "ckpt" / "base" / "audio_latent_stats.safetensors")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate audio_latent_stats.safetensors. "
        "Download it to models/diffusion_models/ (or next to your checkpoint) or pass audio_stats_override."
    )


def is_valid_magi2_checkpoint(path: Path) -> bool:
    if path.is_file() and path.suffix.lower() == ".safetensors":
        return True
    if path.is_file() and path.name.endswith(".index.json"):
        return True
    if path.is_dir() and (path / "model.safetensors.index.json").is_file():
        return True
    return False
