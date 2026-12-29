"""Activation-space LoRA loader & applicator for MAGI-2 GroupedLinear layers.

Works identically on top of W4A8, W4A16 audio/text outlier protection, BF16 fallback,
and future low-bit checkpoints because deltas are added directly in activation space.

Checkpoint format (``.safetensors``):
- ``<module_prefix>.lora_A``: ``[rank, in_features]`` (num_modality=1) or ``[num_modality, rank, in_features]``
- ``<module_prefix>.lora_B``: ``[out_features, rank]`` (num_modality=1) or ``[num_modality, out_features, rank]``
- Optional ``<module_prefix>.alpha`` scalar tensor, or file metadata ``"lora_alpha"`` (defaults to ``rank``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def load_lora_entries(lora_specs: Sequence[dict]) -> dict[str, list[tuple[Tensor, Tensor, float]]]:
    """Load one or more ``{"path": Path|str, "strength": float}`` LoRAs onto CPU BF16."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    mapping: dict[str, list[tuple[Tensor, Tensor, float]]] = {}
    for spec in lora_specs:
        strength = float(spec.get("strength", 1.0))
        if strength == 0.0:
            continue
        path = Path(spec["path"]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MAGI-2 LoRA file not found: {path}")

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        tensors = load_file(str(path), device="cpu")

        global_alpha: float | None = None
        if "lora_alpha" in meta:
            try:
                global_alpha = float(meta["lora_alpha"])
            except ValueError:
                global_alpha = None

        prefixes = sorted({k.removesuffix(".lora_A") for k in tensors if k.endswith(".lora_A")})
        loaded = 0
        for pfx in prefixes:
            b_key = f"{pfx}.lora_B"
            if b_key not in tensors:
                continue
            a = tensors[f"{pfx}.lora_A"].to(dtype=torch.bfloat16).contiguous()
            b = tensors[b_key].to(dtype=torch.bfloat16).contiguous()
            if a.ndim == 2:
                rank = int(a.shape[0])
            elif a.ndim == 3:
                rank = int(a.shape[1])
            else:
                raise ValueError(f"Unsupported lora_A shape {tuple(a.shape)} at {pfx} in {path}")
            if rank <= 0:
                continue

            alpha_key = f"{pfx}.alpha"
            if alpha_key in tensors:
                alpha = float(tensors[alpha_key].float().item())
            elif global_alpha is not None:
                alpha = global_alpha
            else:
                alpha = float(rank)

            scale = strength * (alpha / float(rank))
            mapping.setdefault(pfx, []).append((a, b, scale))
            loaded += 1

        if loaded == 0:
            raise ValueError(f"No valid *.lora_A/*.lora_B pairs found in LoRA file: {path}")
        print(f"[MAGI2-W4A8] Loaded LoRA {path.name}: {loaded} modules (strength={strength:g})", flush=True)

    return mapping


def apply_lora_delta(
    out: Tensor,
    x: Tensor,
    sizes: Sequence[int] | None,
    num_modality: int,
    adapters: Sequence[tuple[Tensor, Tensor, float]],
) -> Tensor:
    """Add activation-space LoRA delta(s) onto ``out`` matching ``GroupedLinear`` layout."""
    if not adapters or x.shape[0] == 0:
        return out

    if num_modality == 1:
        res = out
        for a, b, scale in adapters:
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D LoRA tensors for num_modality=1, got {tuple(a.shape)} / {tuple(b.shape)}")
            h = F.linear(x.to(a.dtype), a)
            delta = (F.linear(h, b) * scale).to(res.dtype)
            res = res + delta
        return res

    if sizes is None:
        raise ValueError(f"sizes is required for num_modality={num_modality} LoRA application")

    res = out.clone()
    out_feat = res.shape[-1]
    x_splits = x.split(list(sizes))
    o_splits = res.split(list(sizes))
    for a, b, scale in adapters:
        for i, (rows, out_rows) in enumerate(zip(x_splits, o_splits)):
            if rows.shape[0] == 0:
                continue
            if a.ndim == 3 and b.ndim == 3:
                ai, bi = a[i], b[i]
            elif a.ndim == 2 and b.ndim == 2:
                # Shared A [r, in] with stacked B [num_modality * out, r]
                ai = a
                bi = b.view(num_modality, out_feat, a.shape[0])[i]
            else:
                raise ValueError(f"Unsupported LoRA shapes {tuple(a.shape)} / {tuple(b.shape)} for num_modality={num_modality}")
            h = F.linear(rows.to(ai.dtype), ai)
            out_rows.add_((F.linear(h, bi) * scale).to(out_rows.dtype))
    return res
