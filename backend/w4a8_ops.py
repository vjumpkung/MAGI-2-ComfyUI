"""ComfyUI W4A8 ConvRot Triton grouped kernels, comfy_kitchen CUDA fallback, SDPA sinks, and pinned-RAM prefetch."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from .pread_safetensors import AlignedPinnedBuffer, PreadSafetensors

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None
    tl = None

_H4 = ((1.0, 1.0, 1.0, -1.0), (1.0, 1.0, -1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0))
_HADAMARD_CACHE: dict[tuple[int, str], Tensor] = {}
_TRITON_FAILED_DEVICES: set[str] = set()


if triton is not None:
    @triton.jit
    def _unpack_w4a8_rotated_kernel(
        Q_ptr, SR_ptr, SC_ptr, CB_ptr, Out_ptr,
        N: tl.constexpr, K_HALF: tl.constexpr, N_GROUPS: tl.constexpr,
        GROUP_HALF: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        """Unpack 4-bit ComfyUI W4A8 packed bytes directly into BF16 in the rotated basis (zero Hadamard on W)."""
        pid_e = tl.program_id(0)
        pid_row = tl.program_id(1)
        pid_blk = tl.program_id(2)

        row_idx = (pid_e.to(tl.int64) * N) + pid_row
        sc = tl.load(SC_ptr + row_idx).to(tl.float32)

        byte_idx = pid_blk * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = byte_idx < K_HALF
        b = tl.load(Q_ptr + row_idx * K_HALF + byte_idx, mask=mask, other=0).to(tl.uint8)
        lo = (b & 15).to(tl.int32)
        hi = (b >> 4).to(tl.int32)

        g_idx = byte_idx // GROUP_HALF
        sr = tl.load(SR_ptr + row_idx * N_GROUPS + g_idx, mask=mask, other=0.0).to(tl.float32)

        lv_lo = tl.load(CB_ptr + lo, mask=mask, other=0.0).to(tl.float32)
        lv_hi = tl.load(CB_ptr + hi, mask=mask, other=0.0).to(tl.float32)

        v_lo = tl.clamp(tl.extra.cuda.libdevice.rint(lv_lo * sr), -127.0, 127.0) * sc
        v_hi = tl.clamp(tl.extra.cuda.libdevice.rint(lv_hi * sr), -127.0, 127.0) * sc

        out_base = Out_ptr + row_idx * (K_HALF * 2)
        tl.store(out_base + byte_idx * 2, v_lo.to(tl.bfloat16), mask=mask)
        tl.store(out_base + byte_idx * 2 + 1, v_hi.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _grouped_gemm_kernel(
        X, W, Y, Tiles,
        N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """Tile-mapped grouped matmul: Y[row] = X[row] @ W[expert].T for rows already sorted by expert."""
        pid = tl.program_id(0)
        n_tiles = N // BN
        tile = pid // n_tiles
        col = (pid % n_tiles) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        w_base = W + expert.to(tl.int64) * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK), mask=row[:, None] < end, other=0.0)
            b = tl.load(w_base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _swiglu7_kernel(Pairs, Out, count, D: tl.constexpr, BLOCK: tl.constexpr):
        """Fused MAGI-2 clamped SwiGLU7 in FP32 returning BF16."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = i + (i // D) * D
        gate = tl.load(Pairs + src, mask=i < count, other=0.0).to(tl.float32)
        up = tl.load(Pairs + src + D, mask=i < count, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out + i, v.to(tl.bfloat16), mask=i < count)


def _unpack_w4a8_rotated_triton(
    q: Tensor, sr: Tensor, sc: Tensor, cb: Tensor, group_size: int = 16, out: Tensor | None = None
) -> Tensor:
    """Unpack ``[B, N, K//2]`` int8 W4A8 tensor into ``[B, N, K]`` bf16 in the rotated basis."""
    b_dim, n_dim, k_half = q.shape
    n_groups = sr.shape[-1]
    k_dim = k_half * 2
    if out is None or out.shape != (b_dim, n_dim, k_dim):
        out = torch.empty(b_dim, n_dim, k_dim, dtype=torch.bfloat16, device=q.device)
    group_half = group_size // 2
    block_b = 128 if k_half >= 128 else 64
    grid = (b_dim, n_dim, triton.cdiv(k_half, block_b))
    _unpack_w4a8_rotated_kernel[grid](
        q.view(torch.uint8).contiguous(), sr.contiguous(), sc.contiguous(), cb.contiguous(), out,
        N=n_dim, K_HALF=k_half, N_GROUPS=n_groups, GROUP_HALF=group_half, BLOCK_B=block_b,
        num_warps=4,
    )
    return out


def _swiglu7_fast(pair: Tensor) -> Tensor:
    if (
        triton is not None
        and pair.is_cuda
        and str(pair.device) not in _TRITON_FAILED_DEVICES
        and pair.dtype == torch.bfloat16
        and pair.is_contiguous()
        and 0 < pair.numel() < (1 << 31)
    ):
        d = pair.shape[-1] // 2
        out = pair.new_empty((*pair.shape[:-1], d))
        count = out.numel()
        _swiglu7_kernel[(triton.cdiv(count, 1024),)](pair, out, count, D=d, BLOCK=1024, num_warps=4)
        return out
    from inference.model.magi2 import swiglu7  # type: ignore

    return swiglu7(pair).to(pair.dtype)


def _grouped_mm_triton(x: Tensor, w: Tensor, tile_table: Tensor, bm: int) -> Tensor:
    """Compute grouped matmul using Triton. ``x`` is ``[rows, K]``, ``w`` is ``[B, N, K]`` bf16."""
    rows, k = x.shape
    _, n, _ = w.shape
    num_tiles = tile_table.shape[0]
    bn = 64 if n >= 64 else 32
    bk = 64 if k >= 64 else 32
    out = torch.empty(rows, n, dtype=torch.bfloat16, device=x.device)
    grid = (num_tiles * (n // bn),)
    _grouped_gemm_kernel[grid](
        x, w, out, tile_table,
        N=n, K=k, BM=bm, BN=bn, BK=bk,
        num_warps=4, num_stages=2,
    )
    return out


def _build_tile_table(counts: list[int], device: torch.device) -> tuple[Tensor, int]:
    total_rows = sum(counts)
    bm = 32 if total_rows <= max(1, len(counts)) * 32 else 64
    tiles: list[tuple[int, int, int]] = []
    offset = 0
    for idx, n in enumerate(counts):
        if n > 0:
            end = offset + n
            for start in range(offset, end, bm):
                tiles.append((start, end, idx))
            offset = end
    tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda")
    return tab.to(device, non_blocking=True), bm


def hadamard(size: int, device: torch.device) -> Tensor:
    key = (size, str(device))
    if key not in _HADAMARD_CACHE:
        base = torch.tensor(_H4, device=device, dtype=torch.float32)
        matrix = base
        while matrix.shape[0] < size:
            matrix = torch.kron(matrix, base)
        if matrix.shape[0] != size:
            raise ValueError(f"ConvRot group size must be a power of 4, got {size}.")
        _HADAMARD_CACHE[key] = (matrix / (size**0.5)).to(torch.bfloat16)
    return _HADAMARD_CACHE[key]


def rotate_groups(x: Tensor, size: int) -> Tensor:
    if not size:
        return x
    grouped = x.reshape(*x.shape[:-1], x.shape[-1] // size, size)
    h = hadamard(size, x.device)
    if h.dtype != x.dtype:
        h = h.to(x.dtype)
    return (grouped @ h).reshape(x.shape)


def _dequant_eager_2d_chunk(
    qdata: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    level_table: Tensor,
    group_size: int,
    convrot_groupsize: int,
    bits: int,
    uniform: bool,
    out_dtype: torch.dtype,
) -> Tensor:
    from comfy_kitchen.backends.eager import w4a8_int8
    from comfy_kitchen.tensor.w4a8_packed import _unpack_codes

    n_rows = qdata.shape[0]
    n_groups = s_rel.shape[1]
    k_cols = n_groups * group_size
    codes = _unpack_codes(qdata, k_cols, bits)
    if uniform:
        codes = codes - 1
    levels = w4a8_int8._grid_levels(level_table, s_rel)
    back_rot = torch.gather(
        levels, -1, codes.reshape(n_rows, n_groups, group_size).long(),
    ).reshape(n_rows, k_cols) * s_channel.float().unsqueeze(-1)
    back = rotate_groups(back_rot, convrot_groupsize) if convrot_groupsize else back_rot
    return back.to(out_dtype)


def dequant_w4a8(
    qdata: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    codebook: Tensor | None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    bits: int = 4,
    out_dtype: torch.dtype = torch.bfloat16,
    row_budget_elems: int = 1 << 24,
) -> Tensor:
    """Dequantize a 2D or 3D ComfyUI grouped W*A8 tensor via ``comfy_kitchen`` (CUDA for 4-bit, eager for 3/5/6-bit)."""
    orig_leading = qdata.shape[:-1]
    n_groups = s_rel.shape[-1]
    k_cols = n_groups * group_size
    q_flat = qdata.reshape(-1, qdata.shape[-1])
    sr_flat = s_rel.reshape(-1, n_groups)
    sc_flat = s_channel.reshape(-1)
    total_rows = q_flat.shape[0]

    if bits == 4 and q_flat.is_cuda:
        import comfy_kitchen as ck

        cb = codebook.to(device=q_flat.device, dtype=torch.float32) if codebook is not None else None
        out = ck.dequantize_w4a8_int8_weight(
            q_flat, sr_flat, sc_flat, codebook=cb,
            group_size=group_size, convrot_groupsize=convrot_groupsize, output_dtype=out_dtype,
        )
        return out.reshape(*orig_leading, k_cols)

    from comfy_kitchen.backends.eager import w4a8_int8

    uniform = bits in w4a8_int8._UNIFORM_LEVELS
    if uniform:
        top = w4a8_int8._UNIFORM_LEVELS[bits]
        level_table = torch.arange(-top, top + 1, device=q_flat.device, dtype=torch.float32)
    else:
        level_table = codebook.to(device=q_flat.device, dtype=torch.float32)

    chunk_rows = max(1, row_budget_elems // max(k_cols, 1))
    if total_rows <= chunk_rows:
        out = _dequant_eager_2d_chunk(
            q_flat, sr_flat, sc_flat, level_table, group_size, convrot_groupsize, bits, uniform, out_dtype
        )
    else:
        out = torch.empty(total_rows, k_cols, dtype=out_dtype, device=q_flat.device)
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            out[start:end] = _dequant_eager_2d_chunk(
                q_flat[start:end], sr_flat[start:end], sc_flat[start:end],
                level_table, group_size, convrot_groupsize, bits, uniform, out_dtype,
            )
    return out.reshape(*orig_leading, k_cols)


def attention_with_sinks_sdpa(
    q: Tensor, k: Tensor, v: Tensor, sinks: Tensor, valid: int, chunk_q: int = 1024
) -> Tensor:
    """Exact grouped-query attention with attention sinks using PyTorch native FlashAttention LSE."""
    S, H, D = q.shape
    G = k.shape[1]
    rep = H // G
    qv = q[:valid]
    kv = k[:valid]
    vv = v[:valid]
    scale = D**-0.5

    if q.is_cuda:
        try:
            qh = qv.permute(1, 0, 2).unsqueeze(0).contiguous()
            kh = kv.repeat_interleave(rep, dim=1).permute(1, 0, 2).unsqueeze(0).contiguous()
            vh = vv.repeat_interleave(rep, dim=1).permute(1, 0, 2).unsqueeze(0).contiguous()
            out_fa, lse_fa, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                qh, kh, vh, 0.0, False, False, scale=scale
            )
            weight = torch.sigmoid(lse_fa[0].float() - sinks.float()[:, None])
            out = (out_fa[0].float() * weight[..., None]).permute(1, 0, 2).to(q.dtype)
            if S == valid:
                return out
            return torch.cat([out, q.new_zeros(S - valid, H, D)], dim=0)
        except Exception:
            pass

    kh = kv.repeat_interleave(rep, dim=1).permute(1, 0, 2).float()
    vh = vv.repeat_interleave(rep, dim=1).permute(1, 0, 2).float()
    qh = qv.permute(1, 0, 2).float()
    kt = kh.transpose(-1, -2)
    sink_col = sinks.float().view(H, 1, 1)
    out = torch.empty(valid, H, D, dtype=q.dtype, device=q.device)
    for start in range(0, valid, chunk_q):
        end = min(start + chunk_q, valid)
        logits = torch.bmm(qh[:, start:end, :], kt) * scale
        max_l = torch.maximum(logits.amax(dim=-1, keepdim=True), sink_col)
        exp_l = torch.exp(logits - max_l)
        denom = exp_l.sum(dim=-1, keepdim=True) + torch.exp(sink_col - max_l)
        probs = exp_l / denom
        ctx = torch.bmm(probs, vh)
        out[start:end] = ctx.permute(1, 0, 2).to(q.dtype)
    if S == valid:
        return out
    return torch.cat([out, q.new_zeros(S - valid, H, D)], dim=0)


def _set_module_param(root: torch.nn.Module, dotted: str, tensor: Tensor) -> None:
    parent_name, _, attr = dotted.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    if attr in parent._buffers:
        parent._buffers[attr] = tensor
    else:
        setattr(parent, attr, torch.nn.Parameter(tensor, requires_grad=False))


def _clear_module_to_meta(module: torch.nn.Module) -> None:
    for name, p in list(module._parameters.items()):
        if p is not None and p.device.type != "meta":
            module._parameters[name] = torch.nn.Parameter(
                torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
            )
    for name, b in list(module._buffers.items()):
        if b is not None and b.device.type != "meta":
            module._buffers[name] = torch.empty(b.shape, dtype=b.dtype, device="meta")
    for child in module.children():
        _clear_module_to_meta(child)


def _tensor_bytes(t: Tensor | None) -> int:
    return 0 if t is None else t.numel() * t.element_size()


def _mem_available_bytes() -> int | None:
    avail: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if avail is None:
        try:
            import psutil  # type: ignore

            avail = int(psutil.virtual_memory().available)
        except Exception:
            if os.name == "nt":
                try:
                    import ctypes

                    class _MEMORYSTATUSEX(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]

                    stat = _MEMORYSTATUSEX()
                    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                        avail = int(stat.ullAvailPhys)
                except Exception:
                    pass
    # Also honour Docker/container cgroup v2 or v1 memory limits (including reclaimable page cache)
    cg = Path("/sys/fs/cgroup")
    if cg.is_dir():
        try:
            if (cg / "memory.max").is_file():
                lim_s = (cg / "memory.max").read_text(encoding="utf-8").strip()
                if lim_s != "max":
                    limit = int(lim_s)
                    used = int((cg / "memory.current").read_text(encoding="utf-8").strip())
                    stats = dict(r.split() for r in (cg / "memory.stat").read_text(encoding="utf-8").splitlines() if len(r.split()) == 2)
                    reclaim = int(stats.get("file", 0)) or (int(stats.get("inactive_file", 0)) + int(stats.get("active_file", 0)))
                    cg_avail = max(0, limit - used + min(used, reclaim))
                    avail = cg_avail if avail is None else min(avail, cg_avail)
            elif (cg / "memory" / "memory.limit_in_bytes").is_file():
                cg1 = cg / "memory"
                limit = int((cg1 / "memory.limit_in_bytes").read_text(encoding="utf-8").strip())
                used = int((cg1 / "memory.usage_in_bytes").read_text(encoding="utf-8").strip())
                if limit < (1 << 60):
                    stats = dict(r.split() for r in (cg1 / "memory.stat").read_text(encoding="utf-8").splitlines() if len(r.split()) == 2)
                    reclaim = int(stats.get("total_cache", stats.get("cache", 0))) or int(stats.get("total_inactive_file", 0))
                    cg_avail = max(0, limit - used + min(used, reclaim))
                    avail = cg_avail if avail is None else min(avail, cg_avail)
        except (OSError, ValueError):
            pass
    return avail


def _can_use_triton(device: torch.device) -> bool:
    if triton is None or device.type != "cuda" or str(device) in _TRITON_FAILED_DEVICES:
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8


CACHE_MODES = [
    "Off (Exact)",
    "Fast (1.5x)",
    "Turbo (1.9x)",
]

_CACHE_PRESETS: dict[str, tuple[int, int, int, float]] = {
    # mode: (warmup_steps, tail_steps, max_consecutive_skips, h2_rel_l1_threshold)
    "Fast (1.5x)": (4, 3, 1, 0.065),
    "Turbo (1.9x)": (3, 2, 2, 0.080),
}


class StreamingMagi2Wrapper:
    """Streams MAGI-2 W4A8 layers using Triton grouped GEMM + activation-side Hadamard (with ck CUDA fallback)."""

    _BITS_BY_FORMAT = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}

    def __init__(
        self,
        model: torch.nn.Module,
        safetensors_path: str | Path,
        device: torch.device,
        ram_cache_gb: float = 0.0,
        vram_cache_gb: float = 0.0,
        top_k_override: int | None = None,
        experts_per_batch: int = 64,
        token_chunk: int = 1024,
        prefetch: bool = True,
        fast_grouped_mm: bool = True,
        interrupt_cb: Callable[[], None] | None = None,
        layer_progress_cb: Callable[[int, int], None] | None = None,
        direct_io: bool = True,
        cache_mode: str = "Off (Exact)",
        total_steps: int = 16,
        cache_alpha: float = 0.0,
        cache_threshold: float | None = None,
    ) -> None:
        self.model = model
        self.direct_io = bool(direct_io)
        self.reader = PreadSafetensors(safetensors_path, direct_io=self.direct_io)
        self.device = device
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.vram_cache_bytes = int(max(0.0, vram_cache_gb) * (1024**3))
        self.top_k_override = top_k_override
        self.experts_per_batch = max(8, min(256, int(experts_per_batch)))
        self.token_chunk = max(256, int(token_chunk))
        self.prefetch = bool(prefetch) and device.type == "cuda"
        self.fast_grouped_mm = bool(fast_grouped_mm)
        self.interrupt_cb = interrupt_cb
        self.layer_progress_cb = layer_progress_cb
        self.cache_mode = cache_mode if cache_mode in _CACHE_PRESETS else "Off (Exact)"
        self.total_steps = max(1, int(total_steps))
        self.cache_alpha = float(cache_alpha)
        self.cache_threshold_override = cache_threshold

        # Auto-cap RAM cache so consumer machines always retain >= 8 GiB free RAM
        if self.ram_cache_bytes > 0:
            avail = _mem_available_bytes()
            if avail is not None:
                reserve = 8 * (1024**3)
                safe_cap = max(0, avail - reserve)
                if self.ram_cache_bytes > safe_cap:
                    print(
                        f"[MAGI2-W4A8] Capping ram_cache_gb from {self.ram_cache_bytes / (1024**3):.1f} GiB "
                        f"to {safe_cap / (1024**3):.1f} GiB (leaving 8 GiB free host RAM).",
                        flush=True,
                    )
                    self.ram_cache_bytes = safe_cap

        self._layer_moe_vram: dict[int, dict[str, Tensor | None]] = {}
        self._layer_moe_vram_bytes = 0
        self._layer_moe_ram: dict[int, dict[str, Tensor | None]] = {}
        self._layer_moe_ram_bytes = 0
        self._layer_non_moe_cache: dict[int, dict[str, Tensor]] = {}
        self._layer_non_moe_cache_bytes = 0
        self._copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._slot_events: list[torch.cuda.Event | None] = (
            [torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()] if device.type == "cuda" else [None, None, None]
        )
        self._slot_pending: list[bool] = [False, False, False]
        self._io_pool = ThreadPoolExecutor(max_workers=1) if self.prefetch else None
        self._non_moe_pool = ThreadPoolExecutor(max_workers=1) if self.prefetch else None
        self._next_non_moe_fut = None
        self._next_non_moe_idx: int | None = None
        self._next_head0_fut = None
        self._next_head0_idx: int | None = None
        self._next_head0_range: tuple[int, int] | None = None
        self._pinned_stage: list[dict[str, Tensor]] = []
        self._direct_stage: list[dict[str, AlignedPinnedBuffer]] = []
        self._layer_keys: dict[int, list[str]] = {}
        self._layer_markers: dict[int, dict[str, dict]] = {}
        self._orig_linear_forwards: dict[tuple[int, str], Callable] = {}
        self._orig_mlp_forwards: dict[int, Callable] = {}
        self._triton_warned = False
        self._first_step_t0: float | None = None
        self._first_step_done = False

        # First-Block Residual Caching state (kept on CPU -> 0.00 GiB extra VRAM!)
        moe_indices = [i for i, lyr in enumerate(self.model.block.layers) if hasattr(lyr.mlp, "moe_mlp")]
        self._moe_first: int | None = moe_indices[0] if moe_indices else None
        self._moe_last: int | None = moe_indices[-1] if moe_indices else None
        self._dense_indices: set[int] = set(range(len(self.model.block.layers))) - set(moe_indices)
        self._step_idx = 0
        self._consec_skips = 0
        self._total_skips = 0
        self._skip_moe_this_step = False
        self._cur_h2_cpu: Tensor | None = None
        self._prev_h2_cpu: Tensor | None = None
        self._prev_r_cpu: Tensor | None = None
        self._prev2_r_cpu: Tensor | None = None

        for key in self.reader.keys():
            if key.startswith("block.layers."):
                li = int(key.split(".")[2])
                self._layer_keys.setdefault(li, []).append(key)
                if key.endswith(".comfy_quant"):
                    prefix = key.removesuffix(".comfy_quant")
                    self._layer_markers.setdefault(li, {})[prefix] = self.reader.read_quant_marker(prefix) or {}

        for key in self.reader.keys():
            if key.startswith(("pre_adapter.", "post_adapter.")):
                _set_module_param(self.model, key, self.reader.read_tensor(key, device))
        self.model.pre_adapter.rope.to_empty(device=device)
        self.model.reset_buffers()

        self._install_layer_wrappers()

    def close(self) -> None:
        if self._next_non_moe_fut is not None:
            try:
                self._next_non_moe_fut.result()
            except Exception:
                pass
            self._next_non_moe_fut = None
            self._next_non_moe_idx = None
        if self._next_head0_fut is not None:
            try:
                self._next_head0_fut.result()
            except Exception:
                pass
            self._next_head0_fut = None
            self._next_head0_idx = None
            self._next_head0_range = None
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        if self._non_moe_pool is not None:
            self._non_moe_pool.shutdown(wait=True)
            self._non_moe_pool = None
        self._slot_pending = [False, False, False]
        self._pinned_stage.clear()
        for slot_map in self._direct_stage:
            for abuf in slot_map.values():
                abuf.release()
        self._direct_stage.clear()
        self._layer_moe_vram.clear()
        self._layer_moe_ram.clear()
        self._layer_non_moe_cache.clear()
        self._layer_moe_vram_bytes = 0
        self._layer_moe_ram_bytes = 0
        self._layer_non_moe_cache_bytes = 0
        self._orig_linear_forwards.clear()
        self._orig_mlp_forwards.clear()
        self._cur_h2_cpu = None
        self._prev_h2_cpu = None
        self._prev_r_cpu = None
        self._prev2_r_cpu = None
        self.reader.close()

    def _read_moe_pack(self, gu_prefix: str, dn_prefix: str) -> dict[str, Tensor | None]:
        read_big = self.reader.read_tensor_direct if self.reader.has_direct_io else (lambda n: self.reader.read_tensor(n, "cpu"))
        return {
            "gu_q": read_big(f"{gu_prefix}.weight"),
            "gu_sr": read_big(f"{gu_prefix}.weight_s_rel"),
            "gu_sc": self.reader.read_tensor(f"{gu_prefix}.weight_s_channel", "cpu"),
            "gu_cb": self.reader.read_tensor(f"{gu_prefix}.weight_codebook", "cpu") if f"{gu_prefix}.weight_codebook" in self.reader else None,
            "dn_q": read_big(f"{dn_prefix}.weight"),
            "dn_sr": read_big(f"{dn_prefix}.weight_s_rel"),
            "dn_sc": self.reader.read_tensor(f"{dn_prefix}.weight_s_channel", "cpu"),
            "dn_cb": self.reader.read_tensor(f"{dn_prefix}.weight_codebook", "cpu") if f"{dn_prefix}.weight_codebook" in self.reader else None,
        }

    def _ensure_pinned_stage(self, slot: int, ref_pack: dict[str, Tensor | None], count: int) -> dict[str, Tensor]:
        while len(self._pinned_stage) <= slot:
            self._pinned_stage.append({})
        buf = self._pinned_stage[slot]
        for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc"):
            src = ref_pack[k]
            assert src is not None
            want_shape = (count, *src.shape[1:])
            cur = buf.get(k)
            if cur is None or cur.shape != want_shape or cur.dtype != src.dtype:
                buf[k] = torch.empty(want_shape, dtype=src.dtype, device="cpu", pin_memory=True)
        return buf

    # inference_mode is thread-local: this runs on both the main and I/O threads, which share the staging buffers.
    @torch.inference_mode()
    def _load_moe_batch_cpu(
        self,
        gu_prefix: str,
        dn_prefix: str,
        pack: dict[str, Tensor | None] | None,
        e0: int,
        e1: int,
        slot: int,
    ) -> dict[str, Tensor]:
        count = e1 - e0
        if pack is not None:
            if self.prefetch:
                stage = self._ensure_pinned_stage(slot, pack, count)
                for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc"):
                    stage[k].copy_(pack[k][e0:e1])
                return stage
            return {k: pack[k][e0:e1] for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc")}

        # Zero-cache streaming directly from disk into reusable pinned buffers (minimal host RAM!)
        keys = {
            "gu_q": f"{gu_prefix}.weight",
            "gu_sr": f"{gu_prefix}.weight_s_rel",
            "gu_sc": f"{gu_prefix}.weight_s_channel",
            "dn_q": f"{dn_prefix}.weight",
            "dn_sr": f"{dn_prefix}.weight_s_rel",
            "dn_sc": f"{dn_prefix}.weight_s_channel",
        }
        if self.reader.has_direct_io:
            while len(self._direct_stage) <= slot:
                self._direct_stage.append({})
            dstage = self._direct_stage[slot]
            pin = self.device.type == "cuda"
            reqs = []
            klist = list(keys.keys())
            for k in klist:
                abuf = dstage.get(k)
                if abuf is None:
                    abuf = AlignedPinnedBuffer(pin_memory=pin)
                    dstage[k] = abuf
                reqs.append((keys[k], e0, e1, abuf))
            tensors = self.reader.read_slice0_batch_direct(reqs)
            return dict(zip(klist, tensors))
        if self.prefetch:
            while len(self._pinned_stage) <= slot:
                self._pinned_stage.append({})
            stage = self._pinned_stage[slot]
            for k, tname in keys.items():
                info = self.reader.tensor_info(tname)
                want_shape = (count, *info["shape"][1:])
                cur = stage.get(k)
                dtype_map = {"I8": torch.int8, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}
                dt = dtype_map[info["dtype"]]
                if cur is None or cur.shape != want_shape or cur.dtype != dt:
                    cur = torch.empty(want_shape, dtype=dt, device="cpu", pin_memory=True)
                    stage[k] = cur
                self.reader.read_slice0_range(tname, e0, e1, device="cpu", out=cur)
            return stage
        return {k: self.reader.read_slice0_range(tname, e0, e1, device="cpu") for k, tname in keys.items()}

    def _get_layer_moe_source(
        self, layer_idx: int, gu_prefix: str, dn_prefix: str
    ) -> tuple[dict[str, Tensor | None] | None, Tensor | None, Tensor | None]:
        """Returns ``(cached_pack_or_None, gu_cb_gpu, dn_cb_gpu)``."""
        if layer_idx in self._layer_moe_vram:
            p = self._layer_moe_vram[layer_idx]
            return p, p["gu_cb"], p["dn_cb"]
        if layer_idx in self._layer_moe_ram:
            p = self._layer_moe_ram[layer_idx]
            gu_cb = p["gu_cb"].to(self.device, dtype=torch.float32) if p["gu_cb"] is not None else None
            dn_cb = p["dn_cb"].to(self.device, dtype=torch.float32) if p["dn_cb"] is not None else None
            return p, gu_cb, dn_cb

        # Check if layer fits in VRAM cache or RAM cache; otherwise stream per-head directly from disk!
        gu_cb_cpu = self.reader.read_tensor(f"{gu_prefix}.weight_codebook", "cpu") if f"{gu_prefix}.weight_codebook" in self.reader else None
        dn_cb_cpu = self.reader.read_tensor(f"{dn_prefix}.weight_codebook", "cpu") if f"{dn_prefix}.weight_codebook" in self.reader else None
        gu_cb = gu_cb_cpu.to(self.device, dtype=torch.float32) if gu_cb_cpu is not None else None
        dn_cb = dn_cb_cpu.to(self.device, dtype=torch.float32) if dn_cb_cpu is not None else None

        want_vram = self.vram_cache_bytes > 0
        want_ram = self.ram_cache_bytes > 0
        if not want_vram and not want_ram:
            return None, gu_cb, dn_cb

        # Estimate packed layer byte size from safetensors header without reading it!
        est_bytes = 0
        for pfx in (gu_prefix, dn_prefix):
            for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook"):
                k = f"{pfx}.{sfx}"
                if k in self.reader:
                    b0, b1 = self.reader.tensor_info(k)["data_offsets"]
                    est_bytes += b1 - b0

        can_vram = want_vram and (self._layer_moe_vram_bytes + est_bytes <= self.vram_cache_bytes)
        can_ram = want_ram and (self._layer_moe_ram_bytes + self._layer_non_moe_cache_bytes + est_bytes <= self.ram_cache_bytes)
        if not can_vram and not can_ram:
            return None, gu_cb, dn_cb

        pack = self._read_moe_pack(gu_prefix, dn_prefix)
        item_bytes = sum(_tensor_bytes(v) for v in pack.values())
        if can_vram and self._layer_moe_vram_bytes + item_bytes <= self.vram_cache_bytes:
            gpu_pack = {
                k: (v.to(self.device, dtype=torch.float32 if k.endswith("_cb") else v.dtype) if v is not None else None)
                for k, v in pack.items()
            }
            self._layer_moe_vram[layer_idx] = gpu_pack
            self._layer_moe_vram_bytes += item_bytes
            return gpu_pack, gpu_pack["gu_cb"], gpu_pack["dn_cb"]

        if can_ram and self._layer_moe_ram_bytes + self._layer_non_moe_cache_bytes + item_bytes <= self.ram_cache_bytes:
            # Double-check free RAM before retaining ~6.6 GiB layer (leave 8 GiB headroom)
            avail = _mem_available_bytes()
            if avail is None or avail - item_bytes >= 8 * (1024**3):
                # When read via O_DIRECT, tensors are already standalone CPU RAM (no duplicate clone needed!)
                ram_pack = pack if self.reader.has_direct_io else {k: (v.clone() if v is not None else None) for k, v in pack.items()}
                self._layer_moe_ram[layer_idx] = ram_pack
                self._layer_moe_ram_bytes += item_bytes
                return ram_pack, gu_cb, dn_cb

        return None, gu_cb, dn_cb

    def _to_gpu_async(self, batch: dict[str, Tensor], slot: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = self.device
        if batch["gu_q"].is_cuda:
            return batch["gu_q"], batch["gu_sr"], batch["gu_sc"], batch["dn_q"], batch["dn_sr"], batch["dn_sc"]
        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(dev)
            with torch.cuda.stream(self._copy_stream):
                out = (
                    batch["gu_q"].to(dev, non_blocking=True),
                    batch["gu_sr"].to(dev, non_blocking=True),
                    batch["gu_sc"].to(dev, non_blocking=True),
                    batch["dn_q"].to(dev, non_blocking=True),
                    batch["dn_sr"].to(dev, non_blocking=True),
                    batch["dn_sc"].to(dev, non_blocking=True),
                )
            # Allocated on the copy stream but read by compute kernels: without this, dropping the
            # tensors lets the allocator reuse/unmap their memory while those kernels are still queued.
            for t in out:
                t.record_stream(compute_stream)
            ev = self._slot_events[slot]
            if ev is not None:
                ev.record(self._copy_stream)
                self._slot_pending[slot] = True
            return out
        return (
            batch["gu_q"].to(dev),
            batch["gu_sr"].to(dev),
            batch["gu_sc"].to(dev),
            batch["dn_q"].to(dev),
            batch["dn_sr"].to(dev),
            batch["dn_sc"].to(dev),
        )

    def _wait_slot(self, slot: int) -> None:
        if slot < len(self._slot_pending) and self._slot_pending[slot]:
            ev = self._slot_events[slot]
            if ev is not None:
                ev.synchronize()
            self._slot_pending[slot] = False

    def _read_non_moe_dict(self, layer_idx: int) -> dict[str, Tensor]:
        markers = self._layer_markers.get(layer_idx, {})
        skip: set[str] = set()
        for prefix in markers:
            local_prefix = prefix.split(f"block.layers.{layer_idx}.", 1)[1]
            if local_prefix.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant"):
                    skip.add(f"{prefix}.{sfx}")
            else:
                skip.add(f"{prefix}.comfy_quant")
        use_direct = self.reader.has_direct_io
        out: dict[str, Tensor] = {}
        for key in self._layer_keys.get(layer_idx, ()):
            if key in skip:
                continue
            out[key] = self.reader.read_tensor_direct(key) if use_direct else self.reader.read_tensor(key, "cpu")
        return out

    def _get_non_moe_dict(self, layer_idx: int) -> dict[str, Tensor]:
        cached = self._layer_non_moe_cache.get(layer_idx)
        if cached is not None:
            return cached

        if self._next_non_moe_fut is not None and self._next_non_moe_idx == layer_idx:
            data = self._next_non_moe_fut.result()
            self._next_non_moe_fut = None
            self._next_non_moe_idx = None
        else:
            if self._next_non_moe_fut is not None:
                try:
                    self._next_non_moe_fut.result()
                except Exception:
                    pass
                self._next_non_moe_fut = None
                self._next_non_moe_idx = None
            data = self._read_non_moe_dict(layer_idx)

        # Prioritize MoE layers (6.82 GiB each, saves ~2.3s/step) over MoE non-MoE weights (OS page cache handles those).
        # Always cache the 4 tiny dense layers (1.75 GiB total) + cache MoE non-MoE only when RAM budget >= 160 GiB.
        should_cache_non_moe = (
            self.ram_cache_bytes > 0
            and (layer_idx in self._dense_indices or self.ram_cache_bytes >= 160 * (1024**3))
        )
        if should_cache_non_moe:
            item_bytes = sum(_tensor_bytes(v) for v in data.values())
            if self._layer_moe_ram_bytes + self._layer_non_moe_cache_bytes + item_bytes <= self.ram_cache_bytes:
                avail = _mem_available_bytes()
                if avail is None or avail - item_bytes >= 8 * (1024**3):
                    self._layer_non_moe_cache[layer_idx] = (
                        data if self.reader.has_direct_io else {k: v.clone() for k, v in data.items()}
                    )
                    self._layer_non_moe_cache_bytes += item_bytes
                    return self._layer_non_moe_cache[layer_idx]
        return data

    def _prefetch_next_non_moe(self, next_idx: int) -> None:
        if (
            self._non_moe_pool is None
            or next_idx >= len(self.model.block.layers)
            or next_idx in self._layer_non_moe_cache
            or self._next_non_moe_idx == next_idx
        ):
            return
        self._next_non_moe_idx = next_idx
        self._next_non_moe_fut = self._non_moe_pool.submit(self._read_non_moe_dict, next_idx)

    def _prefetch_next_head0(self, next_idx: int, num_experts: int) -> None:
        if (
            self._io_pool is None
            or not self.reader.has_direct_io
            or next_idx >= len(self.model.block.layers)
            or next_idx in self._layer_moe_vram
            or next_idx in self._layer_moe_ram
            or self._next_head0_idx == next_idx
        ):
            return
        # On Step 1 while VRAM/RAM caches are still filling, skip head-0 prefetch for layers that will be fully read into cache
        gu_prefix = f"block.layers.{next_idx}.mlp.moe_mlp.W_gate_up"
        dn_prefix = f"block.layers.{next_idx}.mlp.moe_mlp.W_down"
        if f"{gu_prefix}.weight" not in self.reader or f"{dn_prefix}.weight" not in self.reader:
            return
        est_bytes = 0
        for pfx in (gu_prefix, dn_prefix):
            for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook"):
                k = f"{pfx}.{sfx}"
                if k in self.reader:
                    b0, b1 = self.reader.tensor_info(k)["data_offsets"]
                    est_bytes += b1 - b0
        if (self.vram_cache_bytes > 0 and self._layer_moe_vram_bytes + est_bytes <= self.vram_cache_bytes) or (
            self.ram_cache_bytes > 0 and self._layer_moe_ram_bytes + self._layer_non_moe_cache_bytes + est_bytes <= self.ram_cache_bytes
        ):
            return

        self._next_head0_idx = next_idx
        self._next_head0_range = (0, num_experts)

        def _job() -> dict[str, Tensor]:
            self._wait_slot(2)
            return self._load_moe_batch_cpu(gu_prefix, dn_prefix, None, 0, num_experts, slot=2)

        self._next_head0_fut = self._io_pool.submit(_job)

    def _load_layer(self, layer_idx: int) -> None:
        import comfy_kitchen as ck

        layer = self.model.block.layers[layer_idx]
        markers = self._layer_markers.get(layer_idx, {})
        consumed: set[str] = set()
        use_cuda_w4a8 = self.device.type == "cuda"
        non_moe = self._get_non_moe_dict(layer_idx)
        dev = self.device

        for prefix, marker in markers.items():
            for suffix in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant"):
                consumed.add(f"{prefix}.{suffix}")
            local_prefix = prefix.split(f"block.layers.{layer_idx}.", 1)[1]
            if local_prefix.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                continue
            fmt = marker.get("format", "")
            bits = self._BITS_BY_FORMAT.get(fmt)
            if bits is None:
                raise RuntimeError(f"Unsupported quantization format '{fmt}' at {prefix}")
            gs = int(marker.get("group_size", 16))
            rot = int(marker.get("convrot_groupsize", 256))
            q = non_moe[f"{prefix}.weight"].to(dev, non_blocking=False)
            sr = non_moe[f"{prefix}.weight_s_rel"].to(dev, non_blocking=False)
            sc = non_moe[f"{prefix}.weight_s_channel"].to(dev, non_blocking=False)
            cb_t = non_moe.get(f"{prefix}.weight_codebook")
            cb = cb_t.to(dev, non_blocking=False) if cb_t is not None else None

            if use_cuda_w4a8 and bits == 4:
                mod = layer.get_submodule(local_prefix)
                cb_f = cb.float() if cb is not None else None
                key_fwd = (layer_idx, local_prefix)
                if key_fwd not in self._orig_linear_forwards:
                    self._orig_linear_forwards[key_fwd] = mod.forward

                def _make_w4a8_linear(m, q_, sr_, sc_, cb_, gs_, rot_):
                    def _fwd(x: Tensor, sizes: list[int] | None = None) -> Tensor:
                        if m.num_modality == 1:
                            return ck.w4a8_int8_linear(
                                x, q_, sr_, sc_, codebook=cb_,
                                group_size=gs_, convrot_groupsize=rot_, out_dtype=x.dtype,
                            )
                        out = x.new_empty(x.shape[0], m.out_features)
                        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                            if rows.shape[0]:
                                r0, r1 = i * m.out_features, (i + 1) * m.out_features
                                out_rows.copy_(ck.w4a8_int8_linear(
                                    rows, q_[r0:r1], sr_[r0:r1], sc_[r0:r1], codebook=cb_,
                                    group_size=gs_, convrot_groupsize=rot_, out_dtype=x.dtype,
                                ))
                        return out
                    return _fwd

                mod.forward = _make_w4a8_linear(mod, q, sr, sc, cb_f, gs, rot)
            else:
                w = dequant_w4a8(q, sr, sc, cb, group_size=gs, convrot_groupsize=rot, bits=bits, out_dtype=torch.bfloat16)
                _set_module_param(layer, f"{local_prefix}.weight", w)
                del q, sr, sc, cb

        for key in self._layer_keys.get(layer_idx, ()):
            if key in consumed:
                continue
            local_key = key.split(f"block.layers.{layer_idx}.", 1)[1]
            _set_module_param(layer, local_key, non_moe[key].to(dev, non_blocking=False))

        if hasattr(layer.mlp, "moe_mlp"):
            from inference.model.magi2 import swiglu7, swiglu7_pair  # type: ignore

            moe = layer.mlp.moe_mlp
            if self.top_k_override is not None:
                moe.top_k = max(1, min(int(self.top_k_override), moe.num_experts))
            gu_prefix = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up"
            dn_prefix = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down"
            gu_marker = markers[gu_prefix]
            dn_marker = markers[dn_prefix]
            gu_bits = self._BITS_BY_FORMAT[gu_marker["format"]]
            dn_bits = self._BITS_BY_FORMAT[dn_marker["format"]]
            gu_gs = int(gu_marker.get("group_size", 16))
            dn_gs = int(dn_marker.get("group_size", 16))
            gu_rot = int(gu_marker.get("convrot_groupsize", 256))
            dn_rot = int(dn_marker.get("convrot_groupsize", 256))
            pack, gu_cb, dn_cb = self._get_layer_moe_source(layer_idx, gu_prefix, dn_prefix)
            f_dim = moe.d_expert
            dev = self.device
            copy_stream = self._copy_stream
            io_pool = self._io_pool
            epb = self.experts_per_batch
            use_4bit_cuda = use_cuda_w4a8 and gu_bits == 4 and dn_bits == 4
            want_triton = self.fast_grouped_mm and use_4bit_cuda and gu_cb is not None and dn_cb is not None and _can_use_triton(dev)

            def _batched_experts(x: Tensor, probs: Tensor, ids: Tensor) -> Tensor:
                S, lH, d = x.shape
                E = moe.num_experts
                out = torch.zeros(S, lH, d, dtype=torch.float32, device=x.device)
                active_heads = [h for h in range(lH) if moe.head_start + h < moe.num_heads]
                if not active_heads:
                    return out.to(x.dtype)

                is_vram_pack = pack is not None and pack["gu_q"].is_cuda
                use_triton_now = want_triton and _can_use_triton(dev) and x.dtype == torch.bfloat16

                # Build list of (head_idx, e_start, e_end) batches
                # Note: for VRAM-cached layers, slice directly on GPU without any staging/copy!
                # For CPU/NVMe layers, pipeline I/O (slot ping-pong) + H2D copy stream!
                tasks: list[tuple[int, int, int]] = []
                for h in active_heads:
                    base = h * E
                    if is_vram_pack:
                        for lo in range(0, E, epb):
                            tasks.append((h, base + lo, base + min(lo + epb, E)))
                    else:
                        # Read 1 full head per I/O op (contiguous ~183 MB sequential read on NVMe!)
                        tasks.append((h, base, base + E))

                def _fetch_task_cpu(t_idx: int, slot: int) -> dict[str, Tensor]:
                    # Wait until any prior CUDA DMA reading this slot's pinned buffer has finished!
                    self._wait_slot(slot)
                    _, e0, e1 = tasks[t_idx]
                    return self._load_moe_batch_cpu(gu_prefix, dn_prefix, pack, e0, e1, slot)

                # Prime pipeline (reuse cross-layer head-0 prefetch when available!)
                pending_fut = None
                cur_gpu = None
                if is_vram_pack:
                    self._prefetch_next_non_moe(layer_idx + 1)
                elif io_pool is not None:
                    if (
                        self._next_head0_fut is not None
                        and self._next_head0_idx == layer_idx
                        and self._next_head0_range == (tasks[0][1], tasks[0][2])
                        and pack is None
                    ):
                        b0 = self._next_head0_fut.result()
                        self._next_head0_fut = None
                        self._next_head0_idx = None
                        self._next_head0_range = None
                        cur_gpu = self._to_gpu_async(b0, slot=2)
                    else:
                        if self._next_head0_fut is not None:
                            try:
                                self._next_head0_fut.result()
                            except Exception:
                                pass
                            self._next_head0_fut = None
                            self._next_head0_idx = None
                            self._next_head0_range = None
                        b0 = _fetch_task_cpu(0, 0)
                        cur_gpu = self._to_gpu_async(b0, slot=0)
                    if len(tasks) > 1:
                        pending_fut = io_pool.submit(_fetch_task_cpu, 1, 1)
                    else:
                        self._prefetch_next_non_moe(layer_idx + 1)
                        self._prefetch_next_head0(layer_idx + 1, E)
                else:
                    cur_gpu = self._to_gpu_async(_fetch_task_cpu(0, 0), slot=0)

                # Precompute routed token lists per active head
                # When Triton grouped MoE is active, rotate x[:, h] ONCE per head BEFORE index_select
                # (top_k=8x less Hadamard work than rotating routed rows!)
                head_routing: dict[int, tuple[Tensor, Tensor, Tensor, Tensor | None, list[int]]] = {}
                for h in active_heads:
                    flat = ids[h].flatten()
                    order = torch.argsort(flat, stable=True)
                    tokens = order // moe.top_k
                    weights = probs[h].flatten()[order]
                    counts = torch.bincount(flat, minlength=E).tolist()
                    head_x = x[:, h]
                    head_x_rot = rotate_groups(head_x, gu_rot).contiguous() if use_triton_now else None
                    head_routing[h] = (tokens, weights, head_x, head_x_rot, counts)

                hot_limit = max(2048, self.token_chunk * 8)

                for t_idx, (h, e0, e1) in enumerate(tasks):
                    if self.interrupt_cb is not None:
                        self.interrupt_cb()
                    local_e0 = e0 - h * E
                    local_e1 = e1 - h * E
                    tokens, weights, head_x, head_x_rot, all_counts = head_routing[h]
                    tok_offset = sum(all_counts[:local_e0])
                    sub_counts = all_counts[local_e0:local_e1]
                    sub_tokens_n = sum(sub_counts)

                    if is_vram_pack:
                        gu_q = pack["gu_q"][e0:e1]
                        gu_sr = pack["gu_sr"][e0:e1]
                        gu_sc = pack["gu_sc"][e0:e1]
                        dn_q = pack["dn_q"][e0:e1]
                        dn_sr = pack["dn_sr"][e0:e1]
                        dn_sc = pack["dn_sc"][e0:e1]
                    else:
                        if copy_stream is not None:
                            torch.cuda.current_stream(dev).wait_stream(copy_stream)
                        gu_q, gu_sr, gu_sc, dn_q, dn_sr, dn_sc = cur_gpu
                        if t_idx + 1 < len(tasks):
                            next_slot = (t_idx + 1) % 2
                            if pending_fut is not None:
                                next_cpu = pending_fut.result()
                                cur_gpu = self._to_gpu_async(next_cpu, slot=next_slot)
                                if t_idx + 2 < len(tasks):
                                    pending_fut = io_pool.submit(_fetch_task_cpu, t_idx + 2, t_idx % 2)
                                else:
                                    pending_fut = None
                                    self._prefetch_next_non_moe(layer_idx + 1)
                            else:
                                cur_gpu = self._to_gpu_async(_fetch_task_cpu(t_idx + 1, 0), slot=0)
                        else:
                            cur_gpu = None
                            self._prefetch_next_non_moe(layer_idx + 1)
                            if pack is None:
                                self._prefetch_next_head0(layer_idx + 1, E)

                    if sub_tokens_n == 0:
                        continue

                    sub_toks = tokens[tok_offset : tok_offset + sub_tokens_n]
                    sub_wts = weights[tok_offset : tok_offset + sub_tokens_n]
                    sub_outputs: Tensor | None = None

                    if use_triton_now and head_x_rot is not None:
                        try:
                            # Process at most `epb` experts at a time so unpacked BF16 stays bounded (~180 MB @ 64, ~360 MB @ 128)
                            sub_outputs = torch.empty(sub_tokens_n, d, dtype=x.dtype, device=dev)
                            rel_tok = 0
                            for lo in range(0, local_e1 - local_e0, epb):
                                hi = min(lo + epb, local_e1 - local_e0)
                                c_slice = sub_counts[lo:hi]
                                n_tok = sum(c_slice)
                                if n_tok == 0:
                                    continue
                                active_local = [idx for idx, cnt in enumerate(c_slice) if cnt > 0]
                                active_counts = [c_slice[idx] for idx in active_local]
                                if len(active_local) == len(c_slice):
                                    gq, gsr, gsc = gu_q[lo:hi], gu_sr[lo:hi], gu_sc[lo:hi]
                                    dq, dsr, dsc = dn_q[lo:hi], dn_sr[lo:hi], dn_sc[lo:hi]
                                else:
                                    idx_t = torch.tensor([lo + a for a in active_local], dtype=torch.long, device=dev)
                                    gq, gsr, gsc = gu_q.index_select(0, idx_t), gu_sr.index_select(0, idx_t), gu_sc.index_select(0, idx_t)
                                    dq, dsr, dsc = dn_q.index_select(0, idx_t), dn_sr.index_select(0, idx_t), dn_sc.index_select(0, idx_t)

                                w_gu_rot = _unpack_w4a8_rotated_triton(gq, gsr, gsc, gu_cb, group_size=gu_gs)
                                w_dn_rot = _unpack_w4a8_rotated_triton(dq, dsr, dsc, dn_cb, group_size=dn_gs)

                                # Bound FP32/BF16 SwiGLU intermediates when a hot expert attracts many tokens
                                for s_off in range(0, n_tok, hot_limit):
                                    s_end = min(s_off + hot_limit, n_tok)
                                    if n_tok > hot_limit:
                                        s_counts: list[int] = []
                                        cursor = 0
                                        for n in active_counts:
                                            s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                            cursor += n
                                    else:
                                        s_counts = active_counts
                                    tile_table, bm = _build_tile_table(s_counts, dev)
                                    rows_rot = head_x_rot.index_select(0, sub_toks[rel_tok + s_off : rel_tok + s_end]).contiguous()
                                    gu_out = _grouped_mm_triton(rows_rot, w_gu_rot, tile_table, bm)
                                    del rows_rot
                                    hidden = _swiglu7_fast(gu_out)
                                    del gu_out
                                    hidden_rot = rotate_groups(hidden, dn_rot).contiguous()
                                    del hidden
                                    sub_outputs[rel_tok + s_off : rel_tok + s_end] = _grouped_mm_triton(hidden_rot, w_dn_rot, tile_table, bm)
                                    del hidden_rot, tile_table
                                del w_gu_rot, w_dn_rot
                                rel_tok += n_tok
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except Exception as exc:
                            _TRITON_FAILED_DEVICES.add(str(dev))
                            use_triton_now = False
                            sub_outputs = None
                            if not self._triton_warned:
                                self._triton_warned = True
                                print(f"[MAGI2-W4A8] Triton grouped MoE failed ({exc}); falling back to ck.w4a8_int8_linear.", flush=True)

                    if sub_outputs is None:
                        sub_inputs = head_x.index_select(0, sub_toks)
                        sub_outputs = torch.empty_like(sub_inputs)
                        start = 0
                        if use_4bit_cuda:
                            for e, n in enumerate(sub_counts):
                                if n:
                                    rows = sub_inputs[start : start + n]
                                    gu_out = ck.w4a8_int8_linear(
                                        rows, gu_q[e], gu_sr[e], gu_sc[e], codebook=gu_cb,
                                        group_size=gu_gs, convrot_groupsize=gu_rot, out_dtype=x.dtype,
                                    )
                                    hidden = swiglu7(gu_out).to(x.dtype)
                                    sub_outputs[start : start + n] = ck.w4a8_int8_linear(
                                        hidden, dn_q[e], dn_sr[e], dn_sc[e], codebook=dn_cb,
                                        group_size=dn_gs, convrot_groupsize=dn_rot, out_dtype=x.dtype,
                                    )
                                    start += n
                        else:
                            w_gu = dequant_w4a8(
                                gu_q, gu_sr, gu_sc, gu_cb,
                                group_size=gu_gs, convrot_groupsize=gu_rot, bits=gu_bits, out_dtype=x.dtype,
                            )
                            w_dn = dequant_w4a8(
                                dn_q, dn_sr, dn_sc, dn_cb,
                                group_size=dn_gs, convrot_groupsize=dn_rot, bits=dn_bits, out_dtype=x.dtype,
                            )
                            for e, n in enumerate(sub_counts):
                                if n:
                                    rows = sub_inputs[start : start + n]
                                    hidden = swiglu7_pair(rows @ w_gu[e, :f_dim].t(), rows @ w_gu[e, f_dim:].t()).to(x.dtype)
                                    sub_outputs[start : start + n] = hidden @ w_dn[e].t()
                                    start += n
                            del w_gu, w_dn

                    out[:, h].index_add_(0, sub_toks, sub_outputs.float() * sub_wts[:, None])
                    del sub_outputs

                return out.to(x.dtype)

            moe._experts = _batched_experts

            # Also chunk MoE shared & modality-specific FFNs to cap peak VRAM on 16-32 GB GPUs
            mlp_mod = layer.mlp
            if hasattr(mlp_mod, "shared_gate_up_proj") and hasattr(mlp_mod, "modality_gate_up_proj"):
                self._orig_mlp_forwards[layer_idx] = mlp_mod.forward
                tchunk = self.token_chunk

                def _make_chunked_moe_mlp(m):
                    def _chunked_moe_mlp(x: Tensor, ctx) -> Tensor:
                        sizes = list(ctx.sizes)
                        num_mod = len(sizes)
                        x_norm = m.pre_norm(x, sizes)
                        routed = m.merge_linear(m.moe_mlp(m.split_linear(x_norm)))
                        # Chunk shared expert FFN across all rows
                        n_all = x_norm.shape[0]
                        for c0 in range(0, n_all, tchunk):
                            c1 = min(c0 + tchunk, n_all)
                            gu = m.shared_gate_up_proj(x_norm[c0:c1])
                            h = _swiglu7_fast(gu).to(x_norm.dtype)
                            del gu
                            routed[c0:c1].add_(m.shared_down_proj(h))
                            del h
                        # Chunk modality-specific expert FFN per modality slice
                        offset = 0
                        for j, sz in enumerate(sizes):
                            if sz <= 0:
                                continue
                            for c0 in range(0, sz, tchunk):
                                c1 = min(c0 + tchunk, sz)
                                n = c1 - c0
                                sub_sizes = [n if k == j else 0 for k in range(num_mod)]
                                gu = m.modality_gate_up_proj(x_norm[offset + c0 : offset + c1], sub_sizes)
                                h = _swiglu7_fast(gu).to(x_norm.dtype)
                                del gu
                                routed[offset + c0 : offset + c1].add_(m.modality_down_proj(h, sub_sizes))
                                del h
                            offset += sz
                        return routed

                    return _chunked_moe_mlp

                mlp_mod.forward = _make_chunked_moe_mlp(mlp_mod)
        elif hasattr(layer.mlp, "gate_up_proj") and hasattr(layer.mlp, "down_proj"):
            from inference.model.magi2 import swiglu7  # type: ignore

            mlp_mod = layer.mlp
            self._orig_mlp_forwards[layer_idx] = mlp_mod.forward
            tchunk = self.token_chunk

            def _make_chunked_mlp(m):
                def _chunked_mlp(x: Tensor, ctx) -> Tensor:
                    sizes = list(ctx.sizes)
                    num_mod = len(sizes)
                    x_norm = m.pre_norm(x, sizes)
                    out = torch.empty_like(x_norm)
                    offset = 0
                    for j, sz in enumerate(sizes):
                        if sz <= 0:
                            continue
                        for c0 in range(0, sz, tchunk):
                            c1 = min(c0 + tchunk, sz)
                            n = c1 - c0
                            sub_sizes = [n if k == j else 0 for k in range(num_mod)]
                            gu = m.gate_up_proj(x_norm[offset + c0 : offset + c1], sub_sizes)
                            h = swiglu7(gu).to(x_norm.dtype)
                            del gu
                            out[offset + c0 : offset + c1] = m.down_proj(h, sub_sizes)
                            del h
                        offset += sz
                    return out

                return _chunked_mlp

            mlp_mod.forward = _make_chunked_mlp(mlp_mod)
            self._prefetch_next_non_moe(layer_idx + 1)

    def _unload_layer(self, layer_idx: int) -> None:
        layer = self.model.block.layers[layer_idx]
        if hasattr(layer.mlp, "moe_mlp"):
            layer.mlp.moe_mlp._experts = None
        if layer_idx in self._orig_mlp_forwards:
            layer.mlp.forward = self._orig_mlp_forwards.pop(layer_idx)
        for (li, local_prefix), orig_fwd in list(self._orig_linear_forwards.items()):
            if li == layer_idx:
                layer.get_submodule(local_prefix).forward = orig_fwd
                del self._orig_linear_forwards[(li, local_prefix)]
        _clear_module_to_meta(layer)

    def _drain_prefetches(self) -> None:
        if self._next_non_moe_fut is not None:
            try:
                self._next_non_moe_fut.result()
            except Exception:
                pass
            self._next_non_moe_fut = None
            self._next_non_moe_idx = None
        if self._next_head0_fut is not None:
            try:
                self._next_head0_fut.result()
            except Exception:
                pass
            self._next_head0_fut = None
            self._next_head0_idx = None
            self._next_head0_range = None

    def _maybe_skip_moe(self, x_in: Tensor) -> Tensor | None:
        """First-Block Residual Cache: after leading dense layers, reuse MoE residual R = h_last - h_first if drift is small."""
        if self.cache_mode not in _CACHE_PRESETS or self._moe_first is None or self._moe_last is None:
            return None
        warmup, tail, max_consec, thr_default = _CACHE_PRESETS[self.cache_mode]
        thr = thr_default if self.cache_threshold_override is None else float(self.cache_threshold_override)
        step = self._step_idx
        can_check = (
            step >= warmup
            and step < (self.total_steps - tail)
            and self._consec_skips < max_consec
            and self._prev_h2_cpu is not None
            and self._prev_r_cpu is not None
        )
        if not can_check:
            return None
        cur_h2 = x_in.detach().to(device="cpu", dtype=torch.bfloat16)
        prev_h2 = self._prev_h2_cpu
        rel_l1 = float((cur_h2.float() - prev_h2.float()).abs().mean() / prev_h2.float().abs().mean().clamp(min=1e-6))
        if rel_l1 > thr:
            return None
        self._drain_prefetches()
        self._skip_moe_this_step = True
        self._consec_skips += 1
        self._total_skips += 1
        r_pred = self._prev_r_cpu.float()
        if self.cache_alpha != 0.0 and self._prev2_r_cpu is not None:
            r_pred = r_pred + self.cache_alpha * (r_pred - self._prev2_r_cpu.float())
        print(
            f"[MAGI2-W4A8]   Step {step + 1:02d}/{self.total_steps:02d}: First-Block Cache HIT "
            f"(h2_delta={rel_l1:.4f} <= {thr:.3f}, skip {self._moe_first}..{self._moe_last}, skips={self._total_skips})",
            flush=True,
        )
        return (x_in.float() + r_pred.to(device=x_in.device, dtype=torch.float32)).to(x_in.dtype)

    def _install_layer_wrappers(self) -> None:
        total_layers = len(self.model.block.layers)
        cache_on = self.cache_mode in _CACHE_PRESETS and self._moe_first is not None and self._moe_last is not None

        for i, layer in enumerate(self.model.block.layers):
            orig_forward = layer.forward

            def _make_wrapped(idx: int, fn: Callable):
                def _wrapped(*args, **kwargs):
                    if self.interrupt_cb is not None:
                        self.interrupt_cb()
                    if not self._first_step_done and idx == 0:
                        self._first_step_t0 = time.time()

                    # First-Block Residual Cache: decide at first MoE layer whether to skip the MoE stack
                    if cache_on and idx == self._moe_first:
                        self._skip_moe_this_step = False
                        skipped_out = self._maybe_skip_moe(args[0])
                        if skipped_out is not None:
                            if self.layer_progress_cb is not None:
                                self.layer_progress_cb(idx + 1, total_layers)
                            return skipped_out
                        self._cur_h2_cpu = args[0].detach().to(device="cpu", dtype=torch.bfloat16)
                        self._consec_skips = 0
                    elif cache_on and self._skip_moe_this_step and self._moe_first < idx <= self._moe_last:
                        if self.layer_progress_cb is not None:
                            self.layer_progress_cb(idx + 1, total_layers)
                        return args[0]

                    self._load_layer(idx)
                    try:
                        res = fn(*args, **kwargs)
                    finally:
                        self._unload_layer(idx)

                    if cache_on and idx == self._moe_last and not self._skip_moe_this_step and self._cur_h2_cpu is not None:
                        r_new = (res.detach().to(device="cpu", dtype=torch.bfloat16).float() - self._cur_h2_cpu.float()).to(torch.bfloat16)
                        self._prev_h2_cpu = self._cur_h2_cpu
                        self._cur_h2_cpu = None
                        self._prev2_r_cpu = self._prev_r_cpu
                        self._prev_r_cpu = r_new

                    if idx == total_layers - 1:
                        self._skip_moe_this_step = False
                        self._step_idx += 1

                    if self.layer_progress_cb is not None:
                        self.layer_progress_cb(idx + 1, total_layers)
                    if not self._first_step_done and ((idx + 1) % 10 == 0 or idx + 1 == total_layers):
                        elapsed = time.time() - (self._first_step_t0 or time.time())
                        vram_cur = torch.cuda.memory_allocated(self.device) / (1024**3) if self.device.type == "cuda" else 0.0
                        vram_pk = torch.cuda.max_memory_allocated(self.device) / (1024**3) if self.device.type == "cuda" else 0.0
                        print(
                            f"[MAGI2-W4A8]   Step 1 layer {idx + 1:02d}/{total_layers:02d} ({elapsed:.1f}s elapsed) | "
                            f"VRAM={vram_cur:.2f}/{vram_pk:.2f} GiB | cached={len(self._layer_moe_vram)} VRAM / {len(self._layer_moe_ram)} RAM",
                            flush=True,
                        )
                        if idx + 1 == total_layers:
                            self._first_step_done = True
                    return res
                return _wrapped

            layer.forward = _make_wrapped(i, orig_forward)
