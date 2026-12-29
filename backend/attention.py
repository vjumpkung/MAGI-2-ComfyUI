"""Optional MAGI-2 attention kernels with per-head softmax sinks."""
from contextvars import ContextVar
from functools import wraps

import torch

backend = ContextVar("magi2_attention", default="Default")


def dispatch(original):
    @wraps(original)
    def attention(q, k, v, sinks, valid, *args, **kwargs):
        mode = backend.get()
        if mode == "Default" or not valid:
            return original(q, k, v, sinks, valid, *args, **kwargs)
        return grouped(q, k, v, sinks, valid, mode)
    return attention


def _sol_attn_available(ck, device: torch.device, dim: int) -> bool:
    avail_fn = getattr(ck, "sol_attn_is_available", None)
    if avail_fn is None:
        return False
    try:
        return bool(avail_fn(device, dim))
    except TypeError:
        return bool(avail_fn(device))


def grouped(q, k, v, sinks, valid, mode, tau=-4.0):
    """Expand only a small group of KV heads at once. Padding never enters attention."""
    _, heads, dim = q.shape
    repeat = heads // k.shape[1]
    if heads % k.shape[1] or not 0 < valid <= len(q):
        raise ValueError("Invalid MAGI-2 GQA dimensions or valid length")
    if not q.is_cuda:
        raise RuntimeError(f"attention_backend='{mode}' requires CUDA; switch back to Default on CPU.")
    if mode == "Sol Sparse":
        import comfy_kitchen as ck
        if not _sol_attn_available(ck, q.device, dim):
            raise RuntimeError("Sol Sparse requires a compatible Comfy Kitchen GPU kernel; switch back to Default or Flash H8.")
    elif mode == "SageAttention":
        try:
            from sageattention import sageattn
        except ImportError as exc:
            raise RuntimeError(
                "SageAttention requires the 'sageattention' package; switch attention_backend back to Default or Flash H8."
            ) from exc

    out = torch.empty_like(q)
    out[valid:].zero_()
    for lo in range(0, heads, 8):
        hi = min(lo + 8, heads)
        x = q[:valid, lo:hi].transpose(0, 1).contiguous()
        def expand(t):
            if repeat == 8:
                head = t[:valid, lo // 8].unsqueeze(0)
                return head if mode == "SageAttention" else head.expand(hi - lo, -1, -1)
            start, stop = lo // repeat, (hi + repeat - 1) // repeat
            block = t[:valid, start:stop].transpose(0, 1).repeat_interleave(repeat, 0)
            offset = lo - start * repeat
            return block[offset:offset + hi - lo]
        keys, values = expand(k), expand(v)
        bias = sinks[lo:hi].float()
        if mode == "Sol Sparse":
            # Each head is a batch item, with one extra zero key/value. Its
            # logit is the learned sink. Always route its entire block exactly.
            logits = x.new_zeros((hi - lo, valid + 1), dtype=torch.float32)
            logits[:, -1] = bias
            def append_sink(t):
                return torch.nn.functional.pad(t, (0, 0, 0, 1)).unsqueeze(2)
            y = ck.sol_attn(x.unsqueeze(2), append_sink(keys), append_sink(values),
                            tau=tau, key_bias=logits, sink_blocks=[valid // 64, valid // 64 + 1])
            y = y.squeeze(2)
        else:
            args = (x[None], keys[None], values[None])
            if mode == "SageAttention":
                y, lse = sageattn(*(t.contiguous() for t in args), tensor_layout="HND", return_lse=True)
            elif mode == "Flash H8":
                y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(*args, 0., False, False)
            else:
                raise ValueError(f"Unknown attention mode {mode}")
            weight = torch.sigmoid(lse[0].float() - bias[:, None])
            y = y[0].float() * weight[..., None]
        out[:valid, lo:hi].copy_(y.transpose(0, 1))
    return out
