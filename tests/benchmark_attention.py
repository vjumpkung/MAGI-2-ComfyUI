"""Run from the node directory with PYTHONPATH=. python tests/benchmark_attention.py"""
import time

import torch

from backend.attention import grouped
from backend.w4a8_ops import attention_with_sinks_sdpa


@torch.inference_mode()
def benchmark(n):
    torch.manual_seed(42)
    q, k, v = [torch.randn(n + 3, h, 128, device="cuda", dtype=torch.bfloat16)
               for h in (64, 8, 8)]
    sinks = torch.linspace(0, 14, 64, device="cuda")
    for mode in ("Default", "Flash H8", "SageAttention", "Sol Sparse"):
        def run():
            if mode == "Default":
                return attention_with_sinks_sdpa(q, k, v, sinks, n)
            return grouped(q, k, v, sinks, n, mode)

        run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        t = time.perf_counter()
        for _ in range(4):
            run()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 250
        mib = (torch.cuda.max_memory_allocated() - start) / 2**20
        y = run()
        if mode == "Default":
            ref = y
        error = float((y.float() - ref).norm() / ref.float().norm())
        print(f"{n} {mode}: {ms:.2f} ms, {mib:.1f} MiB, relative L2 {error:.5f}")
        del y


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    for length in (32768, 65536):
        benchmark(length)
