# MAGI-2 sampler attention

Restart ComfyUI and select `attention_backend` in the MAGI-2 sampler. Default preserves the existing FlashAttention or PyTorch path. The alternatives process eight query heads at once. They apply to joint diffusion attention only.

- **Flash H8** uses PyTorch CUDA FlashAttention with per-head log-sum-exp correction. Try it when memory limits sequence length.
- **SageAttention** uses SageAttention 2 with native grouped queries and log-sum-exp correction. The fastest option in this test.
- **Sol Sparse** uses Comfy Kitchen Sol with a conservative routing threshold of −4. Each head receives a zero-value key with the learned sink logit. Its block always participates in the exact branch.

Both approximate modes may affect motion and audio. Missing GPU kernels raise an error. Switch back to Default if your installation lacks the requested kernel.

## RTX 5090 synthetic benchmark

PyTorch 2.14.0+cu130, SageAttention 2.2.0, Comfy Kitchen 0.2.44. Random BF16 inputs, 64 query heads, 8 KV heads, head dimension 128. Each time averages four calls after one warm-up. Memory measures incremental peak PyTorch allocation including output. Relative L2 compares the attention output to the node's PyTorch implementation.

| Backend | 32,768 tokens | 65,536 tokens | Peak MiB at 65,536 | Relative L2 at 65,536 |
|---|---:|---:|---:|---:|
| PyTorch baseline | 173.07 ms | 718.83 ms | 8224 | 0 |
| Flash H8 | 218.76 ms | 684.20 ms | 1796 | 0 |
| SageAttention | 69.66 ms | 260.09 ms | 1796 | 0.03945 |
| Sol Sparse | 79.93 ms | 302.87 ms | 1900 | 0.01576 |

Full render time, total VRAM and perceptual quality require separate measurements with model weights. Sequence length, model cache, other GPU consumers and the decoder all affect the 32 GB budget.

Run in the ComfyUI environment from the node directory with the optional kernels installed.

```bash
PYTHONPATH=. python tests/test_attention.py
PYTHONPATH=. python tests/benchmark_attention.py
```
