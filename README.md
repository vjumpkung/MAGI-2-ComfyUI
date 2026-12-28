# MAGI-2-ComfyUI

Clean, low-VRAM ComfyUI custom nodes for running **Sand AI's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)** audio-video diffusion transformer and **`Qwen3.5-27B`** text encoder quantized to **`W4A8 int` (`asym_w4a8_int8` + ConvRot 256)** with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — built for **consumer PCs with ≤ 32 GB VRAM** (8–12 GB / 16 GB / 24 GB / 32 GB GPUs).

- **Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
- **Quantization Engine:** **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)**
- **Upstream Code & Models:** [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) · [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)

---

## Highlights

- **Lazy import:** importing the extension never opens checkpoints or initializes CUDA (`torch loaded on import: False`).
- **Auto GPU detection & low-VRAM presets:** queries ComfyUI's native `comfy.model_management.get_free_memory()` and tunes VRAM cache, expert batching, FFN token chunking, and tiled decoding automatically.
- **0.90 GiB VRAM W4A8 `Qwen3.5-27B` text encoder:** streams all 64 decoder layers via `comfy_kitchen.w4a8_int8_linear` and keeps the `int8_tensorwise` embedding table on CPU (down from `49.30 GiB` BF16; `cos = 0.9717`).
- **First-Block Residual Cache (`cache_mode`):** skips all 36 MoE layers on low-drift middle steps (`0 GiB` extra VRAM — state cached in CPU `bfloat16`). **`Fast (1.5x)`** cuts full 16-step 32 GB VRAM renders from **`29.0 min` → `11.5 min` (`2.5×` faster)** with sharp frames and `0.9961` audio envelope correlation. *(Visual verification of `Turbo (1.9x)` is in progress.)*
- **Zero-copy 12-thread `O_DIRECT` pinned streaming (`2.2×–2.6×` faster):** bypasses Linux OS page-cache thrashing using a single unified barrier per MoE head (`5.10 GiB/s` real streaming, `torch.equal=True`), CUDA Event ping-pong synchronization, dense-layer RAM caching, and cross-layer head-0 lookahead prefetch — with automatic fallback on Windows/tmpfs.
- **Triton grouped MoE (`18.72×` faster):** bit-exact W4A8 unpack (`max_diff = 0.000000`), pre-routed activation-side Hadamard rotation (`top_k=8×` less work), tile-mapped grouped matmul, fused `swiglu7`, and automatic `comfy_kitchen` CUDA fallback when Triton is unavailable.
- **Dual single-file + sharded reader:** streams either `magi2_w4a8_int.safetensors` (`256.09 GiB`, bypassing Linux `safe_open()` `ENOMEM`) or `w4a8_sharded/` on Linux & Windows (verified without `resource`, `O_DIRECT`, or `preadv`).
- **Native ComfyUI integration:** `folder_paths` (`models/magi2`), `unload_all_models()` / `soft_empty_cache()` between stages, `ProgressBar` per layer (`steps × 40`), instant Cancel button, tiled `TurboVAED` with OOM auto-retry (`512 → 256 → 128`), and frame-accurate stereo audio trimming for `CreateVideo` + `SaveVideo`.

---

## Nodes

| Node | Category | Purpose |
| --- | --- | --- |
| **`MAGI-2 W4A8 · Memory & Swap`** | `MAGI-2/loading` | GPU preset (`Auto (Detect GPU)`, `8-12 GB`, `16 GB`, `24 GB`, `32 GB`, `Manual`), expert batching, token chunk, prefetch, `O_DIRECT` toggle, RAM/VRAM cache |
| **`MAGI-2 W4A8 · Load Model`** | `MAGI-2/loading` | Auto-discovers single `.safetensors` or `w4a8_sharded/` under `models/magi2` or `models/diffusion_models` (optional external NVMe override) |
| **`MAGI-2 W4A8 · Text Encode`** | `MAGI-2` | Prompt encoding via W4A8 `Qwen3.5-27B` (`0.90 GiB` VRAM); cached by ComfyUI across seed changes |
| **`MAGI-2 W4A8 · Encode First Frame`** | `MAGI-2` | Image-to-Video opening frame encoder using `Wan2.2_VAE.pth` |
| **`MAGI-2 W4A8 · Sampler`** | `MAGI-2` | Joint video + stereo audio sampling with Triton grouped MoE, opt-in First-Block Residual Cache (`Off (Exact)` / `Fast (1.5x)` / `Turbo (1.9x)`), per-layer progress, and instant Cancel |
| **`MAGI-2 W4A8 · Decode Video & Audio`** | `MAGI-2` | Tiled OOM-safe `TurboVAED` + `EAR_VAE` outputting `(IMAGE, AUDIO, FLOAT fps)` straight into `CreateVideo` → `SaveVideo` |

---

## Workflows (`examples/`)

Drag and drop either UI workflow directly onto ComfyUI:
- **Text-to-Video (Low VRAM):** [`examples/t2v_low_vram.json`](examples/t2v_low_vram.json) · [API](examples/t2v_low_vram_api.json)
- **Image-to-Video (Low VRAM):** [`examples/i2v_low_vram.json`](examples/i2v_low_vram.json) · [API](examples/i2v_low_vram_api.json)

---

## Consumer VRAM Presets

| GPU VRAM | `vram_cache_gb` | `experts_per_batch` | `token_chunk` | `tile_size` | `ram_cache_gb` | Recommended |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **8–12 GB** | `0` | `16` | `512` | `256` | `RAM - 16` | `640×352` |
| **16 GB** | `0` | `64` | `512` | `512` | `RAM - 16` | `640×352` / `896×512` |
| **24 GB** | `14` | `64` | `1024` | `512` | `RAM - 16` | `640×352` / `896×512` (`2` MoE layers in VRAM, peak `21.50 GiB`) |
| **32 GB** | `21` | `128` | `1024` | `0` | `RAM - 16` | `640×352` / `896×512` / `1280×720` (`3` MoE layers in VRAM, peak `28.33 GiB`) |

---

## Install in ComfyUI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git
pip install -r MAGI-2-ComfyUI/requirements.txt
```

Dependency versions are minimums, not pins. The benchmarks below used `transformers` 5.17.0; newer versions print a one-line note. To reproduce that baseline: `pip install "transformers==5.17.0" "diffusers==0.38.0"`.

### Download Models

Run these from the ComfyUI root folder (the one containing `models/`). The total is about 297 GB. The commands work in bash, PowerShell and cmd; if a download is interrupted, re-run the same command to continue. The `hf` CLI is installed by `requirements.txt`.

```bash
hf download Alissonerdx/MAGI-2-ComfyUI magi2_w4a8_int.safetensors --local-dir models/magi2
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors audio_latent_stats.safetensors --local-dir models/magi2
hf download Qwen/Qwen3.5-27B config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json video_preprocessor_config.json --local-dir models/magi2/text_encoder
hf download sand-ai/MAGI-2-TurboVAED config.json model.safetensors --local-dir models/magi2/turbo_vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir models/magi2/ear_vae
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir models/magi2
git clone https://github.com/SandAI-org/MAGI-2.git
```

Prefer the sharded checkpoint? Replace the first line with:

```bash
hf download Alissonerdx/MAGI-2-ComfyUI --include "w4a8_sharded/*" --local-dir models/magi2
```

`Wan2.2_VAE.pth` is only needed for image-to-video.

Recommended folder layout (also supports `models/diffusion_models`, `models/text_encoders`, `models/vae`, or custom NVMe overrides):

```text
ComfyUI/models/magi2/
├── magi2_w4a8_int.safetensors        # or w4a8_sharded/
├── qwen3.5_27b_w4a8_int.safetensors
├── audio_latent_stats.safetensors
├── text_encoder/                     # Qwen3.5-27B config.json + tokenizer files (no BF16 shards needed)
├── turbo_vae/                        # sand-ai/MAGI-2-TurboVAED
├── ear_vae/                          # earlab/EAR_VAE
└── Wan2.2_VAE.pth                    # Wan-AI/Wan2.2-TI2V-5B (for I2V)
```

The download commands above clone [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) inside the ComfyUI root (`ComfyUI/MAGI-2`). If you keep it elsewhere, pass `magi2_code_dir` or set `MAGI2_CODE_DIR`.

---

## Repository Structure

```text
MAGI-2-ComfyUI/
├── __init__.py
├── nodes.py                    # 6 focused ComfyUI nodes (lazy imports, tooltips, VALIDATE_INPUTS)
├── cli_test.py                 # Standalone runner sharing backend/pipeline.py
├── requirements.txt
├── backend/
│   ├── paths.py                # Auto-discovery across models/magi2, diffusion_models, text_encoders, vae
│   ├── pipeline.py             # SwapConfig, auto VRAM preset, stage helpers, tiled OOM-safe decode
│   ├── pread_safetensors.py    # Single-file & sharded reader + 12-thread batch O_DIRECT (Linux & Windows)
│   ├── qwen_w4a8.py            # 0.90 GiB VRAM streaming W4A8 Qwen3.5-27B text encoder
│   └── w4a8_ops.py             # Triton grouped MoE (18.72x) + ck fallback + pinned prefetch + cgroup cap
└── examples/
    ├── t2v_low_vram.json       # Drag-and-drop ComfyUI UI workflow
    ├── t2v_low_vram_api.json
    ├── i2v_low_vram.json       # Drag-and-drop ComfyUI UI workflow
    └── i2v_low_vram_api.json
```

## Verified Benchmarks (`640×352 @ 12.5 fps`, `5.0s` → `65 frames / 5.20s`, `top_k=8`)

| Profile / Run | Time | Peak VRAM | Host RAM (RSS / Peak) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-27B` W4A8 Text Encoder** | `5.0–14.0s` | **`0.90 GiB`** | `14.65 / 14.69 GiB` | Down from `49.30 GiB` BF16 (**54.7× less**), `cos = 0.9717` |
| **16 GB Zero-Cache (`vram=0G, ram=0G`)** | **`87.8s`/step** | **`7.86 GiB`** | **`5.61 / 14.69 GiB`** | Down from `200.8s` `mmap` (**`2.29×` faster**); tiled decode `1.44 GiB` |
| **24 GB Balanced (`vram=14G, ram=0G`)** | **`88.3s`/step** | **`21.50 GiB`** | `5.83 / 14.69 GiB` | `2` MoE layers resident in VRAM; decode `2.83 GiB` |
| **32 GB Fast (`vram=21G, ram=95G`, Exact)** | `87.8s` Step 1 · **`55.1–56.3s`/step** warm | **`28.33 GiB`** | `101.64 / 102.22 GiB` | `3` MoE layers in VRAM + `13` in RAM; decode `3.48 GiB` |
| **32 GB Fast — Full 16-Step (`cache_mode="Fast (1.5x)"`)** | **`11.5 min` (`688.7s`)** | **`28.33 GiB`** | `100.43 / 105.96 GiB` | **Denoising `11.1 min`** (`2.5×` faster vs `29.0 min` `mmap`); 5 skipped steps at `2.4–2.5s`, `audio_env_corr=0.9961`, visually sharp |
| **96 GB Cached (`vram=78G, ram=90G`, Exact 16-Step)** | **`13.1 min`** denoise | `82.89 GiB` | `100.21 / 110.75 GiB` | `11` VRAM / `12` RAM; `92.1s` Step 1 · `44.3–46.2s`/step Steps 2–16 |
| **Tiled Decode (`tile_size=256`) + Stereo Audio** | `~10s` | **`1.44 GiB`** | `6.40 GiB` | Full-frame decode: `3.48–3.96 GiB`; frame-synced `44.1 kHz` stereo |

> **Batch `O_DIRECT` v2 + cross-layer head-0 prefetch:** 12 threads with 1 unified barrier per MoE head and CUDA Event ping-pong sync lifts measured streaming throughput from **`4.04 GiB/s` (`1,689 ms/layer`) → `5.10 GiB/s` (`1,337 ms` per 6.82 GiB MoE layer)**, bit-exact (`torch.equal=True`). Visual verification of `Turbo (1.9x)` and `Euler-10` is currently in progress.
>
> **GPU Triton grouped MoE compute:** **`133.0 ms/layer`** (`8.31 ms/head`) on the full `17,079`-token sequence (**`18.72×`** faster than per-expert calls; bit-exact unpack `max_diff = 0.000000`).

## License

Model weights are governed by the **MAGI Model Community License** (non-commercial use) — see [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).
