# MAGI-2-ComfyUI

Clean, low-VRAM ComfyUI custom nodes for running **Sand AI's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)** audio-video diffusion transformer and **`Qwen3.5-27B`** text encoder quantized to **`W4A8 int` (`asym_w4a8_int8` + ConvRot 256)** with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — built for **consumer PCs with ≤ 32 GB VRAM** (8–12 GB / 16 GB / 24 GB / 32 GB GPUs).

- **Weights (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
- **Quantization Engine:** **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)**
- **Upstream Code & Models:** [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) · [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)

> **Active Optimization in Progress:** Run `git pull` inside `ComfyUI/custom_nodes/MAGI-2-ComfyUI` regularly (and restart ComfyUI) to pick up the latest speedups, nodes, and workflows.

---

## Highlights

- **Lazy import:** importing the extension never opens checkpoints or initializes CUDA (`torch loaded on import: False`).
- **Auto GPU detection & low-VRAM presets:** queries ComfyUI's native `comfy.model_management.get_free_memory()` and tunes VRAM cache, expert batching, FFN token chunking, and tiled decoding automatically.
- **0.90 GiB VRAM W4A8 `Qwen3.5-27B` text encoder (+ optional native ComfyUI `CLIP` wire):** streams all 64 decoder layers via `comfy_kitchen.w4a8_int8_linear` and keeps the `int8_tensorwise` embedding table on CPU (down from `49.30 GiB` BF16; `cos = 0.9717`). Or connect ComfyUI's native **`Load CLIP`** directly to the optional `clip` input — it applies MAGI-2's chat template, `layer -3`, and `prompt_start` slicing automatically.
- **Layer-shared Multi-Clip Batching (`batch_size = 1..16`):** reads the `256 GiB` model from SSD **once per step** and unpacks each Triton expert chunk once for all `N` videos (seeds `seed..seed+N-1`). Verified **`batch=4` at `16 GB` zero-cache: `92.1s` total (`23.0s/clip`, `3.83×/clip`), `7.86 GiB` peak VRAM (`0.00 GiB` extra), `v_cos = 0.999590`, `a_cos = 0.999123`**. Pick any clip in Decode via `clip_index`.
- **Native ComfyUI `SAMPLER` & `SIGMAS` support:** choose from **17 native ComfyUI samplers** and **9 schedulers** (`magi2_shifted` default with `video_shift=7.0`, `audio_shift=3.0`), or wire any ComfyUI `SAMPLER` / `SIGMAS` node directly into `MAGI-2 W4A8 · Sampler` (`euler` parity vs official loop: `v_max_diff = 0.00e+00`, `a_max_diff = 1.79e-07`).
- **Audio/Text `W4A16` outlier protection + Audio-Guarded First-Block Cache (`cache_mode`):** inspired by SGLang Diffusion Day-0 findings, the `<0.3%` audio/text tokens carrying `~35×` outliers run in exact `W4A16`/`BF16` inside dense/QKV/O/shared layers (`cos = 0.99738`, zero INT8 clipping), and First-Block Residual Cache measures video and audio drift separately (ignoring text/padding) while keeping `warmup=3` exact so speech stays crisp. **`Fast (1.5x)`** cuts full 16-step 32 GB VRAM renders from **`29.0 min` → `11.5 min` (`2.5×` faster)** (`audio_env_corr = 0.9961`). **`Turbo (1.9x)`** runs in **`8.1 min` denoise** (96 GB cached) with **`28.20 dB PSNR`, `0.8729 SSIM`, `0.9838` audio corr** — beating exact `Euler-10` (`25.57 dB`, `0.8192 SSIM`) by **`+2.63 dB`** for the exact same 10 full SSD reads!
- **Zero-copy 12-thread direct NVMe streaming (Linux `O_DIRECT` + Windows `FILE_FLAG_NO_BUFFERING`):** bypasses OS page-cache thrashing using a single unified barrier per MoE head (`5.10 GiB/s` real streaming, `torch.equal=True`), per-thread Win32 unbuffered handles on Windows (zero C++ build needed, 4096-byte aligned), CUDA Event ping-pong sync, dense-layer RAM caching, cross-layer head-0 lookahead prefetch, and exact-size `mmap + MADV_HUGEPAGE + cudaHostRegister` pinned host allocation on Linux (eliminating PyTorch 2.x power-of-2 pinned RAM over-allocation; slice-safe `weakref.finalize` cleanup) — with automatic fallback if unsupported.
- **Chunked FP32 `HyperConnection` (`pre`/`post`, `4096`-token slices):** bit-exact (`max_diff = 0.0`) token-wise chunking cuts transient activation VRAM by **`~5–11.5 GiB`** on long (`12s`) and `720p` clips without changing a single output bit.
- **Selectable Attention Backends (`attention_backend` in Sampler — see [`ATTENTION.md`](ATTENTION.md)):** `Default` preserves native FlashAttention/SDPA; **`Flash H8`** is bit-exact (`0.00000` L2) and saves **`-1.6` to `-6.3 GiB`** of attention VRAM (5s–720p); **`SageAttention`** (`2.55–2.76×` faster attention + same VRAM savings, optional package); and **`Sol Sparse`** (`2.15–2.37×` faster via Comfy Kitchen with lower L2 error than SageAttention).
- **Triton grouped MoE (`18.72×` faster) + safe fallback:** bit-exact W4A8 unpack (`max_diff = 0.000000`), pre-routed activation-side Hadamard rotation (`top_k=8×` less work), tile-mapped grouped matmul, fused `swiglu7` with graceful pure-PyTorch fallback if Triton JIT fails (e.g. missing `gcc`/`Python.h`), and automatic `comfy_kitchen` CUDA fallback when Triton is unavailable.
- **Dual single-file + sharded reader:** streams either `magi2_w4a8_int.safetensors` (`256.09 GiB`, bypassing Linux `safe_open()` `ENOMEM`) or `w4a8_sharded/` on Linux & Windows (verified without `resource`, `O_DIRECT`, or `preadv`).
- **Native ComfyUI integration:** standard ComfyUI folders (`models/diffusion_models`, `models/text_encoders`, `models/vae`, with `models/magi2` still supported as fallback), `unload_all_models()` / `soft_empty_cache()` between stages, `ProgressBar` per layer (`steps × 40`), instant Cancel button, tiled `TurboVAED` with OOM auto-retry (`512 → 256 → 128`), and frame-accurate stereo audio trimming for `CreateVideo` + `SaveVideo`.

---

## Nodes

| Node | Category | Purpose |
| --- | --- | --- |
| **`MAGI-2 W4A8 · Memory & Swap`** | `MAGI-2/loading` | GPU preset (`Auto (Detect GPU)`, `8-12 GB`, `16 GB`, `24 GB`, `32 GB`, `Manual`), expert batching, token chunk, prefetch, `O_DIRECT` toggle, RAM/VRAM cache |
| **`MAGI-2 W4A8 · Load Model`** | `MAGI-2/loading` | Auto-discovers single `.safetensors` or `w4a8_sharded/` under `models/diffusion_models` (or legacy `models/magi2`, plus optional external NVMe override) |
| **`MAGI-2 W4A8 · Text Encode`** | `MAGI-2` | Prompt encoding via built-in W4A8 `Qwen3.5-27B` (`0.90 GiB` VRAM, also supports R2V `references`) OR optional native ComfyUI **`Load CLIP`** wire (`clip`); auto-converts `@ImageN/@VideoN/@AudioN` tags (when `references` is connected) and official Enhancer JSON → Markdown |
| **`MAGI-2 W4A8 · Prompt Formatter`** | `MAGI-2` | Optional helper node (pure Python, zero VRAM): converts Prompt Guide `@tags` to MAGI-2 slot labels, renders official Enhancer JSON captions to exact MAGI-2 Markdown, or combines 3-part prose blocks into a `STRING` |
| **`MAGI-2 W4A8 · Prompt Batch`** | `MAGI-2` | Stack **1..16 distinct prompts** (split by `---`, blank line, or newline) into one `MAGI2_COND` (supports chaining via `cond_append` and optional native `CLIP`) — generates all prompts in **1 SSD pass!** |
| **`MAGI-2 W4A8 · Reference Media (R2V)`** | `MAGI-2` | Add reference image, video (optionally with its own audio track), or standalone audio in chain order (`ref_1`, `ref_2`, ... / `figure_1`, `video_1`, `audio_1`) |
| **`MAGI-2 W4A8 · Encode References (R2V)`** | `MAGI-2` | Encode chained R2V references via `Wan2.2_VAE.pth` (images/videos) and `EAR_VAE` (audio, 44.1 kHz) for `Sampler` |
| **`MAGI-2 W4A8 · Encode First Frame`** | `MAGI-2` | Image-to-Video opening frame encoder using `Wan2.2_VAE.pth` |
| **`MAGI-2 W4A8 · Sampler`** | `MAGI-2` | Joint video + stereo audio sampling with Triton grouped MoE, multi-prompt & `batch_size` (1..16 total clips), `cache_mode` (`Off` / `Fast` / `Turbo`), `attention_backend` (`Default` / `Flash H8` / `SageAttention` / `Sol Sparse`), 17 samplers / 9 schedulers + optional native **`SAMPLER`** & **`SIGMAS`** wires |
| **`MAGI-2 W4A8 · Decode Video & Audio`** | `MAGI-2` | Tiled OOM-safe `TurboVAED` + `EAR_VAE` (`clip_index` for batches) outputting `(IMAGE, AUDIO, FLOAT fps)` straight into `CreateVideo` → `SaveVideo` |
| **`MAGI-2 W4A8 · Decode Batch (All Clips)`** | `MAGI-2` | Decodes **every clip** from a multi-prompt or `batch_size > 1` run (loads `TurboVAED` & `EAR_VAE` once) and outputs ComfyUI lists straight into ONE `CreateVideo` → `SaveVideo` |

---

## Sample Showcase

### QTIP TCQ 2-bit (`127.84 GiB`) vs W4A8 (`256.09 GiB`) — Same-Seed Side-by-Side (`3×` Faster, `24.5 GiB` VRAM)

Quantized with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** (`7.03×` smaller than `965 GB` BF16). On a simulated consumer PC (`32 GB VRAM + 128 GB RAM`, `vram_cache=22G, ram_cache=95G`, `Flash H8`, `Off (Exact)`), all `127.84 GiB` stay resident in RAM + VRAM with **zero SSD reads after step 1** (`13.9s/step` steady, `24.46 GiB` peak VRAM, `98.5 GiB` peak RAM):

- **Barista Portrait & Hands (Seed 77, `640×352`, `5.0s`, `16 steps`):** `W4A8` (`11m34s`, `43.3s/step`, `66.9 GiB` VRAM) vs `QTIP 2-bit` (`4m20s`, `13.9s/step` steady, `24.5 GiB` VRAM, `98.5 GiB` RAM) — `PSNR 14.73 dB · SSIM 0.6797 · Audio corr 0.891` (clean 5-finger hands & latte art physics).
- **Red Fox in Snow (Seed 42, `640×352`, `5.0s`, `16 steps`):** `W4A8` (`13m04s`, `49.0s/step`, `66.9 GiB` VRAM) vs `QTIP 2-bit` (`4m17s`, `13.9s/step` steady, `24.5 GiB` VRAM, `98.4 GiB` RAM) — `PSNR 17.76 dB · SSIM 0.7657 · Audio corr 0.930`.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fh_w4a8_vs_qtip2.mp4"><img src="assets/samples/fh_w4a8_vs_qtip2.jpg" width="90%" alt="Barista Face and Hands Side-by-Side: W4A8 vs QTIP TCQ 2-bit (HUD Metrics)" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fh_w4a8_vs_qtip2.mp4"><strong>Play Barista Side-by-Side with Audio (HF)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/fh_w4a8_vs_qtip2.mp4"><strong>Download (GitHub Release)</strong></a>
</p>

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fox_w4a8_vs_qtip2.mp4"><img src="assets/samples/fox_w4a8_vs_qtip2.jpg" width="90%" alt="Red Fox Side-by-Side: W4A8 vs QTIP TCQ 2-bit (HUD Metrics)" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/fox_w4a8_vs_qtip2.mp4"><strong>Play Red Fox Side-by-Side with Audio (HF)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/fox_w4a8_vs_qtip2.mp4"><strong>Download (GitHub Release)</strong></a>
</p>

### 12-Second Multi-Shot Crossover — Goku Kamehameha vs Will Smith (`13.4 min`, `W4A16` audio protection)

Single-pass `12.24s` (`153 frames`, `35,368` tokens, `44.1 kHz` stereo) anime + photorealistic live-action generation (`Turbo 1.9x`, `3` audio-guarded cache hits in `4.7–4.8s`, `76.38 GiB` VRAM, `-23.8 dB` mean / `-6.1 dB` peak).

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/goku_willsmith_12s.mp4"><img src="assets/samples/goku_willsmith_12s.jpg" width="85%" alt="Goku Kamehameha vs Will Smith 12s Storyboard" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/goku_willsmith_12s.mp4"><strong>Play MP4 with Audio (HF)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/magi2_goku_willsmith.mp4"><strong>Download (GitHub Release)</strong></a> · <a href="SAMPLES.md"><strong>Full Prompt &amp; Metrics</strong></a>
</p>

### Reference-to-Video (R2V) Side-by-Side — 1-Face & 2-Face Demos (`MAGI-2 W4A8` Nodes)

Generated end-to-end with the ComfyUI R2V nodes (`MAGI2W4A8ReferenceMedia` → `TextEncode` & `EncodeReferences` → `Sampler` → `Decode`): **1-face (`Grandpa & T-Rex`, `13.3 min`, `TextEncode 0.63 GiB VRAM`)** and **2-face (`Grandma & CEO Cat`, `14.9 min`, `TextEncode 0.99 GiB VRAM`)** — preserving faces, glasses, clothing patterns, and props across new scenes with synchronized stereo voice & SFX.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_showcase_side_by_side.mp4"><img src="assets/samples/r2v_showcase_side_by_side.jpg" width="85%" alt="R2V Side-by-Side Showcase: Reference Image(s) Left, Generated Video Right" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_showcase_side_by_side.mp4"><strong>Play Combined R2V Side-by-Side (HF, 16s)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/r2v_showcase_side_by_side.mp4"><strong>Download (GitHub Release)</strong></a> · <a href="SAMPLES.md"><strong>Individual Clips &amp; Prompts</strong></a>
</p>

### 10-Video Batch @ 32 GB VRAM (`48.5 min` / `4.8 min/video`)

Ten distinct `640×352 @ 12.5 fps` (`5.0s`, `44.1 kHz` stereo + spoken English voice) clips generated in **one single layer-shared batch pass (`batch_size=10`, seeds `100..109`)** in **`48.5 min` (`4.8 min/video`)** at **`27.65 GiB` peak VRAM** (`cache_mode="Turbo (1.9x)"`, `vram_cache=21G`, `ram_cache=70G`).

- **Watch all videos inline with stereo audio (Hugging Face):** [`Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md)
- **All thumbnails, exact prompts & full metrics:** [`SAMPLES.md`](SAMPLES.md)
- **Direct MP4 downloads (GitHub Releases):** [`samples-batch10`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/tag/samples-batch10)

<table>
  <tr>
    <td align="center" width="33%"><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4"><img src="assets/samples/batch10/t2v_battle10_07.jpg" width="100%" alt="Clip 08 (Seed 107)" /></a><br /><sub><strong>Seed 107</strong> · Play MP4</sub></td>
    <td align="center" width="33%"><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4"><img src="assets/samples/batch10/t2v_battle10_09.jpg" width="100%" alt="Clip 10 (Seed 109)" /></a><br /><sub><strong>Seed 109</strong> · Play MP4</sub></td>
    <td align="center" width="33%"><a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4"><img src="assets/samples/batch10/t2v_battle10_03.jpg" width="100%" alt="Clip 04 (Seed 103)" /></a><br /><sub><strong>Seed 103</strong> · Play MP4</sub></td>
  </tr>
</table>

---

## Workflows (`examples/`)

Drag and drop any UI workflow directly onto ComfyUI:
- **Text-to-Video (Low VRAM):** [`examples/t2v_low_vram.json`](examples/t2v_low_vram.json) · [API](examples/t2v_low_vram_api.json)
- **Multi-Prompt Batch (Multiple Prompts in 1 SSD Pass):** [`examples/t2v_multi_prompt_batch.json`](examples/t2v_multi_prompt_batch.json) · [API](examples/t2v_multi_prompt_batch_api.json)
- **Image-to-Video (Low VRAM):** [`examples/i2v_low_vram.json`](examples/i2v_low_vram.json) · [API](examples/i2v_low_vram_api.json)
- **Reference-to-Video / R2V (Image, Video & Audio Refs):** [`examples/r2v_low_vram.json`](examples/r2v_low_vram.json) · [API](examples/r2v_low_vram_api.json)

> **R2V prompt syntax ([Official Prompt Guide](https://sand.ai/resource/magi-2-prompt-guide/)):** **`MAGI-2 W4A8 · Reference Media (R2V)`** accepts **1–4 `LoadImage` wires** (`image`..`image_4`), native **`LoadVideo` (`VIDEO`)**, and **`LoadAudio` (`AUDIO`)** (or file paths), and chains via `prev_refs` up to MAGI-2's official limits (**50 images, 10 videos, 10 standalone audios**). Connect the output to **both** `Text Encode` (`references`) and `Encode References` (`references`). See the Prompting Guide section below for exact tag mapping and auto-conversion.

---

## Prompting Guide & Auto-Converter

- **Official Prompt Guide:** **[sand.ai/resource/magi-2-prompt-guide](https://sand.ai/resource/magi-2-prompt-guide/)**
- **Official Enhancer Specs (structured JSON schema):** [`t2v.md`](https://github.com/SandAI-org/MAGI-2/blob/main/inference/prompt_enhancement/prompts/t2v.md) · [`i2v.md`](https://github.com/SandAI-org/MAGI-2/blob/main/inference/prompt_enhancement/prompts/i2v.md)

### What Format MAGI-2 Actually Reads
1. **Natural / 3-part prose (recommended for quick T2V, I2V & R2V):**
   - **Visual & Subject:** aesthetic/style, environment, lighting, lens/framing, and identity anchors.
   - **Chronological Action & Camera:** time-ordered beats that match your `seconds` value (avoid packing 15s of story into a 5s clip).
   - **Synchronized Audio:** spoken dialogue in quotes (`says "..."`), foley/SFX, ambience, or `"No music or speech."` for clean ambience.
2. **Official Enhancer JSON → Exact Markdown (auto-converted):** paste a JSON object matching the official T2V (`global_layer` + `dynamic_layer`) or I2V (`global_caption` + `shot_timeline`) schema directly into **`Text Encode`**, **`Prompt Batch`**, or **`Prompt Formatter`** — it is automatically rendered to MAGI-2's exact Markdown (`pe_markdown.py` parity).
3. **R2V Slot Labels (`@tags` auto-converted):** inside `Qwen3.5-27B`, MAGI-2 registers each reference as `ref_N / figure_N`, `ref_N / video_N`, or `ref_N / audio_N`. When `references` is connected to **`MAGI-2 W4A8 · Text Encode`**, Prompt Guide tags are **automatically converted** (email-safe — e.g. `test@Image1.com` is untouched):

| Prompt Guide Tag | Converted Inside `Text Encode` (R2V) | Meaning |
| --- | --- | --- |
| `@Image1`, `@Image2`, ... *(or `@FigureN`)* | `figure_1`, `figure_2`, ... | N-th reference image |
| `@Video1`, `@Video2`, ... | `video_1`, `video_2`, ... | N-th reference video |
| `@Audio1`, `@Audio2`, ... | `audio_1`, `audio_2`, ... | N-th reference audio |
| `@Ref1`, `@Ref2`, ... | `ref_1`, `ref_2`, ... | Global reference slot across all modalities |

Want to preview or build the converted string before encoding? Drop in **`MAGI-2 W4A8 · Prompt Formatter`** (zero VRAM, pure Python) and wire its `prompt` `STRING` output into `Text Encode` or `Prompt Batch`.

### Quick Examples

**T2V (3-part prose, 5s):**
```text
Handheld 35mm documentary shot at blue hour on a rain-soaked neon alley, shallow depth of field, warm tungsten reflections on wet asphalt. A courier pushes a bicycle past a steaming ramen stall, slows down, and glances toward the camera as the wind shakes the plastic curtain. Steady rain pattering on metal awnings, distant traffic hum, soft bicycle freewheel clicking, and the sizzling sound of the ramen grill. No music or speech.
```

**R2V (copy-pasteable with `@ImageN` tags — auto-converted to `figure_N`):**
```text
Cinematic live-action medium shot inside a glowing retro spaceship cockpit. @Image1 sits in the captain's chair beside @Image2 wearing a tiny headset. Over the first few seconds, @Image1 points cautiously at the flashing console while @Image2 calmly slams a big red button; colorful sparks and confetti burst from the control panel. Hum of ship engines, warning beeps, a crisp plastic click, and @Image1 laughs saying "Well, that wasn't the coffee button!"
```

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

Dependency versions are minimums, not pins. The benchmarks in this README used `transformers` 5.17.0; newer versions print a one-line note. To reproduce that baseline: `pip install "transformers==5.17.0" "diffusers==0.38.0"`.

Standard ComfyUI folder layout (`ComfyUI/models/magi2/` also remains auto-detected as a backwards-compatible fallback, and external NVMe paths work via `model_path_override`):

```text
ComfyUI/models/
├── diffusion_models/
│   ├── magi2_w4a8_int.safetensors        # or w4a8_sharded/
│   └── audio_latent_stats.safetensors
├── text_encoders/
│   ├── qwen3.5_27b_w4a8_int.safetensors
│   └── Qwen3.5-27B/                      # config.json + tokenizer JSONs only (not needed with native Load CLIP)
└── vae/
    ├── turbo_vae/                        # sand-ai/MAGI-2-TurboVAED
    ├── ear_vae/                          # earlab/EAR_VAE
    └── Wan2.2_VAE.pth                    # Wan-AI/Wan2.2-TI2V-5B (for I2V)
```

Clone [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) inside the ComfyUI root (`ComfyUI/MAGI-2`):

```bash
git clone https://github.com/SandAI-org/MAGI-2.git ComfyUI/MAGI-2
```

If you keep it elsewhere, pass `magi2_code_dir` or set `MAGI2_CODE_DIR`.

---

## Step-by-Step: Download & Where Every Model Goes

### Option 1 — One-Command Downloader (Recommended, Linux & Windows)

```bash
# Sharded (default — 41 shards + model.safetensors.index.json, stock safetensors compatible):
python ComfyUI/custom_nodes/MAGI-2-ComfyUI/download_models.py --format sharded

# Single file (256.09 GiB):
python ComfyUI/custom_nodes/MAGI-2-ComfyUI/download_models.py --format single

# Custom external NVMe folder (flat layout; skip aux codecs if you already have them):
python ComfyUI/custom_nodes/MAGI-2-ComfyUI/download_models.py --format sharded --dir /mnt/nvme/magi2 --skip-aux
```

Add `--dry-run` to preview every file and destination folder before downloading.

### Option 2 — Manual `hf download` CLI

```bash
# 1. Main W4A8 model (pick sharded OR single) + audio stats -> models/diffusion_models/
hf download Alissonerdx/MAGI-2-ComfyUI \
  --include "w4a8_sharded/**" "audio_latent_stats.safetensors" \
  --local-dir ComfyUI/models/diffusion_models

# 2. Qwen3.5-27B W4A8 text encoder -> models/text_encoders/
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors \
  --local-dir ComfyUI/models/text_encoders

# 3. Qwen3.5-27B tokenizer/config JSONs + chat_template.jinja only (skip if using ComfyUI's native Load CLIP wire)
hf download Qwen/Qwen3.5-27B \
  --include "*.jinja" "*.json" "*.txt" "tokenizer.model" \
  --exclude "*.safetensors" "*.safetensors.index.json" "*.bin" \
  --local-dir ComfyUI/models/text_encoders/Qwen3.5-27B

# 4. Video decoder (TurboVAED) -> models/vae/turbo_vae/
hf download sand-ai/MAGI-2-TurboVAED --local-dir ComfyUI/models/vae/turbo_vae

# 5. Audio decoder (EAR_VAE 44.1 kHz stereo) -> models/vae/ear_vae/
hf download earlab/EAR_VAE \
  --include "pretrained_weight/ear_vae_44k.pyt" "*.json" "config/**" \
  --local-dir ComfyUI/models/vae/ear_vae

# 6. Image-to-Video first-frame VAE (only needed for I2V) -> models/vae/
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ComfyUI/models/vae
```

### Where Every File Goes (Exact Folder Table)

| File / Folder | Source Repo | Standard ComfyUI Path | Legacy Fallback | Size | Required For |
| --- | --- | --- | --- | ---: | --- |
| `w4a8_sharded/` *(or `magi2_w4a8_int.safetensors`)* | `Alissonerdx/MAGI-2-ComfyUI` | `ComfyUI/models/diffusion_models/` | `models/magi2/` | `~256 GiB` | T2V & I2V |
| `qwen3.5_27b_w4a8_int.safetensors` | `Alissonerdx/MAGI-2-ComfyUI` | `ComfyUI/models/text_encoders/` *(also native `Load CLIP`)* | `models/magi2/` | `17.00 GiB` | T2V & I2V |
| `audio_latent_stats.safetensors` | `Alissonerdx/MAGI-2-ComfyUI` | `ComfyUI/models/diffusion_models/` | Checkpoint folder or `models/magi2/` | `672 B` | T2V & I2V |
| `Qwen3.5-27B/` *(JSONs only, no BF16 shards)* | `Qwen/Qwen3.5-27B` | `ComfyUI/models/text_encoders/Qwen3.5-27B/` | `models/magi2/text_encoder/` | `~12 MB` | Built-in TE *(not needed with native `Load CLIP`)* |
| `turbo_vae/` | `sand-ai/MAGI-2-TurboVAED` | `ComfyUI/models/vae/turbo_vae/` | `models/magi2/` | `~1.5 GB` | T2V & I2V |
| `ear_vae/` *(contains `pretrained_weight/ear_vae_44k.pyt`)* | `earlab/EAR_VAE` | `ComfyUI/models/vae/ear_vae/` | `models/magi2/` | `~0.5 GB` | T2V & I2V |
| `Wan2.2_VAE.pth` | `Wan-AI/Wan2.2-TI2V-5B` | `ComfyUI/models/vae/Wan2.2_VAE.pth` | `models/magi2/` | `~1.4 GB` | I2V only |

### How to Select a Sharded Folder or External NVMe Path
- **Auto-dropdown:** place `w4a8_sharded/` inside `ComfyUI/models/diffusion_models/` (or legacy `models/magi2/`), restart ComfyUI, and select **`w4a8_sharded`** in `MAGI-2 W4A8 · Load Model`.
- **External NVMe (`model_path_override`):** paste the folder path (e.g. `D:/magi2/w4a8_sharded` or `/mnt/nvme/magi2/w4a8_sharded`), the `model.safetensors.index.json` path, or the single `.safetensors` path. `audio_latent_stats.safetensors` is auto-detected both inside `w4a8_sharded/` and in its parent folder.
- **Using ComfyUI's native `Load CLIP`:** put `qwen3.5_27b_w4a8_int.safetensors` in `ComfyUI/models/text_encoders/`, load it with native `Load CLIP` (ComfyUI auto-detects `Qwen3.5-27B` and uses its built-in tokenizer), and plug `CLIP` into the optional `clip` input of `MAGI-2 W4A8 · Text Encode` or `MAGI-2 W4A8 · Prompt Batch`. Leave `clip` unconnected to use the built-in `0.90 GiB` VRAM streaming loader.

---

## Repository Structure

```text
MAGI-2-ComfyUI/
├── __init__.py
├── ATTENTION.md                # Optional attention_backend guide & RTX 5090 benchmarks
├── nodes.py                    # 11 focused ComfyUI nodes (lazy imports, tooltips, VALIDATE_INPUTS)
├── SAMPLES.md                  # 10-video batch showcase + exact prompt & verified metrics
├── cli_test.py                 # Standalone runner sharing backend/pipeline.py
├── download_models.py          # One-command HF downloader (sharded/single + aux codecs)
├── pyproject.toml              # ComfyUI Registry package metadata
├── requirements.txt
├── backend/
│   ├── attention.py            # Grouped Flash H8, SageAttention 2 & Sol Sparse with LSE sinks
│   ├── paths.py                # Auto-discovery across models/magi2, diffusion_models, text_encoders, vae
│   ├── pipeline.py             # SwapConfig, native CLIP wire, auto VRAM preset, batching, tiled decode
│   ├── prompt_format.py        # Pure-Python @tag normalizer + official enhancer JSON->Markdown renderer
│   ├── pread_safetensors.py    # Single-file & sharded reader + 12-thread batch O_DIRECT (Linux & Windows)
│   ├── qwen_w4a8.py            # 0.90 GiB VRAM streaming W4A8 Qwen3.5-27B text encoder
│   ├── samplers.py             # 17 native ComfyUI samplers, 9 schedulers, SAMPLER/SIGMAS bridge
│   └── w4a8_ops.py             # Triton grouped MoE (18.72x) + ck fallback + pinned prefetch + cgroup cap
├── tests/
│   ├── benchmark_attention.py  # Reproducible attention backend benchmark
│   └── test_attention.py       # Numerical GQA + attention sinks tests
└── examples/
    ├── t2v_low_vram.json             # Drag-and-drop ComfyUI UI workflow
    ├── t2v_low_vram_api.json
    ├── t2v_multi_prompt_batch.json   # Multi-prompt stacked batch (1 SSD pass -> all MP4s)
    ├── t2v_multi_prompt_batch_api.json
    ├── i2v_low_vram.json             # Drag-and-drop ComfyUI UI workflow
    ├── i2v_low_vram_api.json
    ├── r2v_low_vram.json             # Reference-to-Video (image/video/audio refs)
    └── r2v_low_vram_api.json
```

## Verified Benchmarks (`640×352 @ 12.5 fps`, `5.0s` → `65 frames / 5.20s`, `top_k=8`)

| Profile / Run | Time | Peak VRAM | Host RAM (RSS / Peak) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-27B` W4A8 Text Encoder** | `5.0–14.0s` | **`0.90 GiB`** | `14.65 / 14.69 GiB` | Down from `49.30 GiB` BF16 (**54.7× less**), `cos = 0.9717` |
| **16 GB Zero-Cache (`vram=0G, ram=0G`)** | **`87.8s`/step** | **`7.86 GiB`** | **`5.61 / 14.69 GiB`** | Down from `200.8s` `mmap` (**`2.29×` faster**); tiled decode `1.44 GiB` |
| **16 GB Zero-Cache (`batch=4`, layer-shared)** | **`92.1s` total (`23.0s`/clip)** | **`7.86 GiB`** | `11.68 / 14.89 GiB` | **`3.83×`/clip** vs `batch=1` (`88.2s`), **`0.00 GiB` extra VRAM**, `v_cos=0.999590`, `a_cos=0.999123` |
| **24 GB Balanced (`vram=14G, ram=0G`)** | **`88.3s`/step** | **`21.50 GiB`** | `5.83 / 14.69 GiB` | `2` MoE layers resident in VRAM; decode `2.83 GiB` |
| **32 GB + 64 GB RAM (`vram=21G, ram=48G`)** | `87.8s` Step 1 · **`68.7s`/step** warm | **`28.33 GiB`** | `50.38 / 50.46 GiB` | `3` MoE layers in VRAM + `6` in RAM |
| **32 GB Fast (`vram=21G, ram=95G`, Exact)** | `87.8s` Step 1 · **`55.1–56.3s`/step** warm | **`28.33 GiB`** | `101.64 / 102.22 GiB` | `3` MoE layers in VRAM + `13` in RAM; decode `3.48 GiB` |
| **32 GB Fast — Full 16-Step (`cache_mode="Fast (1.5x)"`)** | **`11.5 min` (`688.7s`)** | **`28.33 GiB`** | `100.43 / 105.96 GiB` | **Denoising `11.1 min`** (`2.5×` faster vs `29.0 min` `mmap`); 5 skipped steps at `2.4–2.5s`, `audio_env_corr=0.9961`, visually sharp |
| **32 GB Fast — 10-Video Batch (`batch=10`, `Turbo (1.9x)`)** | **`48.5 min` (`4.8 min`/video)** | **`27.65 GiB`** | `88.77 / 106.93 GiB` | `vram=21G, ram=70G`; 5 skipped steps at `19.4–20.2s` (`1.9–2.0s`/clip); spoken English voice + SFX on all 10 clips ([samples](SAMPLES.md)) |
| **96 GB Cached (`vram=78G, ram=90G`, `Turbo (1.9x)`)** | **`8.1 min`** denoise (`499.6s` total) | `82.89 GiB` | — | **`28.20 dB PSNR`, `0.8729 SSIM`, `0.9838` audio corr** (beats `Euler-10` `25.57 dB` / `0.8192 SSIM` for the same 10 SSD reads!) |
| **96 GB Cached (`vram=78G, ram=90G`, `Euler-10`)** | **`7.6 min`** denoise (`466.2s` total) | `82.89 GiB` | — | `25.57 dB PSNR`, `0.8192 SSIM`, `0.9907` audio corr |
| **96 GB Cached (`vram=78G, ram=90G`, Exact 16-Step)** | **`13.1 min`** denoise | `82.89 GiB` | `100.21 / 110.75 GiB` | `11` VRAM / `12` RAM; `92.1s` Step 1 · `44.3–46.2s`/step Steps 2–16 |
| **Tiled Decode (`tile_size=256`) + Stereo Audio** | `~10s` | **`1.44 GiB`** | `6.40 GiB` | Full-frame decode: `3.48–3.96 GiB`; frame-synced `44.1 kHz` stereo |

> **Batch `O_DIRECT` v2 + cross-layer head-0 prefetch:** 12 threads with 1 unified barrier per MoE head and CUDA Event ping-pong sync lifts measured streaming throughput from **`4.04 GiB/s` (`1,689 ms/layer`) → `5.10 GiB/s` (`1,337 ms` per 6.82 GiB MoE layer)**, bit-exact (`torch.equal=True`).
>
> **GPU Triton grouped MoE compute:** **`133.0 ms/layer`** (`8.31 ms/head`) on the full `17,079`-token sequence (**`18.72×`** faster than per-expert calls; bit-exact unpack `max_diff = 0.000000`).

## License

Model weights are governed by the **MAGI Model Community License** (non-commercial use) — see [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).
