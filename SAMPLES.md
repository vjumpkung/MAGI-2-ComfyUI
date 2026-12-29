# MAGI-2 W4A8 — Video Showcase & Verified Metrics

- **Watch all videos inline with stereo audio on Hugging Face:** [`Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/SAMPLES.md)
- **Download all MP4s from GitHub Releases:** [`samples-batch10`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/tag/samples-batch10)

---

## 1. 12-Second Multi-Shot Crossover — Goku Kamehameha vs Will Smith

Single-pass `12.24s` (`153 frames`, `35,368` tokens) anime + photorealistic live-action sequence generated with **`W4A16` audio/text outlier protection** and **modality-aware First-Block Cache (`Turbo 1.9x`)**.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/goku_willsmith_12s.mp4"><img src="assets/samples/goku_willsmith_12s.jpg" width="85%" alt="Goku Kamehameha vs Will Smith 12s Storyboard" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/goku_willsmith_12s.mp4"><strong>Play MP4 (HF)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/magi2_goku_willsmith.mp4"><strong>Download (GitHub Release)</strong></a>
</p>

| Metric | Value |
| --- | --- |
| **Resolution / Duration** | `640×352 @ 12.5 fps`, `12.24s` (`153 frames`, `39` vid / `528` aud latents, `35,368` tokens, `44.1 kHz` stereo) |
| **Sampling** | `16 steps`, `euler` + `magi2_shifted` (`v_shift=7`, `a_shift=3`), `top_k=8`, `seed=42`, `cache_mode="Turbo (1.9x)"` |
| **Preset / Cache** | `vram_cache=62 GiB`, `ram_cache=90 GiB` (`9` MoE layers in VRAM + `12` in RAM), `W4A16` audio/text protection |
| **Total End-to-End Time** | **`13.4 min` (`803.1s`)** (Denoising: `13.2 min`) |
| **Text Encode (`Qwen3.5-27B W4A8`)** | `4.8s` · Peak VRAM `0.43 GiB` |
| **Cache Hits** | 3 skipped steps (`6, 8, 10`) in **`4.7–4.8s`** (`v_delta=0.0505–0.0580`, `a_delta=0.0796–0.0884`) |
| **Peak VRAM / RAM** | `76.38 GiB` VRAM · `93.72 / 107.94 GiB` RAM |
| **Decode (`TurboVAED` + `EAR_VAE`)** | `3.61 GiB` peak VRAM |
| **Audio Health** | `-23.8 dB` mean / `-6.1 dB` peak |

<details>
<summary><strong>Full multi-shot prompt</strong></summary>

```text
A cinematic, absurdly over-the-top anime crossover sequence with photorealistic live-action elements.

[0:00–0:04] EXT. SKY ABOVE A SUBURBAN NEIGHBORHOOD — DAY

Goku hovers high above the clouds, looking down with an intensely focused expression. His orange gi flutters violently in the wind as an enormous golden-blue energy aura erupts around him. He pulls both hands back to his side, gathering energy between his palms. The familiar blue-white Kamehameha energy sphere rapidly intensifies, illuminating the surrounding clouds. Goku shouts "KAMEHAMEHAAAA!" and unleashes a colossal beam of blue energy, directing it straight down toward Will Smith's house. The beam tears through the atmosphere with blinding light and tremendous force.

[0:04–0:07] HARD CUT — INT. WILL SMITH'S HOUSE — DINING ROOM

A sudden shift to an ordinary, photorealistic live-action setting. Will Smith sits comfortably at his dining table, casually enjoying a large plate of spaghetti. He twirls his fork around the pasta, completely oblivious to the impending catastrophe. The atmosphere is peaceful. Natural daylight streams through the windows. He looks genuinely satisfied with his meal.

[0:07–0:10] THE FINAL SCOOP

Close-up of Will Smith preparing to eat the very last scoop of spaghetti. He carefully winds the remaining pasta around his fork, raises it toward his mouth and smiles with satisfaction. Just as the fork is about to reach his mouth, an intense blue light floods the dining room.

A split-second later, an enormous Kamehameha blast obliterates the exterior of the house. A deafening explosion of energy, wind and debris violently erupts through the room. Will Smith is instantly blasted backwards out of his chair and out of frame by the shockwave, his spaghetti and fork flying dramatically through the air.

[0:10–0:12] FINAL SHOT

The dining room is engulfed in dust and blue energy. The dining chair lies overturned. The untouched final scoop of spaghetti lands on the table. A beat of complete silence.

Cinematic camera movement, spectacular anime energy effects seamlessly composited into photorealistic live action, exaggerated comedic timing, realistic physics, dramatic lighting, crisp details, high production value. Maintain visual continuity between shots. The contrast between Goku's apocalyptic attack and Will Smith's completely ordinary dinner is the central comedic element.
```

</details>

---

## 2. Reference-to-Video (R2V) — Side-by-Side Demos (1-Face & 2-Face)

End-to-end runs using the ComfyUI R2V nodes (`MAGI2W4A8ReferenceMedia` → `MAGI2W4A8TextEncode` & `MAGI2W4A8EncodeReferences` → `MAGI2W4A8Sampler` → `MAGI2W4A8Decode`). Reference portrait(s) appear on the left; the generated `640×352 @ 12.5 fps` (`8.08s`, `44.1 kHz` stereo) clip appears on the right.

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_showcase_side_by_side.mp4"><img src="assets/samples/r2v_showcase_side_by_side.jpg" width="85%" alt="R2V Side-by-Side Showcase" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_showcase_side_by_side.mp4"><strong>Play Combined 16s Side-by-Side (HF)</strong></a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/r2v_showcase_side_by_side.mp4"><strong>Download (GitHub Release)</strong></a><br />
  <sub>Individual side-by-side: <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_grandpa_trex_side_by_side.mp4">Grandpa &amp; T-Rex (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/r2v_grandpa_trex_side_by_side.mp4">GH</a> | <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v_grandma_cat_spaceship_side_by_side.mp4">Grandma &amp; CEO Cat (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/r2v_grandma_cat_spaceship_side_by_side.mp4">GH</a></sub>
</p>

| Metric | Clip A — Grandpa & T-Rex (`1` Face Ref, Seed `42`) | Clip B — Grandma & CEO Cat (`2` Face Refs, Seed `77`) |
| --- | ---: | ---: |
| **Resolution / Duration** | `640×352 @ 12.5 fps`, `8.08s` (`101 frames`, `27,594` tok) | `640×352 @ 12.5 fps`, `8.08s` (`101 frames`, `31,795` tok) |
| **Text Encode (`Qwen3.5-27B W4A8` + vision)** | `6.4s` · `0.63 GiB` peak VRAM | `17.1s` · `0.99 GiB` peak VRAM |
| **Encode References (`Wan2.2_VAE.pth`)** | `2.5s` · `5.08 GiB` peak VRAM | `2.4s` · `5.08 GiB` peak VRAM |
| **Denoising (`16 steps`, `Turbo 1.9x`, `vram=68G`)** | `13.1 min` (`2` cache hits: `Steps 6, 8` @ `3.8s`) | `14.5 min` (`1` cache hit: `Step 8` @ `4.3s`) |
| **Total End-to-End** | **`13.3 min`** | **`14.9 min`** |
| **Peak VRAM / RAM** | `73.34 GiB` / `105.54 GiB` | `74.98 GiB` / `107.76 GiB` |
| **Decode (`TurboVAED` + `EAR_VAE`)** | `3.52 GiB` VRAM | `3.52 GiB` VRAM |
| **Audio Health** | `-22.3 dB` mean / `-5.7 dB` peak | `-20.1 dB` mean / `-5.6 dB` peak |

[Watch both scenes with their reference images](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/r2v_comparison.mp4) · [ComfyUI workflow](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/r2v_low_vram.json)

### [Dinner can wait](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/r2v_grandpa_trex.mp4) · seed 42

- [ref_1 — ref_grandpa.jpg](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/ref_grandpa.jpg)

### [Do NOT touch that button](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/r2v_grandma_cat_spaceship.mp4) · seed 77

- [ref_1 — ref_grandma.jpg](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/ref_grandma.jpg)

- [ref_2 — ref_cat_ceo.jpg](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/r2v/ref_cat_ceo.jpg)

<details>
<summary><strong>Exact R2V Prompts</strong></summary>

**Grandpa & T-Rex (`ref_1` = Grandpa portrait):**
```text
In a sunny cozy kitchen, ref_1 calmly stirs a steaming pot of stew on the stove until a glowing blue interdimensional portal rips open right outside the kitchen window and a colossal photorealistic T-Rex pokes its huge scaly head inside, roaring loudly for food. Completely unfazed and annoyed, ref_1 turns around, bonks the T-Rex lightly on the nose with his wooden spoon, and shouts firmly in a clear humorous voice: 'Hey! Dinner is not ready yet! Wait outside!' The giant T-Rex whimpers awkwardly and pulls back. Dynamic handheld 35mm cinema camera, natural sunlit kitchen lighting, crisp details, clear realistic spoken English voice, deep dinosaur roar and whimper, sizzling pot, stereo audio. No background music.
```

**Grandma & CEO Cat (`ref_1` = Scientist Grandma, `ref_2` = CEO Cat via `image` + `image_2`):**
```text
Inside a chaotic neon-lit sci-fi spaceship bridge with flashing red alarms and sparking control panels, ref_1 frantically points at a giant glowing red self-destruct button on the console while shouting in a panicked clear voice: 'Do NOT touch that button! We will blow up the whole galaxy!' Sitting calmly right beside the console, ref_2 maintains unbroken deadpan eye contact with ref_1, slowly raises one tiny suited paw, and deliberately presses the big red button anyway. Alarms go wild, confetti and harmless sparks burst from the ceiling as ref_1 stares in utter disbelief. Cinematic 35mm live-action comedy lighting, crisp details, clear realistic spoken English voice, loud sci-fi klaxon alarms, mechanical button click, pop of confetti and sparks in stereo audio. No background music.
```

</details>

---

## 3. 10-Video Batch Showcase (32 GB VRAM)

Ten synchronized audio-video clips (**seeds `100..109`**) generated in **one single layer-shared batch pass (`batch_size=10`)** using **MAGI-2 W4A8 ConvRot (`482B` MoE)** on a **32 GB VRAM** preset — reading the `256 GiB` checkpoint from SSD only **once per non-skipped step** (`0.00 GiB` extra VRAM per clip).

## Prompt (Exact)

> `A ferocious battle at night in a rain-drenched rocky canyon between a battle-scarred medieval warrior woman without a helmet wielding a glowing ember-forged greatsword and a colossal obsidian-scaled dragon-like beast with jagged horns and glowing molten veins. As the colossal creature lunges forward smashing wet boulders with sparks and rainwater exploding into the air, the warrior looks up in close-up and shouts defiantly in a fierce clear voice: 'Stand your ground! It ends tonight!' before leaping aside and slashing across the monster's flank in a shower of golden embers. Dynamic handheld 35mm cinema camera, lightning flashes illuminating rain streaks and steam. Clear realistic spoken English voice, thunderous guttural creature roars, clashing steel, shattering stone, and pouring rain in stereo audio. No background music.`

## Settings & Verified Metrics

| Metric | Value |
| --- | --- |
| **Resolution / Duration** | `640×352 @ 12.5 fps`, `5.0s` (`65 frames / 5.20s`, `44.1 kHz` stereo) |
| **Sampling** | `16 steps`, `euler` + `magi2_shifted` (`v_shift=7`, `a_shift=3`), `top_k=8`, `cache_mode="Turbo (1.9x)"` |
| **Batch / Seeds** | `batch_size=10` (seeds `100..109`) |
| **Preset** | **32 GB VRAM** (`vram_cache=21 GiB`, `ram_cache=70 GiB`, `experts_per_batch=128`, `token_chunk=1024`) |
| **Total End-to-End Time (10 videos)** | **`48.5 min` (`2,908.6s`)** → **`4.8 min / video`** |
| **Text Encode (`Qwen3.5-27B W4A8`)** | `4.7s` · Peak VRAM `0.31 GiB` · RAM `14.64 GiB` |
| **Denoising (`16 steps`, `10 clips`)** | Step 1: `267.0s` (`26.7s/clip`) · Full steps 2–16: `245.3–254.4s` (`24.5–25.4s/clip`) · 5 skipped steps (`5, 7, 9, 11, 13`): `19.4–20.2s` (`1.9–2.0s/clip`) |
| **Peak VRAM** | **`27.65 GiB`** (`3` MoE layers in VRAM + `8` in RAM) |
| **Host RAM (RSS / Peak)** | `88.77 GiB` / `106.93 GiB` |
| **Decode (`TurboVAED` + `EAR_VAE`)** | `3.48 GiB` peak VRAM |
| **Audio Health (all 10 clips)** | Synchronized spoken English voice + SFX (`-20.9` to `-22.4 dB` mean, `-4.7` to `-6.8 dB` peak) |

## Videos (Click any thumbnail to play with audio)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4"><img src="assets/samples/batch10/t2v_battle10_07.jpg" width="100%" alt="Seed 107" /></a><br />
      <strong>Seed 107</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_07.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_07.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4"><img src="assets/samples/batch10/t2v_battle10_09.jpg" width="100%" alt="Seed 109" /></a><br />
      <strong>Seed 109</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_09.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_09.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4"><img src="assets/samples/batch10/t2v_battle10_03.jpg" width="100%" alt="Seed 103" /></a><br />
      <strong>Seed 103</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_03.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_03.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_01.mp4"><img src="assets/samples/batch10/t2v_battle10_01.jpg" width="100%" alt="Seed 101" /></a><br />
      <strong>Seed 101</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_01.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_01.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_04.mp4"><img src="assets/samples/batch10/t2v_battle10_04.jpg" width="100%" alt="Seed 104" /></a><br />
      <strong>Seed 104</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_04.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_04.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_05.mp4"><img src="assets/samples/batch10/t2v_battle10_05.jpg" width="100%" alt="Seed 105" /></a><br />
      <strong>Seed 105</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_05.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_05.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_02.mp4"><img src="assets/samples/batch10/t2v_battle10_02.jpg" width="100%" alt="Seed 102" /></a><br />
      <strong>Seed 102</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_02.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_02.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_06.mp4"><img src="assets/samples/batch10/t2v_battle10_06.jpg" width="100%" alt="Seed 106" /></a><br />
      <strong>Seed 106</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_06.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_06.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_08.mp4"><img src="assets/samples/batch10/t2v_battle10_08.jpg" width="100%" alt="Seed 108" /></a><br />
      <strong>Seed 108</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_08.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_08.mp4">Download (GitHub Release)</a>
    </td>
    <td align="center" width="50%">
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_00.mp4"><img src="assets/samples/batch10/t2v_battle10_00.jpg" width="100%" alt="Seed 100" /></a><br />
      <strong>Seed 100</strong><br />
      <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/batch10/t2v_battle10_00.mp4">Play MP4 (HF)</a> · <a href="https://github.com/alisson-anjos/MAGI-2-ComfyUI/releases/download/samples-batch10/t2v_battle10_00.mp4">Download (GitHub Release)</a>
    </td>
  </tr>
</table>
