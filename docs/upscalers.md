# Video & 2D Image Upscalers on RTX 3090 (`sm_86`) · Stage 13

[← English README](../README.md) · [Русская версия](../README.ru.md) · [Raw Telemetry (`results.json`)](../benchmarks/results.json) · [Quality Audit (`quality.json`)](../benchmarks/quality.json)

<p align="center">
  <a href="../assets/dashboard/chart-upscalers-3090.svg"><img src="../assets/dashboard/chart-upscalers-3090.svg" alt="Video & 2D Image Upscaler Benchmarks on RTX 3090 GPU 1" width="100%" /></a>
</p>

## Why Benchmark Upscalers on GPU 1?

Generating native `1080p`/`2K` video directly on one **24 GiB RTX 3090** (`sm_86`) inflates sequence length quadratically (`4×` tokens vs `832×480`). On a dedicated media GPU alongside `GPU 0` / `GPU 2` LLMs, **generate at native fast `832×480` (video) or `1024×1024` (image) and upscale `2×` (`1664×960` / `2048×2048`)** — provided the upscaler neither stalls the pipeline for minutes nor introduces plastic edge halos (`edge ringing`) or FP16 black-frame overflows.

In **Stage 13**, we audited the late-2026 upscaler ecosystem (Reddit `/r/upscaling`, `/r/archviz`, `/r/comfyui`, GitHub, HuggingFace, Hacker News; `Nov 12 – Dec 12, 2026`), dissected **`freddiefiasco/STUDIO-ARTEGRA` (Artegra Enhancer v6.0.0 Beta 1)** at source level, and ran **30 verified hardware runs** + full-reference/no-reference perceptual audits (`VMAF`, `PSNR`, `SSIM`, `LPIPS`, `OpenCLIP ViT-B-32`, temporal stability, `halo_p99_vs_lanczos`) exclusively on isolated **`GPU 1` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`)**.

---

## Landscape Audit (`/last30days` · Nov 12 – Dec 12, 2026)

| Category | Engine / Project | Architecture &amp; Weight Footprint | RTX 3090 `sm_86` Status |
| :--- | :--- | :--- | :--- |
| **1-Step C++ / Diffusion VSR** | **`sfumato-ai/tela v0.5.20` `--upscaler relayvsr:x2`** (`LightX2V` / `RelayVSR`) | 1-step distilled Wan/DiT INT8-ConvRot + FlashVAE (`relayvsr_x2_lightx2v_int8_convrot`) | **Tested (CLI &amp; ComfyUI)** — `4.38 s` (`2.20 GiB`) for `73f` `832×480→1664×960`, chained end-to-end `+3.2 s` |
| **1-Step Restoration VSR** | **`ByteDance` `SeedVR2 3B INT8-ConvRot`** (`tela` / `ComfyUI`) | 3B DiT restoration (`seedvr2_3b_int8_convrot`, EMA VAE FP16) | **Tested (`tela` &amp; ComfyUI)** — `57.47 s` in `tela` vs `158.57 s` in ComfyUI (`2.76×` faster in C++), highest semantic CLIP (`35.03 FR`) |
| **2D DiT Super-Resolution** | **`kandinsky-image-sr 2.0 W4A8-ConvRot`** | 2.28 GB `AsymW4A8Int8Layout` flow-matching DiT + FLUX VAE | **Tested (`GPU 1`)** — **`9.10 s` warm** (`17.01 s` cold) `1024→2048px` @ `7.43 GiB` proc; best 2D DiT LPIPS (`0.181 FR`) |
| **Multi-Pass ArchViz Suite** | **`freddiefiasco/STUDIO-ARTEGRA` (`v6.0.0 Beta 1`)** | Windows GUI (`pywebview`/tray) + ComfyUI node pack (`claude_creative`): `DAT-2` Stage-0 → 2-pass `Juggernaut XL Ragnarok` + `TTPlanet Tile` + `MistoLine` + `SAM 3.1` + `Hyper-SDXL 8-step` + `v4_finish_halo` (`edge3f`) | **Source-audited + Stage-0 &amp; `edge3f` Halo Reduction benchmarked**; full multi-pass suite requires `~14.5 GiB` downloads and focuses on multi-minute creative ArchViz restyling (`~57m` cited on heavy 2K→8K runs in `/r/upscaling`) |
| **Creative 2D DiT Benchmark** | **`ComfyUI` `DAT-2 → Z-Image-Turbo BF16` (`5 steps, denoise=0.33`)** | Native ComfyUI creative re-detail blueprint (`4xRealWebPhoto_v4_dat2` + `z_image_turbo_bf16`) | **Tested (`GPU 1`)** — `37.78 s` cold `1024→2048px` (`22.00 GiB` peak), adds heavy texture (`Laplacian 433.3`) while shifting pixels (`PSNR 19.93`, `LPIPS 0.397 FR`) |
| **Compact CNN / Transformer SR** | **`4xRealWebPhoto_v4_dat2`** / **`4xNomosWebPhoto_RealPLKSR`** / **`2x_pulse`** | Spandrel PyTorch SISR networks (`139.8 MB` / `29.6 MB` / `1.4 MB`) | **All 3 Tested (Video &amp; 2D)** — DAT-2 BF16 wins 2D LPIPS (`0.092 FR`) &amp; lowest halo (`18.7`); RealPLKSR wins Video VMAF (`89.15`); PULSE wins speed (`0.10 s` warm 2D, `7.10 s` 73f vid @ `0.85 GiB`) |
| **Streaming VSR** | **`OpenImagingLab/FlashVSR-v1.1`** (`ComfyUI-FlashVSR_Ultra_Fast`) | 1-step streaming Wan 1.3B VSR with LCSC KV cache | **Source-audited** (`6.9 GB` weights skipped to prioritize `RelayVSR` / `SeedVR2` under 100 Mbps WAN link; strong streaming alternative for `>200f` clips) |

---

## Engineering Discoveries

### 1. `4xRealWebPhoto_v4_dat2` Silent FP16 Overflow on Ampere (`→ Black 12 KB PNG`)

When loaded via Spandrel in `torch.float16` on RTX 3090, `4xRealWebPhoto_v4_dat2` overflows internal adaptive spatial attention activations, writing a valid-header **`12 KB` pure-black/NaN `2048×2048` PNG** with `exit_code=0`. Switching inference dtype to Ampere-native **`torch.bfloat16`** (`bench/upscale_bench.py`) completely eliminates the overflow:
- Output becomes a crisp `6.73 MB` `2048×2048` PNG (`mean=98.4/255`).
- Achieves the **best full-reference 2D image LPIPS (`0.09234`)**, highest FR semantic CLIP (`35.024`), and **lowest `halo_p99_vs_lanczos` (`18.67`)** of all tested upscalers.

### 2. Deep Dive: Artegra Enhancer `v6.0.0b1` (`STUDIO-ARTEGRA`) Architecture &amp; Halo Reduction (`edge3f`)

Auditing `engines/STUDIO-ARTEGRA/artegra-enhancer/engine/{controls,fast_recipe,turbo_recipe,graph_v5t}.py` and `custom_nodes/claude_creative/v4finish_halo.py` reveals:
1. **Use-case scope:** Artegra v6 is a **multi-pass creative ArchViz image restyler**, not a video upscaler. Even its `Bolt` / `Turbo` modes tile an SDXL checkpoint (`Juggernaut XL Ragnarok`), two ControlNets (`TTPlanet Tile v2`, `MistoLine`), `PerturbedAttentionGuidance`, `SAM 3.1`, and `Hyper-SDXL 8-step LoRA` (`2` passes of `4` steps each).
2. **Genuine borrowable jewel — `v4_finish_halo` (`dehalo='edge3f'`):** After diffusion tiling, Artegra's `ClaudeV4Finish` node blends creative texture (`S`), structural pass (`B`), Stage-0 upscale (`init`), and low-res source (`pre`) using:
   - Sobel-norm edge clamping (`edge_profile_clamp3`) relative to a Lanczos reference `Q` so contrast edges cannot overshoot beyond local neighborhood bounds,
   - Opponent-color (`a/b`) chroma clamp and low-frequency (`lf_hyb`) color lock to stop watercolor bleed,
   - `hardware_islands` / `litter_islands` fallback around tiny geometric details.
3. **Measured Stage-0 + `edge3f` benchmark (`bench/upscale_bench.py --algo dat2_artegra_dehalo`):**
   - Verified `controls.resolve → fast_recipe → turbo_recipe → graph_v5t.apply_halo_reduction(dehalo='edge3f')` graph sanity check passes cleanly (`fin['inputs']['dehalo'] == 'edge3f'`).
   - Running `4xRealWebPhoto_v4_dat2` (`BF16`) + `v4_finish_halo` at `1024→2048px` preserves strong pixel fidelity (`PSNR 31.25 dB`, `SSIM 0.9006`, `LPIPS 0.1144 FR`, `CLIP 34.81`) while raising `laplacian_var` (`287.11 → 440.55`).
   - **CPU bottleneck:** `v4_finish_halo` runs SciPy `minimum_filter` / `maximum_filter` / `gaussian_filter` sequentially on CPU, adding **`+35.86 s` per `2048×2048` frame** (`16.64 s` DAT-2 warm → `52.50 s` warm total). Porting `edge_profile_clamp3` to `torch.nn.functional` / Triton on CUDA is an obvious zero-regret optimization.

### 3. Why `tela v0.5.20` Destroys ComfyUI Overhead on Short Video Upscaling

Even though both engines run the exact same quantized checkpoint weights (`relayvsr_x2_lightx2v_int8_convrot.safetensors` and `seedvr2_3b_int8_convrot.safetensors`):
- **`RelayVSR` (`832×480 → 1664×960`, 73f + AAC):** `tela` finishes cold CLI in **`4.60 s`** (`auto`, `5.56 GiB`) and **`4.38 s`** (`--vram-budget 3gb`, **`2.20 GiB`** VRAM!) — **`5.6×–5.9×` faster than cold ComfyUI (`25.77 s`, `7.58 GiB`)**. Even better, `tela render --upscaler relayvsr:x2` can chain directly after MiniMax-H3 `832×480` generation, producing a `1664×960` stereo `.mp4` in **`50.37 s`** (`+3.24 s` over the `47.13 s` un-upscaled H3 CLI!).
- **`SeedVR2 3B INT8` (`832×480 → 1664×960`, 73f + AAC):** `tela` finishes in **`57.47 s`** (`19.95 GiB`) vs ComfyUI `SeedVR2TemporalChunk` (`158.57 s`, `17.42 GiB`, `+11.98 GiB` host RAM delta) — **`2.76×` faster**.
- **ComfyUI warm graph execution cache caveat:** Repeating an identical ComfyUI API prompt (`same seed & input filename`) returns cached outputs in `0.35–0.56 s` with `0%` GPU utilization (`execution cache hit`), so warm HTTP timings for ComfyUI are excluded to prevent misleading comparisons.

---

## Hardware & Perceptual Benchmark Tables (`GPU 1`)

### Track A: Video `2×` Upscaling (`832×480 → 1664×960`, 73 frames + audio) + FR (`416×240 → 832×480`)

| Engine &amp; Model | Wall Clock (`1664×960`) | Peak VRAM | Host RAM Δ | `VMAF` ↑ (FR) | `PSNR` ↑ (FR) | `SSIM` ↑ (FR) | `LPIPS` ↓ (FR) | `CLIP` (`1664` / FR) | `Subj` / `Flick` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CPU `Lanczos 2×`** (`ffmpeg`) | baseline | `0.00 GiB` | — | `84.53` | **`35.00 dB`** | **`0.9461`** | `0.1402` | `35.28 / 33.81` | `0.951 / 0.929` |
| **`tela` `RelayVSR` (`--vram-budget 3gb`)** | **`4.38 s`** (`2.42 s` FR) | **`2.20 GiB`** | `+2.34 GiB` | `78.87` | `32.13 dB` | `0.9253` | `0.1234` | `35.74 / 34.44` | `0.945 / 0.925` |
| **`tela` `RelayVSR` (`auto`)** | **`4.60 s`** | `5.56 GiB` | `+2.03 GiB` | — | — | — | — | `35.64 / —` | `0.946 / 0.926` |
| **`PULSE 2x FP16`** (per-frame PyTorch) | **`7.10 s`** (`2.61 s` GPU) | **`0.85 GiB`** | `+1.83 GiB` | `87.26` | **`34.83 dB`** | **`0.9444`** | **`0.1125`** | **`35.89`** `/ 34.67` | `0.951 / 0.929` |
| **`RealPLKSR` (`4xNomosWebPhoto`)** | `22.89 s` (`18.24 s` GPU) | `1.84 GiB` | `+2.54 GiB` | **`89.15`** | `33.30 dB` | `0.9434` | `0.1183` | `35.53 / 34.69` | **`0.954`** `/ 0.929` |
| **`ComfyUI+Sage` `RelayVSR` (cold)** | `25.77 s` | `7.58 GiB` | `+3.36 GiB` | — | — | — | — | `35.86 / —` | `0.947 / 0.926` |
| **`tela` `H3` + `--upscaler relayvsr:x2`** | **`50.37 s`** (gen+up) | `22.59 GiB` | `+3.23 GiB` | — | — | — | — | `35.84 / —` | `0.945 / 0.925` |
| **`tela` `SeedVR2 3B INT8`** | `57.47 s` (`16.14 s` FR) | `19.95 GiB` | `+2.30 GiB` | `76.06` | `29.93 dB` | `0.9115` | `0.1408` | `35.09 /` **`35.03`** | `0.946 / 0.918` |
| **`ComfyUI+Sage` `SeedVR2 3B INT8`** | `158.57 s` | `17.42 GiB` | `+11.98 GiB` | — | — | — | — | `35.71 / —` | `0.948 / 0.920` |

### Track B: 2D Image `2×` Upscaling (`1024×1024 → 2048×2048` PNG) + FR (`512×512 → 1024×1024`)

| Engine &amp; Model | Warm GPU / CLI | Cold Wall | Peak VRAM (Proc / Torch) | `PSNR` ↑ (FR) | `SSIM` ↑ (FR) | `LPIPS` ↓ (FR) | `CLIP` (`2048` / FR) | `Laplacian` (`2048`) | `Halo p99` ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Lanczos 2×`** | CPU baseline | — | `0.00 GiB` | `31.89 dB` | `0.9039` | `0.2196` | `33.88 / 33.98` | `80.80` | `0.00` |
| **`PULSE 2x FP16`** | **`0.10 s`** | `4.56 s` (`0.33 s` infer) | **`0.56 / 0.21 GiB`** | **`33.10 dB`** | **`0.9207`** | `0.1216` | `33.70 / 34.77` | `320.10` | `27.00` |
| **`tela` `RelayVSR` (`3gb`)** | `1.54 s` (CLI) | `1.54 s` | **`1.96 GiB`** | — | — | — | `34.59 / —` | `232.92` | `64.67` |
| **`RealPLKSR`** (`4xNomos`) | **`1.56 s`** | `7.52 s` (`1.89 s` infer) | `1.08 / 0.45 GiB` | `29.16 dB` | `0.8699` | `0.2233` | `33.98 / 34.76` | **`654.67`** | `41.00` |
| **`tela` `RelayVSR` (`auto`)** | `1.69 s` (CLI) | `1.69 s` (`1.43 s` FR) | `5.32 GiB` | `24.06 dB` | `0.7641` | `0.2957` | **`34.81`** `/ 33.35` | `221.97` | `62.00` |
| **`tela` `SeedVR2 3B INT8`** | `4.39 s` (CLI) | `4.39 s` (`3.02 s` FR) | `4.97 GiB` | `24.03 dB` | `0.7405` | `0.3461` | `33.81 / 34.58` | `259.39` | `58.33` |
| **`ComfyUI` `SeedVR2 3B`** | — | `8.13 s` | `6.50 GiB` | — | — | — | `34.01 / —` | `317.37` | `60.00` |
| **`Kandinsky ImageSR 2.0 W4A8`** | **`9.10 s`** | `32.96 s` (`17.01 s` infer) | `7.43 / 5.75 GiB` | `27.33 dB` | `0.8321` | `0.1812` | `33.97 / 34.70` | `451.43` | `45.00` |
| **`DAT-2` (`4xRealWebPhoto` `BF16`)** | `16.64 s` | `38.19 s` (`17.09 s` infer) | `4.80 / 2.30 GiB` | `32.02 dB` | `0.9029` | **`0.0923`** | `34.21 /` **`35.02`** | `287.11` | **`18.67`** |
| **`ComfyUI` `Z-Image Creative`** | — | `37.78 s` | `22.00 GiB` | `19.93 dB` | `0.5005` | `0.3971` | `32.50 / 33.62` | `433.32` | `46.00` |
| **`Artegra v6 DAT-2 + edge3f`** | `52.50 s` | `110.83 s` (`53.48 s` infer) | `4.80 / 2.26 GiB` | `31.25 dB` | `0.9006` | `0.1144` | `34.10 / 34.81` | `440.55` | `32.00` |

---

## Final Upscaler Routing Decision for the 3rd RTX 3090

| Workload | Primary Engine (`GPU 1` / GPU2) | Why |
| :--- | :--- | :--- |
| **Fast Video `2×` (`480p → 960p/1080p`)** | **`tela v0.5.20 --upscaler relayvsr:x2 --vram-budget 3gb`** | **`4.38 s`** for `73f` + stereo audio in **`2.20 GiB` VRAM** (`+3.2 s` chained onto MiniMax-H3) |
| **Pixel-Faithful / High-VMAF Video** | **`PULSE 2x FP16`** (fast) / **`4xNomosWebPhoto_RealPLKSR`** (sharp) | **`VMAF 87.26 / 89.15`**, `LPIPS 0.1125 / 0.1183`, `< 2 GiB` VRAM, zero diffusion drift |
| **Faithful 2D Photo/Render `2×` (`→2048px`)** | **`4xRealWebPhoto_v4_dat2` (`BF16`)** (or `PULSE 2x` when sub-second needed) | **Lowest `LPIPS 0.0923`** &amp; **lowest `halo_p99 18.67`** (MUST use `BF16` or `FP32`, never `FP16`!) |
| **2D Diffusion Restoration (`→2048px`)** | **`Kandinsky ImageSR 2.0 W4A8`** (paired with `v4_finish_halo` if edge-clamping needed) | **`9.10 s` warm**, best 2D DiT structural accuracy (`LPIPS 0.1812`), runs `AsymW4A8Int8` cleanly on `sm_86` |
| **Heavy Generative Restyling (`ArchViz`)** | **`ComfyUI` `Z-Image-Turbo Creative`** or full **`STUDIO-ARTEGRA v6`** (explicit batch queue only) | Intentionally diverges (`PSNR 19.9 dB`) to synthesize new material detail; run offline rather than inline |
