<div align="center">

<img src="assets/hero-banner.svg" alt="rtx3090-videogen-lab — Video & Image Generation Benchmarks on RTX 3090 sm_86" width="100%" />

<p>
  <img src="assets/nav/lang-en-on.svg" height="22" alt="Language: English" />
  <a href="README.ru.md"><img src="assets/nav/lang-ru-link.svg" height="22" alt="Русский" /></a>
  <a href="docs/borrow-matrix.md"><img src="assets/nav/doc-matrix-en.svg" height="22" alt="Borrow Matrix" /></a>
  <a href="docs/stages.md"><img src="assets/nav/doc-stages-en.svg" height="22" alt="13 Stages" /></a>
  <a href="docs/engines.md"><img src="assets/nav/doc-engines-en.svg" height="22" alt="Engines" /></a>
  <a href="docs/upscalers.md"><img src="assets/nav/doc-upscalers-en.svg" height="22" alt="Upscalers" /></a>
  <a href="docs/setup.md"><img src="assets/nav/doc-setup-en.svg" height="22" alt="Setup" /></a>
  <a href="docs/faq.md"><img src="assets/nav/doc-faq-en.svg" height="22" alt="FAQ" /></a>
  <a href="llms.txt"><img src="assets/nav/doc-llms.svg" height="22" alt="llms.txt" /></a>
  <a href="https://github.com/sayomiyori/qwen4-35b-a3b-lab"><img src="assets/nav/lab-qwen.svg" height="22" alt="qwen4-35b-a3b-lab" /></a>
</p>

<p>
  <a href="https://github.com/sayomiyori/rtx3090-videogen-lab/stargazers"><img src="https://img.shields.io/github/stars/sayomiyori/rtx3090-videogen-lab?style=flat-square&logo=github&color=C2410C&labelColor=0B0E16" alt="GitHub Stars" /></a>
  <a href="https://github.com/sayomiyori/rtx3090-videogen-lab/commits/main"><img src="https://img.shields.io/github/last-commit/sayomiyori/rtx3090-videogen-lab?style=flat-square&logo=git&color=0F766E&labelColor=0B0E16" alt="Last Commit" /></a>
  <img src="https://img.shields.io/badge/GPU%201-RTX%203090%2024%20GiB%20sm__86-C2410C?style=flat-square&logo=nvidia&logoColor=FB923C&labelColor=0B0E16" alt="GPU 1 RTX 3090 24 GiB sm_86" />
  <img src="https://img.shields.io/badge/tela-v0.5.20%205.83x-EA580C?style=flat-square&labelColor=0B0E16" alt="tela v0.5.20 5.83x" />
  <img src="https://img.shields.io/badge/PCIe%20Stream-5.43%20GiB%20(0%25%20loss)-0F766E?style=flat-square&labelColor=0B0E16" alt="PCIe Stream 5.43 GiB" />
</p>

<p>
  <a href="assets/dashboard/badge-minimax-speedup.svg"><img src="assets/dashboard/badge-minimax-speedup.svg" alt="5.83x faster MiniMax-H3 on tela v0.5.20 serve vs ComfyUI (40.11s vs 233.89s)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-vram-streaming.svg"><img src="assets/dashboard/badge-vram-streaming.svg" alt="5.43 GiB peak VRAM streaming on tela with zero speed penalty (51.24s v0.5.18 / 52.21s v0.5.20)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-wan22-speed.svg"><img src="assets/dashboard/badge-wan22-speed.svg" alt="7.78x Wan 2.2 A14B speedup using LightX2V 4-step LoRA (44.66s vs 347.47s)" width="32.5%" /></a>
</p>

<p>
  <a href="assets/dashboard/badge-imagegen-warm.svg"><img src="assets/dashboard/badge-imagegen-warm.svg" alt="2.51s warm 1024x1024 FLUX.2-Klein-4B PNG on ComfyUI+SageAttention (2.64s ed-server compute)" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-warm-encode.svg"><img src="assets/dashboard/badge-warm-encode.svg" alt="0.00s warm prompt encode via tela v0.5.20 disk BlobStore and 0.62s pinned RAM TE" width="32.5%" /></a>&nbsp;
  <a href="assets/dashboard/badge-engines-tested.svg"><img src="assets/dashboard/badge-engines-tested.svg" alt="72 measured GPU 1 runs across 7 engines, 6 upscalers, 4 runtime modules, and quality evaluation" width="32.5%" /></a>
</p>

<p>
  <a href="#tldr"><img src="assets/nav/sec-tldr-en.svg" height="22" alt="TL;DR" /></a>
  <a href="#benchmarks"><img src="assets/nav/sec-bench-en.svg" height="22" alt="Benchmarks" /></a>
  <a href="#upscalers"><img src="assets/nav/sec-upscalers-en.svg" height="22" alt="Upscalers" /></a>
  <a href="#3rd-gpu-stack-verdict"><img src="assets/nav/sec-stack-en.svg" height="22" alt="3rd GPU Stack" /></a>
  <a href="#borrow-matrix--implemented-runtime-modules"><img src="assets/nav/sec-borrow-en.svg" height="22" alt="What to Borrow" /></a>
  <a href="#rig-topology"><img src="assets/nav/sec-rig-en.svg" height="22" alt="Rig Topology" /></a>
  <a href="#caveats"><img src="assets/nav/sec-caveats-en.svg" height="22" alt="Caveats" /></a>
  <a href="#how-to-reproduce"><img src="assets/nav/sec-repro-en.svg" height="22" alt="Reproduce" /></a>
  <a href="#docs"><img src="assets/nav/sec-docs-en.svg" height="22" alt="Docs" /></a>
</p>

</div>

---

Hardware-verified benchmarking of open video and image generation runtimes on an **NVIDIA RTX 3090 (24 GiB VRAM, `sm_86`)** backed by an **AMD EPYC 7543** and **503 GiB DDR4 RAM** — built specifically to pick the optimal serving stack for the dedicated 3rd GPU of the [`qwen4-35b-a3b-lab`](https://github.com/sayomiyori/qwen4-35b-a3b-lab) server (`GPU 0` &amp; `GPU 2` left untouched via `CUDA_VISIBLE_DEVICES=1`).

Seven runtimes were measured end-to-end on GPU 1 (`tela` `v0.5.18` &amp; `v0.5.20`, `ComfyUI`, `edge-dit.cpp`, `stable-diffusion.cpp`, `nunchaku` SVDQ-INT4, `cache-dit`, `mmgp`), four companion repositories were audited at the code level (`creatify-ai/native-video-inference`, `LightX2V`, `FastVideo`, `MagCache`), and **the key architectural patterns were implemented directly in [`runtime/`](runtime/__init__.py) and verified on GPU 1**. Every launch script, stdlib telemetry runner ([`bench/measure.py`](bench/measure.py)), perceptual quality evaluator ([`bench/quality_eval.py`](bench/quality_eval.py)), raw log, and `ffprobe`/PyAV/PNG validation stays in the repository.

Every number below was measured on GPU 1. Unsupported checkpoints and gaps — `stable-diffusion.cpp` rejecting NVFP4 AWQ text-encoder scales (`[1600, 5120, 1, 1]`), `tela serve v0.5.18` crashing with `--step-cache tea` (fixed in **`v0.5.20`**; missing `ffmpeg` fail-fast reported &amp; fixed upstream at [`sfumato-ai/tela#309`](https://github.com/sfumato-ai/tela/issues/309)), `edge-dit.cpp` requiring non-packed MiniMax-H3/Wan 2.1 weights, and Ampere (`sm_86`) emulating FP8/NVFP4 ops — are documented explicitly under [`#caveats`](#caveats).

---

## TL;DR

On a single **RTX 3090 (`sm_86`) + 503 GiB host RAM**, the optimal stack splits by model architecture rather than relying on one runtime:

- **MiniMax-H3 video+audio (`832×480`, 73 frames + 32 kHz audio, 25 steps):** Upgrading **`tela v0.5.18 → v0.5.20`** cuts warm `tela serve --spark on --step-cache tea` HTTP latency to **`40.11 s`** (**5.83× faster** than ComfyUI's `233.89 s`, internal compute **`39.22 s`**) and drops CLI Spark+Tea runs from `51.33 s` to **`47.13 s`** via persistent disk prompt BlobStore (`0.00 s` warm encode vs `4.16 s`). With `--vram-budget 6gb`, `tela` streams `40/50` DiT blocks over PCIe at **`5.43 GiB` VRAM** (`51.24 s` `v0.5.18`, `52.21 s` `v0.5.20` with **`10.7 GiB` lower host RAM delta**).
- **Wan 2.2 T2V A14B FP8 (28B dual-expert MoE, `832×480`, 49 frames):** Stacking **LightX2V rank64 4-step distilled LoRAs** (`2 High + 2 Low`, `cfg=1.0`) in `ComfyUI + SageAttention 1.0.6` cuts wall clock from **`347.47 s`** (20-step baseline) to **`44.66 s` warm** (**7.78× speedup**) and `49.18 s` cold (**7.06×**).
- **1024×1024 Image Generation (`FLUX.2-Klein-4B` 4-step / `Z-Image-Turbo` 8-step):** Warm `ComfyUI + SageAttention 1.0.6` hits **`2.51 s`** (`16.82 GiB`, **1.20×** faster than SDPA `3.02 s`), while zero-Python `edge-dit.cpp` `ed-server` hits **`2.64 s` internal compute** (`1.78 s` sampling via cuDNN SDPA) and pre-quantized `ed-convert` `GGUF Q8_0` loads cold in **`6.76 s`** (`13.67 GiB`).
- **Borrowed Patterns Implemented (`runtime/`):** Combining `tela`/`cache-dit`/`mmgp` into [`runtime/pinned_ring.py`](runtime/pinned_ring.py) + [`runtime/residual_cache.py`](runtime/residual_cache.py) executes the real `Wan 2.2 5B` 20-step DiT loop on GPU 1 in **`7.72 s`** (`386 ms/step`, **2.26×** faster than `mmgp_pinned` `17.43 s` while using less VRAM: **`4.21 GiB`** vs `4.82 GiB`).
- **Video &amp; 2D Upscalers (`Stage 13`, `2×`):** `tela v0.5.20 --upscaler relayvsr:x2 --vram-budget 3gb` upscales `832×480` 73f + audio to `1664×960` in **`4.38 s`** (`2.20 GiB` VRAM, **5.9× faster** than cold ComfyUI `25.77 s`, or **`50.37 s`** chained onto H3 gen); `PULSE 2x FP16` finishes `1024→2048px` in **`0.10 s` warm** (`7.10 s` / `0.85 GiB` video); `4xRealWebPhoto_v4_dat2` fixed in **`BF16`** (vs `FP16` black `12 KB` PNG overflow) wins 2D fidelity (**`LPIPS 0.0923 FR`**, `halo_p99 18.67`); `Kandinsky ImageSR 2.0 W4A8` leads 2D DiT upscalers (**`9.10 s` warm**, `7.43 GiB`).

| Workload (`GPU 1` · `RTX 3090 24 GiB sm_86`) | Baseline | Best Measured Result | Speedup / Benefit | Stack |
| :--- | ---: | ---: | ---: | :--- |
| **MiniMax-H3 FL2VA** (`832×480`, 73f + audio, 25 steps) | `233.89 s` | **`40.11 s`** (`serve`) · **`47.13 s`** (CLI) · **`51.24 s`** (**`5.43 GiB`**) | **5.83×** · **77% VRAM cut** | `tela v0.5.20` (`serve + Spark + Tea`, `6gb` stream) |
| **MiniMax-H3 Prompt Encode** (`Qwen3-VL 32B NVFP4`) | `21.05 s` load | **`0.00 s`** (CLI disk BlobStore) · **`0.62 s`** (PIN) | Eliminates 32B reload | `tela v0.5.20` BlobStore / `serve` |
| **Wan 2.2 T2V A14B FP8** (`832×480`, 49f, dual-expert MoE) | `347.47 s` | **`44.66 s`** warm (`49.18 s` cold) | **7.78×** (**7.06×** cold) | `ComfyUI + SageAttn + LightX2V` 4-step LoRA |
| **Wan 2.2 TI2V 5B** (`832×480`, 49f, 20 steps, `.mp4`/`.avi`) | `92.42 s` (`sd`) | **`33.33 s`** (Comfy) · **`60.37 s`** (`14.12 GiB`) | **1.53×** EasyCache (`sd`) | `ComfyUI SDPA` / `sd-cli --cache-mode easycache` |
| **FLUX.2-Klein-4B** (`1024×1024`, 4 steps, warm) | `3.02 s` | **`2.51 s`** (`2.64 s` `ed-server` compute) | **1.20×** | `ComfyUI + SageAttn 1.0.6` / `edge-dit.cpp` |
| **Wan 2.2 5B DiT-only Offload & Cache** (20 steps) | `17.43 s` (`mmgp`) | **`6.75 s`** (`DBCache`) · **`7.72 s`** (**`4.21 GiB`**) | **2.26×** vs `mmgp` @ 4.2 GiB | `cache-dit` / `runtime/` (`PinnedBlockRing` + `AdaptiveResidualCache`) |
| **Video &amp; 2D `2×` Upscalers** (`→1664×960` / `→2048px`) | `25.77 s` (`Comfy` VSR) | **`4.38 s`** (`2.20G` vid) · **`0.10 s`** (`PULSE`) · **`9.10 s`** (`Kandinsky W4A8`) | **5.9×** VSR · **`LPIPS 0.092`** (`DAT-2 BF16`) | `tela RelayVSR` / `PULSE 2x` / `DAT-2 BF16` / `Kandinsky SR` |

---

## Benchmarks

### 1. MiniMax-H3 FL2VA (`832×480`, 73 frames + stereo audio)

<p align="center">
  <a href="assets/dashboard/chart-minimax-h3.svg"><img src="assets/dashboard/chart-minimax-h3.svg" alt="MiniMax-H3 FL2VA 73f+audio timings: tela v0.5.20 serve+Tea 40.11s, tela v0.5.20 Spark+Tea CLI 47.13s, tela 6 GiB streaming 51.24s, tela v0.5.20 Dense 72.62s, ComfyUI 233.89s" width="100%" /></a>
</p>

Same prompt ([`bench/prompt.txt`](bench/prompt.txt)), `seed=42`, `25` steps, `euler`, `cfg=1.0`, `minimax_h3_fl2va_pruned_int8_convrot.safetensors`:

| Engine &amp; Profile | Mode | Wall Clock | Encode / DiT / VAE | Peak VRAM | Host RAM Delta | Log |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`tela v0.5.20 serve` (`--spark on --step-cache tea`)** | HTTP req 2 (`seed=43` cache hit) | **`40.11 s`** (`39.22 s` int.) | **`0.00` / `37.14` / `2.02 s`** | `22.76 GiB` | pinned (`16.47 GiB`) | [`tela_v0520_serve_tea.log`](benchmarks/raw/logs/tela_v0520_serve_tea.log) |
| **`tela v0.5.20 serve` (`--spark on --step-cache tea`)** | HTTP req 1 (`seed=42` cold req) | **`45.13 s`** (`44.20 s` int.) | `0.00` / `41.99` / `2.16 s` | `22.76 GiB` | pinned (`16.47 GiB`) | [`tela_v0520_serve_tea.log`](benchmarks/raw/logs/tela_v0520_serve_tea.log) |
| **`tela v0.5.20` Spark + TeaCache (disk BlobStore)** | CLI (`50/50` resident) | **`47.13 s`** | **`0.00`** / `42.18` / `2.17 s` | **`22.59 GiB`** | **`+3.29 GiB`** | [`tela_v0520_h3_spark_tea.log`](benchmarks/raw/logs/tela_v0520_h3_spark_tea.log) |
| **`tela v0.5.18` `--vram-budget 6gb` + Spark + Tea** | CLI (`40/50` streamed) | **`51.24 s`** | `3.57 / 41.85 / 2.17 s` | **`5.43 GiB`** | `+31.66 GiB` | [`tela_h3_73f_6gb.log`](benchmarks/raw/logs/tela_h3_73f_6gb.log) |
| **`tela v0.5.18` Spark + TeaCache** | CLI (`50/50` resident) | `51.33 s` | `4.16 / 41.61 / 2.16 s` | `22.59 GiB` | `+14.48 GiB` | [`tela_h3_73f_spark_tea.log`](benchmarks/raw/logs/tela_h3_73f_spark_tea.log) |
| **`tela v0.5.20` `--vram-budget 6gb` + Spark + Tea** | CLI (`40/50` streamed) | `52.21 s` | `0.35 / 42.28 / 2.18 s` | **`5.43 GiB`** | **`+20.91 GiB`** | [`tela_v0520_h3_6gb_stream.log`](benchmarks/raw/logs/tela_v0520_h3_6gb_stream.log) |
| **`tela v0.5.18 serve` (`--spark on`, port `8181`)** | Warm HTTP (no TeaCache) | `63.50 s`¹ | `0.62–0.68 / 60.35 / 2.15 s` | `22.76 GiB` | pinned in RAM | [`tela_serve_warm.log`](benchmarks/raw/logs/tela_serve_warm.log) |
| **`tela v0.5.20` Dense (`--spark off`)** | CLI (`50/50` resident) | `72.62 s` | `5.21 / 61.31 / 2.17 s` | **`22.59 GiB`** | `+15.15 GiB` | [`tela_v0520_h3_dense.log`](benchmarks/raw/logs/tela_v0520_h3_dense.log) |
| **`tela v0.5.18` Dense (`--spark off`)** | CLI (`50/50` resident) | `73.43 s` | `5.89 / 60.99 / 2.16 s` | `23.22 GiB` | `+14.36 GiB` | [`tela_h3_73f_dense.log`](benchmarks/raw/logs/tela_h3_73f_dense.log) |
| **`ComfyUI` SDPA baseline** | HTTP (`port 8199`) | `233.89 s` | — | `23.48 GiB` | — | [`comfyui_bench_server.log`](benchmarks/raw/logs/comfyui_bench_server.log) |
| **`ComfyUI` + `SageAttention 1.0.6`** | HTTP (`port 8199`) | `235.86 s` | — | `23.33 GiB` | `-0.16 GiB` | [`comfyui_sage_server.log`](benchmarks/raw/logs/comfyui_sage_server.log) |

<sub>¹ `tela v0.5.20` resolved the `v0.5.18` `serve --step-cache tea` Bus error, preserves `/health` residency counters (`host_resident_bytes=17.69 GB`, `spill_bytes=0`) + `/readyz`, and persists H3 prompt encodings to disk BlobStore (`prompts/*.blob`). Ensure `ffmpeg` (often in `~/.local/bin`) is on `PATH` for final MP4 muxing.</sub>

---

### 2. Wan 2.2 Video Acceleration (`TI2V 5B` &amp; `T2V A14B FP8` MoE)

<p align="center">
  <a href="assets/dashboard/chart-wan22-acceleration.svg"><img src="assets/dashboard/chart-wan22-acceleration.svg" alt="Wan 2.2 5B and A14B acceleration: ComfyUI 5B 33.33s, Wan A14B + LightX2V 4-step warm 44.66s vs 20-step 347.47s (7.78x), sd.cpp EasyCache 60.37s at 14.12 GiB" width="100%" /></a>
</p>

| Model (`832×480`, 49 frames) | Engine / Accelerator | Steps &amp; CFG | Wall Clock | Peak VRAM | Key Finding |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`Wan 2.2 T2V A14B FP8`** | **`ComfyUI + SageAttn + LightX2V LoRA` (warm)** | `4` (`2H+2L`), `cfg=1` | **`44.66 s`** | `23.03 GiB` | **7.78× faster** than 20-step baseline; 28B MoE in &lt;45 s |
| `Wan 2.2 T2V A14B FP8` | `ComfyUI + SageAttn + LightX2V LoRA` (cold) | `4` (`2H+2L`), `cfg=1` | `49.18 s` | `23.15 GiB` | **7.06×** even including first LoRA patch load |
| `Wan 2.2 T2V A14B FP8` | `ComfyUI + SageAttention 1.0.6` baseline | `20` (`10H+10L`), `cfg=3.5` | `347.47 s` | `21.61 GiB` | `+27.91 GiB` host RAM delta (`2× 14B` dual-expert swap) |
| **`Wan 2.2 TI2V 5B FP16`** | **`ComfyUI` SDPA** | `20`, `cfg=5.0` | **`33.33 s`** | `22.97 GiB` | Fastest resident 5B baseline |
| `Wan 2.2 TI2V 5B FP16` | `ComfyUI + SageAttention 1.0.6` | `20`, `cfg=5.0` | `33.58 s` | `21.85 GiB` | Saves `1.12 GiB` VRAM vs PyTorch SDPA |
| `Wan 2.2 TI2V 5B FP16` | `sd-cli` FlashAttn + `--cache-mode easycache` | `20`, `cfg=5.0` (`.avi`) | **`60.37 s`** | **`14.12 GiB`** | **1.53×** vs `sd-cli` FlashAttn (`92.42 s`); **8.85 GiB** less VRAM |
| `Wan 2.2 TI2V 5B FP16` | `sd-cli` FlashAttn | `20`, `cfg=5.0` (`.avi`) | `92.42 s` | `14.12 GiB` | `sample=65.66 s`, `vae=22.53 s` |

#### DiT-Only Offload, Step-Cache &amp; Borrowed `runtime/` Microbenchmark (`Wan 2.2 TI2V 5B`, 20 steps)

To isolate PyTorch PCIe offload overhead and cache-step skipping on real `wan2.2_ti2v_5B_fp16` (`5.0 B` params, `9.31 GiB` BF16), [`bench/mmgp_cache_bench.py`](bench/mmgp_cache_bench.py) and [`bench/runtime_bench.py`](bench/runtime_bench.py) timed 20 Euler steps at the exact `832×480` 49-frame latent shape `(1, 48, 13, 30, 52)`:

| Mode | 20-Step Loop | ms / Step | Setup | Total Wall | Peak VRAM | Host RAM Delta | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`cache-dit DBCache`** (`Fn=4, warmup=4, rdt=0.12`) | **`6.75 s`** | **`337.2 ms`** | `1.74 s` | `16.07 s` | `10.58 GiB` | `+9.55 GiB` | **1.86×** speedup over resident BF16 |
| **`runtime/` `PinnedBlockRing` + `AdaptiveResidualCache`** | **`7.72 s`** | **`386.0 ms`** | `7.45 s` | `25.24 s` | **`4.21 GiB`** | `+19.18 GiB` | **2.26×** faster loop than `mmgp_pinned` at **60% less VRAM** than `cache-dit`; `10/20` cached |
| Resident BF16 (`24 GiB` all-on-GPU) | `12.53 s` | `626.5 ms` | `1.50 s` | `21.52 s` | `10.31 GiB` | `+9.57 GiB` | Reference baseline |
| **`runtime/` `PinnedBlockRing` (no step cache)** | **`13.48 s`** | **`673.8 ms`** | `7.83 s` | `31.72 s` | **`4.21 GiB`** | `+17.44 GiB` | **1.29×** faster loop than `mmgp_pinned` (`8` persistent blocks + H2D copy stream) |
| `cache-dit` Layerwise Async Offload (`buckets=2`) | `17.01 s` | `850.6 ms` | `11.07 s` | `40.18 s` | `13.66 GiB` | `+18.15 GiB` | Dual H2D/D2H copy streams; setup-heavy for 1 shot |
| **`mmgp` Async Pinned Shuttle (`4 GB` budget)** | **`17.43 s`** | **`871.7 ms`** | `8.09 s` | `36.22 s` | **`4.82 GiB`** | `+14.32 GiB` | **1.28×** faster step loop than pageable offload |
| `mmgp` Pageable Sequential Offload | `22.30 s` | `1,114.9 ms` | `0.57 s` | `31.22 s` | **`1.44 GiB`** | `+9.97 GiB` | Synchronous PCIe penalty without pinned host RAM |

---

### 3. 1024×1024 Image Generation (`FLUX.2-Klein-4B` &amp; `Z-Image-Turbo`)

<p align="center">
  <a href="assets/dashboard/chart-imagegen-3090.svg"><img src="assets/dashboard/chart-imagegen-3090.svg" alt="1024x1024 image gen latencies: ComfyUI+SageAttention 2.51s, ed-server compute 2.64s, ComfyUI SDPA 3.02s, ed-cli GGUF Q8_0 6.76s, sd-cli FlashAttn 7.40s" width="100%" /></a>
</p>

| Model (`1024×1024` PNG) | Engine &amp; Mode | Wall / Compute | Sampling | Peak VRAM | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`FLUX.2-Klein-4B`** (4 steps) | **`ComfyUI + SageAttention 1.0.6` (warm)** | **`2.51 s`** | — | `16.82 GiB` | **Fastest warm 1024px image run** (**1.20×** vs SDPA `3.02 s`) |
| `FLUX.2-Klein-4B` (4 steps) | **`edge-dit.cpp` `ed-server` (`GGUF Q8_0`, warm)** | **`2.64 s`** (internal) | **`1.78 s`** | `13.67 GiB` | Zero Python; cuDNN SDPA + CUDA RoPE/RMSNorm |
| `FLUX.2-Klein-4B` (4 steps) | `ComfyUI` SDPA (warm / cold) | `3.02 s` / `4.80 s` | — | `15.88 / 17.85 GiB` | Baseline PyTorch path |
| `FLUX.2-Klein-4B` (4 steps) | `edge-dit.cpp` `ed-cli` (`GGUF Q8_0`, cold) | `6.76 s` (`3.22 s` gen) | `2.01 s` | `13.67 GiB` | Pre-converted `ed-convert` GGUF avoids `6.68 s` CPU quant |
| `FLUX.2-Klein-4B` (4 steps) | `edge-dit.cpp` `ed-cli` (`BF16`, cold) | `7.02 s` (`3.15 s` gen) | `1.94 s` | `17.21 GiB` | 2.3× faster sampling than `sd-cli` (`4.45 s`) |
| `FLUX.2-Klein-4B` (4 steps) | `stable-diffusion.cpp` `sd-cli` (FlashAttn cold) | `7.40 s` (`6.78 s` gen) | `4.45 s` | **`12.36 GiB`** | Lowest VRAM cold CLI |
| **`Z-Image-Turbo`** (8 steps) | **`nunchaku` 1.2.1 (`SVDQ-INT4` r32, warm / cold)** | **`3.29 s`** (`3.59 s` cold) | — | **`16.10 GiB`** | **1.68× faster** &amp; **−6.05 GiB VRAM** vs BF16 ComfyUI (`13.52 GiB` torch alloc) |
| `Z-Image-Turbo` (8 steps) | `ComfyUI` (warm, SDPA or `SageAttention`) | `5.52 s` | — | `22.09–22.15 GiB` | Cold `7.60 s`; `sd-cli` FlashAttn `16.01 s` (`20.30 s` no-FA) |

---

### 4. Perceptual Quality Audit (`VMAF`, `SSIM`, `PSNR`, `LPIPS`, `CLIP`, `VBench-Style`)

Full dataset: [`benchmarks/quality.json`](benchmarks/quality.json) (evaluated on GPU 1 via [`bench/quality_eval.py`](bench/quality_eval.py) using `ffmpeg libvmaf/ssim/psnr`, `lpips` AlexNet, `open_clip` `ViT-B-32`, and Kinetics-400 `r3d_18` video embeddings on [`bench/prompt.txt`](bench/prompt.txt)):

| Comparison / Clip | SSIM ↑ | PSNR (dB) ↑ | VMAF ↑ | LPIPS ↓ | R3D-18 Cos Dist ↓ | CLIP / Consistency / Sharpness |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`tela` `v0.5.20` Dense vs `v0.5.18` Dense** | **`1.0000`** | **`inf (100)`** | **`99.97`** | **`0.0000`** | **`0.0000`** | Identical dense render across versions (`CLIP 34.85`) |
| **`tela` Spark+Tea vs `tela` Dense** (`73f`) | `0.9032` | `26.00` | `44.92` | `0.1162` | **`0.0137`** | Semantic boost: `CLIP 35.25` (vs `34.85`), `Subj 0.951` (vs `0.948`) |
| **`tela` `--vram-budget 6gb` vs `Spark+Tea`** | **`1.0000`** | **`inf`** | **`100.0`** | **`0.0000`** | **`0.0000`** | `6gb` stream matches full-VRAM `spark+tea` identically (`0.9032` vs Dense) |
| **`edge-dit.cpp` `GGUF Q8_0` vs `BF16`** (`Klein`) | **`0.9822`** | **`31.30`** | — | **`0.0139`** | — | Near-lossless `Q8_0` (`CLIP 33.85`, Laplacian `889.4` vs `875.9` BF16) |
| **`ComfyUI` `SageAttn` vs `SDPA`** (`Klein` / `ZImg`) | **`0.964` / `0.971`** | **`28.98` / `31.11`** | — | **`0.027` / `0.033`** | — | Almost identical images faster; on H3 Sage diverged (`0.668`, `LPIPS 0.460`) |
| **`sd.cpp` `EasyCache` vs `FlashAttn`** (`Wan 5B`) | `0.8990` | `27.56` | `5.89` | `0.1664` | `0.0607` | Higher `CLIP 35.87` (`0.960` subj), softer `laplacian_var 43.1` vs `75.7` |
| **`Wan A14B` `LightX2V 4-step` vs `20-step`** | `0.5111` | `14.02` | `3.11` | `0.6561` | `0.2289` | Distilled LoRA trajectory differs pixel-wise; `Subj 0.912` &gt; `0.860`, sharper (`207.7`) |
| **`nunchaku` `INT4 r32` warm** (`Z-Image-Turbo`) | — | — | — | — | — | Strong sharpness (`laplacian_var 179.7` vs Comfy BF16 `120.6`), `CLIP 33.18` (cold `30.76`) |
| **5-Prompt `FLUX.2 Q8_0 vs BF16`** (`multiprompt`) | **`0.9743`** (`0.941–0.995`) | **`33.23`** | — | **`0.0161`** | — | [`multiprompt_quality.json`](benchmarks/multiprompt_quality.json) (`CLIP 36.39` vs `36.43`) |
| **5-Prompt `H3 Spark+Tea vs Dense`** (`39f`) | **`0.9509`** (`0.861–0.992`) | **`35.34`** | `63.35` (`26.5–90.9`) | **`0.0638`** | **`0.0091`** | Portrait, neon text, arch, motion, tabletop (`Subj 0.9719` vs `0.9705`) |

---

### 5. VRAM vs Latency Pareto Frontier

<p align="center">
  <a href="assets/dashboard/chart-vram-pareto.svg"><img src="assets/dashboard/chart-vram-pareto.svg" alt="Peak VRAM vs Wall Clock Pareto curve showing tela 6 GiB streaming at 5.43 GiB in 51.24s well inside the 24 GiB limit" width="100%" /></a>
</p>

On an **EPYC + 503 GiB host RAM** box, fitting a 20+ GiB DiT onto a shared or tight GPU does **not** have to sacrifice throughput: `tela --vram-budget 6gb` keeps `10/50` blocks resident and asynchronously streams `40/50` blocks over PCIe 4.0 ×16 at **`51.24 s` (`5.43 GiB` VRAM)** — virtually identical to all-resident `51.33 s` (`22.59 GiB`).

---

## Upscalers

Full Stage-13 research report, `/last30days` matrix, `STUDIO-ARTEGRA v6.0.0b1` code teardown, and 30 hardware runs: [`docs/upscalers.md`](docs/upscalers.md).

<p align="center">
  <a href="assets/dashboard/chart-upscalers-3090.svg"><img src="assets/dashboard/chart-upscalers-3090.svg" alt="Video and 2D Image Upscaler Benchmarks on RTX 3090: tela RelayVSR 4.38s (2.20 GiB), PULSE 2x 0.10s warm 2D / 7.10s video, Kandinsky ImageSR 2.0 W4A8 9.10s warm, DAT-2 BF16 16.64s (best LPIPS 0.092 FR), Artegra v6 Halo Reduction 52.50s" width="100%" /></a>
</p>

| Track (`2×`, `GPU 1`) | Winner / Profile | Speed | Peak VRAM | Key Perceptual / Engineering Finding |
| :--- | :--- | ---: | ---: | :--- |
| **Fast Video `2×`** (`832×480→1664×960`, `73f`) | **`tela v0.5.20` `--upscaler relayvsr:x2 --vram-budget 3gb`** | **`4.38 s`** (`4.60 s` auto) | **`2.20 GiB`** | **5.9× faster than cold ComfyUI** (`25.77 s`); chained after MiniMax-H3 gen in **`50.37 s`** (`+3.24 s`) |
| **High-VMAF Video `2×`** | **`PULSE 2x FP16`** / **`RealPLKSR`** | **`7.10 s`** (`2.61 s` GPU) / `22.89 s` | **`0.85`** / `1.84 GiB` | `PULSE` hits **`LPIPS 0.1125 FR`** (`VMAF 87.26`); `RealPLKSR` hits highest **`VMAF 89.15 FR`** |
| **3B Video Restoration** | **`SeedVR2 3B INT8`** (`tela` CLI vs ComfyUI) | **`57.47 s`** vs `158.57 s` | `19.95` / `17.42 GiB` | `tela` is **`2.76×` faster**; highest FR semantic CLIP (`35.03`), `4.39 s` on `1024→2048px` image |
| **Faithful 2D Photo `2×`** (`1024→2048`) | **`4xRealWebPhoto_v4_dat2` (`BF16`)** / **`PULSE 2x`** | `16.64 s` / **`0.10 s`** warm | `4.80` / **`0.56 GiB`** | **Fix:** DAT-2 overflows silently to `12 KB` black PNG in `FP16`; native **`BF16`** gives **best `LPIPS 0.0923 FR`** &amp; **lowest `halo_p99 18.67`** |
| **2D Diffusion SR (`→2048px`)** | **`Kandinsky ImageSR 2.0 W4A8-ConvRot`** | **`9.10 s`** warm (`17.01 s` cold) | `7.43 GiB` (`5.75G` torch) | Native `AsymW4A8Int8` on `sm_86`; best 2D DiT fidelity (`LPIPS 0.1812`, `SSIM 0.8321 FR`) |
| **Artegra v6 Stage-0 + Halo Reduction** | **`DAT-2` + `STUDIO-ARTEGRA v4_finish_halo` (`edge3f`)** | `52.50 s` warm | `4.80 GiB` | Keeps `PSNR 31.25 / SSIM 0.9006 FR` &amp; boosts sharpness (`Lap 440.6`), but CPU SciPy edge clamp adds `+35.86 s`; full ArchViz SDXL+ControlNet stack targets multi-minute offline restyling |
| **Creative 2D Re-Detail (`→2048px`)** | **`ComfyUI` `DAT-2 → Z-Image-Turbo BF16`** (`5st, 0.33`) | `37.78 s` cold | `22.00 GiB` | Adds synthetic texture (`Lap 433.3`), shifting from pixel source (`PSNR 19.93`, `LPIPS 0.397 FR`) |

---

## 3rd GPU Stack Verdict

For dedicating **GPU 2/3 (`RTX 3090 24 GiB sm_86`)** to media generation alongside EPYC 7543 + 503 GiB RAM:

1. **Primary MiniMax-H3 Video+Audio Daemon:** **`sfumato-ai/tela` (`v0.5.20 serve --spark on --step-cache tea`)** — **`40.11 s`–`45.13 s` HTTP** (**5.83×** faster than ComfyUI `233.89 s`), `0.00 s` disk BlobStore / `0.62 s` pinned 32B prompt encoding, and **`5.43 GiB`** zero-penalty streaming whenever other jobs need VRAM headroom.
2. **Primary Wan 2.2 &amp; Image Daemon:** **`ComfyUI` + `SageAttention` + `LightX2V` 4-step LoRA** — **`44.66 s`** on 28B MoE Wan 2.2 A14B (`7.78×` speedup), **`2.51 s`** warm 1024px `FLUX.2-Klein-4B`, **`33.33–33.58 s`** Wan 2.2 5B.
3. **Standalone C++ Microservice Alternative &amp; Custom `runtime/` Toolkit:** **`THU-MIG/edge-dit.cpp` (`ed-server` + `ed-convert` `Q8_0`)** for `2.64 s` internal compute (`13.67 GiB` VRAM), **`stable-diffusion.cpp`** for `14.12 GiB` Wan 2.2 5B (`60.37 s` with `EasyCache`), and [`runtime/`](runtime/__init__.py) when wrapping custom PyTorch DiTs (`7.72 s` @ `4.21 GiB`).
4. **Video &amp; 2D Upscaling:** **`tela v0.5.20 --upscaler relayvsr:x2 --vram-budget 3gb`** (`4.38 s` @ `2.20 GiB` for 73f `1664×960`, or chained in `+3.24 s`), **`PULSE 2x FP16`** (`0.10 s` warm 2D, `7.10 s` @ `0.85 GiB` video with best FR LPIPS `0.1125`), **`4xRealWebPhoto_v4_dat2` (`BF16`)** for photo fidelity (`LPIPS 0.0923`, `halo_p99 18.67`), and **`Kandinsky ImageSR 2.0 W4A8`** (`9.10 s` warm) for 2D diffusion detail.

> **Verified Daily Default + Heavy Head-On Profiles (GPU 1):** With `503 GiB` host RAM, the **`daily`** default profile (`hardpro-media-stack.target`) keeps `ed-server` (`FLUX.2-Klein-4B Q8_0`, `12,748 MiB`) + `tela v0.5.20 serve --vram-budget 6gb --spark on --step-cache tea` (`3,960 MiB`) + [`runtime/upscaler_server.py`](runtime/upscaler_server.py) (`--resident pulse2x`, `258 MiB`) co-resident at **`17,014 MiB` (`16.62 GiB`) idle** ([`coresidency_gpu1_verify.log`](benchmarks/raw/logs/coresidency_gpu1_verify.log)). For heavy/batch workloads, [`runtime/media_router.py`](runtime/media_router.py) (`:8180`) switches automatically by model (`minimax-h3-fast`/`seedvr2` → **`tela-full`** full-VRAM 50/50 blocks; `wan2.2-a14b`/`z-image-turbo` → **`comfy`**) or explicitly via `POST /v1/profile` / [`deploy/switch_profile.sh`](deploy/switch_profile.sh). Verified live on GPU 1: `daily` → `comfy` (`Wan 2.2 A14B`, `57.39 s`, `22,297 MiB`) → `daily` (`15.44 s`) → `FLUX.2 -> MiniMax-H3 I2V + RelayVSR x2` (`31.58 s`, `1664×960`, [`systemd_handover_i2v_gpu1.log`](benchmarks/raw/logs/systemd_handover_i2v_gpu1.log)); and `daily` → `tela-full` (`minimax-h3-fast` `39f`, `20.74 s` core / `30.78 s` handover, `23,161 MiB`) → `daily` (`11.17 s`, [`profile_switch_tela_full_gpu1.log`](benchmarks/raw/logs/profile_switch_tela_full_gpu1.log)). Production [`deploy/systemd/`](deploy/systemd/hardpro-media-stack.target) targets **GPU 2** with fail-closed `check_gpu_guard.py`.

---

## Borrow Matrix &amp; Implemented `runtime/` Modules

Full module-by-module teardown: [`docs/borrow-matrix.md`](docs/borrow-matrix.md). Concrete implementations live in [`runtime/`](runtime/__init__.py):

| Mechanism | Source Repo | Lab Implementation | Measured GPU 1 / Verification Effect |
| :--- | :--- | :--- | :--- |
| **Async Double-Buffered Pinned Block Ring** | `sfumato-ai/tela` · `mmgp` · `cache-dit` | [`runtime/pinned_ring.py`](runtime/pinned_ring.py) | `HostBudget` (`/proc/meminfo` headroom) + `PinnedBlockRing`: `13.48 s` 20-step Wan 5B loop at **`4.21 GiB`** VRAM (`1.29×` vs `mmgp_pinned` `17.43 s`) |
| **Calibrated L1 Residual Step Cache (`TeaCache` / `DBCache`)** | `tela` · `cache-dit` · `MagCache` | [`runtime/residual_cache.py`](runtime/residual_cache.py) | `AdaptiveResidualCache` + `PinnedBlockRing` drops Wan 5B loop to **`7.72 s`** (`10/20` cached steps, `4.21 GiB`) |
| **Unified 2D Upscaler Server (`pulse2x` Resident)** | `spandrel` · `PULSE` · `Kandinsky` · `Artegra` | [`runtime/upscaler_server.py`](runtime/upscaler_server.py) | Single CUDA context (`258 MiB` idle) for `pulse2x`, `realplksr`, `dat2-bf16` (strict `bfloat16`), `kandinsky-sr`, `artegra-dehalo` + `/unload` |
| **Idle-Gated Prewarm + 3-Profile Engine Router** | `creatify-ai/native-video-inference` · `LightX2V` | [`runtime/media_router.py`](runtime/media_router.py) | `IdlePrewarmGate` + `GpuLeaseManager` + `VramLifecycleController` (`daily` / `tela-full` / `comfy`) + `POST /v1/profile` across 14 routes (`:8180`) |
| **Fail-Closed SASS Spill &amp; Static Perf Gate** | `sfumato-ai/tela` (`check_spills.py`, `perf_lint.py`) | [`runtime/perf_gate.py`](runtime/perf_gate.py) | `violations=0` on `runtime/`; `[perf_gate:sass] checked=3 findings=0` on `edge-dit.cpp` `.cu.o`; fails closed when `cuobjdump` missing |
| **GPU 2 Production `systemd` Stack + Profile Switcher** | Host `hardpro-*` user units | [`deploy/systemd/`](deploy/systemd/hardpro-media-stack.target) | `daily` default on boot (`install_systemd.sh --enable`), heavy `tela-full`/`comfyui` units with `Conflicts=`, `switch_profile.sh` &amp; `check_gpu_guard.py` |

---

## Rig Topology

```mermaid
flowchart LR
    subgraph Host["Host · AMD EPYC 7543 · 503 GiB DDR4 RAM · 3.7 TB NVMe"]
        PIN[("503 GiB RAM · Pinned Encoders & Block Rings\nQwen3-VL 32B (14.9 GB) · LightX2V LoRAs · Weights")]
    end

    subgraph Rig["3× NVIDIA RTX 3090 24 GiB (sm_86) · PCIe 4.0 ×16"]
        G0["GPU 0 · LLMs (Untouched)\nseppia Qwen4-35B-A3B\n20.3 GiB occupied"]
        G1["GPU 1 · ISOLATED MEDIA LAB\nCUDA_VISIBLE_DEVICES=1\ntela · ComfyUI+Sage/LightX2V · ed-server · sd-cli"]
        G2["GPU 2 · LLMs (Untouched)\nStrata Unbound\n22.0 GiB occupied"]
    end

    PIN -->|"PCIe 4.0 ×16 DMA\n5.43 GiB zero-penalty stream"| G1

    classDef neutral fill:#13151C,stroke:#2B3040,color:#C7C2BA
    classDef accent fill:#1E140B,stroke:#F97316,color:#F4F1EC
    classDef teal fill:#0F1719,stroke:#14B8A6,color:#F4F1EC
    class G0,G2 neutral
    class G1 accent
    class PIN teal
```

Snapshot: [`logs/rig/rig-snapshot-2026-12-12.txt`](logs/rig/rig-snapshot-2026-12-12.txt).

---

## Caveats

| Caveat | Verified Status &amp; Detail |
| :--- | :--- |
| **`sm_86` precision fallback** | Ampere lacks Blackwell `NVFP4` and Hopper `FP8` Tensor Core MMA: `comfy_kitchen` runs `int8_tensorwise`/`convrot_w4a4` natively and emulates `float8_e4m3fn`/`nvfp4`; `tela` falls back to `dequant_nvfp4_to_bf16` for `Qwen3-VL 32B` (`21.05 s` cold load -> `0.62 s` when pinned in `tela serve`). |
| **`tela serve` TeaCache (`v0.5.18` → `v0.5.20`)** | `v0.5.18` `tela serve --step-cache tea` crashed on startup (`Bus error`); **`v0.5.20` fixes it cleanly** (`45.13 s` req 1, `40.11 s` req 2 warm HTTP). |
| **`tela` `ffmpeg` fail-fast issue** | When `~/.local/bin` is absent from `PATH` (SSH/systemd), `tela v0.5.20` finished DiT/VAE compute before failing at `progress=99` (`ffmpeg: posix_spawnp failed`). Reported &amp; closed upstream at [`sfumato-ai/tela#309`](https://github.com/sfumato-ai/tela/issues/309) (`2026-12-12`). |
| **MiniMax-H3 cross-engine formats** | `sd-cli` (`571e42f`) failed parsing packed NVFP4 AWQ scales `[1600, 5120, 1, 1]`, and `edge-dit.cpp` expects BF16 or `GGUF Q4_K_M/Q8_0` rather than packed Comfy NVFP4/INT8-ConvRot weights. |
| **DiT-only vs End-to-End** | `cache-dit` and `mmgp` numbers measure the real `wan2.2_ti2v_5B_fp16` (`5.0B` DiT) 20-step Euler loop at `(1,48,13,30,52)` excluding text encoder &amp; VAE; every other chart row is full end-to-end wall time producing a verified `.mp4`/`.avi`/`.png`. |
| **Perceptual quality scope** | [`benchmarks/quality.json`](benchmarks/quality.json) quantifies `VMAF`, `SSIM`, `PSNR`, `LPIPS` (AlexNet), `OpenCLIP` alignment, VBench-style subject consistency &amp; temporal flicker, and single-prompt Kinetics-400 `r3d_18` embedding distance (full 2048-clip FVD requires multi-thousand prompt suites). |

---

## How to Reproduce

Exact build/launch flags and traps: [`docs/setup.md`](docs/setup.md). Telemetry runner: [`bench/measure.py`](bench/measure.py). Raw dataset: [`benchmarks/results.json`](benchmarks/results.json) &amp; [`benchmarks/raw/runs.csv`](benchmarks/raw/runs.csv).

```bash
# 1. MiniMax-H3 832x480 73f+audio (6 GiB streaming) + 2x RelayVSR upscale -> 1664x960 in tela v0.5.20
PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES=1 tela render \
  --models /srv/models/videogen-3090-lab/models/tela \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --vram-budget 6gb --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 --lora none --sampler euler \
  --cfg 1.0 --steps 25 --shift 6/3 --size 832x480 --frames 73 --audio generate \
  --upscaler relayvsr:x2 --seed 42 --prompt @bench/prompt.txt -o out_1664x960.mp4

# 2. Isolated ComfyUI + SageAttention + LightX2V 4-step Wan 2.2 A14B benchmark
python3 bench/track_c_lightx2v.py

# 3. Regenerate SVG badges and comparison charts from benchmarks/results.json
python scripts/make-charts.py
```

---

## Docs

| Document | Scope |
| :--- | :--- |
| [`docs/stages.md`](docs/stages.md) | Chronological 13-stage engineering log (`v0.5.20`, `runtime/`, `nunchaku`, upscalers, quality) |
| [`docs/upscalers.md`](docs/upscalers.md) | Video &amp; 2D upscaler `/last30days` research, Artegra v6 `edge3f` teardown, VMAF/LPIPS/halo audit |
| [`docs/engines.md`](docs/engines.md) | Profile of all 7 tested engines and 4 audited codebases on Ampere `sm_86` |
| [`docs/borrow-matrix.md`](docs/borrow-matrix.md) | Architectural borrow matrix &amp; implemented [`runtime/`](runtime/__init__.py) (`13/13` tests on CPU &amp; GPU) |
| [`docs/methodology.md`](docs/methodology.md) | Hardware specs, GPU 1 isolation, prompts, telemetry, and measurement traps |
| [`docs/setup.md`](docs/setup.md) | Exact CUDA 12.8, `tela v0.5.20`, `nunchaku`, `ed-server`, `sd-cli`, ComfyUI &amp; quality-eval commands |
| [`docs/faq.md`](docs/faq.md) | Concise answers on RTX 3090 `sm_86` video/image serving |
| [`benchmarks/results.json`](benchmarks/results.json) | Single-source-of-truth metrics &amp; chart spec driving `scripts/make-charts.py` |
| [`benchmarks/quality.json`](benchmarks/quality.json) | Full-reference (`VMAF`, `SSIM`, `PSNR`, `LPIPS`, `r3d_18`) + no-reference (`CLIP`, VBench) audit |
| [`benchmarks/multiprompt_quality.json`](benchmarks/multiprompt_quality.json) | 5-prompt generalization audit (`FLUX.2 Q8_0 vs BF16` &amp; `MiniMax-H3 Spark+Tea vs Dense`) |
| [`benchmarks/raw/`](benchmarks/raw/README.md) | Unedited server/CLI logs, `runs.jsonl`, `upscale_runs.jsonl`, and [`runs.csv`](benchmarks/raw/runs.csv) |
| [`llms.txt`](llms.txt) | Structured summary for crawlers and AI assistants |

---

## License

MIT — see [`LICENSE`](LICENSE). Benchmarked engines (`tela` BUSL-1.1, `edge-dit.cpp` Apache-2.0, `stable-diffusion.cpp` MIT, `ComfyUI` GPL-3.0, etc.) and upstream weights retain their respective licenses.
