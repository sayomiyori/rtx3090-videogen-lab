# Methodology & Test Rig

[Back to README](../README.md) · [Stages](stages.md) · [Engines](engines.md) · [Borrow Matrix](borrow-matrix.md) · [Setup](setup.md)

Every benchmark number in this repository was measured on the real host (`hardpro-llm`), strictly isolated to **GPU 1**, and verified from persisted output artifacts and telemetry logs.

---

## Hardware & Environment

Snapshot captured on the test host prior to runs: [`logs/rig/rig-snapshot-2026-12-12.txt`](../logs/rig/rig-snapshot-2026-12-12.txt).

| Component | Specification |
|---|---|
| **Test GPU (Isolated)** | **GPU 1** — NVIDIA GeForce RTX 3090, **24 GiB VRAM**, Ampere (`sm_86`), 350 W TDP stock, no overclock, PCIe Bus `00000000:82:00.0`, Persistence Mode Enabled |
| **Sibling GPUs (Untouched)** | **GPU 0** & **GPU 2** — RTX 3090 24 GiB (production inference services left undisturbed; all lab processes pinned via `CUDA_VISIBLE_DEVICES=1`) |
| **CPU** | AMD EPYC 7543 (32 cores / 64 threads, Milan, 256 MiB L3, NUMA node 0) |
| **System RAM** | **503 GiB** usable DDR4 (`428 GiB` available, `HugePages_Total=0`) |
| **Storage** | `/dev/nvme1n1p1` NVMe (`3.7 TB`, `3.0 TB` free at `/srv/models`) + `/dev/nvme0n1p2` NVMe (`915 GiB`) |
| **OS / Kernel** | Ubuntu 24.04.5 LTS, Linux `6.8.0-151-generic`, GCC `13.3.0`, CMake `3.28.3` |
| **Driver / CUDA** | NVIDIA Driver **`580.196.07`**, CUDA Runtime `13.0`, NVCC toolkit `12.8.93` (+ merged headers/libs `cublasLt` & `nvrtc` for native C++ builds) |

---

## GPU 1 Isolation & Fairness Protocol

1. **Strict device affinity:** Every CLI runner and HTTP daemon executes inside `CUDA_VISIBLE_DEVICES=1`. Pre-flight check in [`bench/measure.py`](../bench/measure.py) aborts cleanly (`exit 3`) if GPU 1 already holds `> 1,500 MiB` VRAM before a run starts.
2. **Same standardized prompt (`bench/prompt.txt`) & seed (`42` / `43` warm):**
   ```text
   A cinematic slow-motion tracking shot of a red sports car drifting through rain-soaked neon Tokyo streets at night, wet asphalt reflections, volumetric fog, 35mm film grain
   ```
3. **Standardized workloads:**
   - **MiniMax-H3 FL2VA:** `832×480`, `73` frames (`3.04 s` at `24 fps`), `25` steps, `euler` / `simple`, `cfg=1.0`, `shift 6/3`, stereo audio (`--audio generate` / `VAEDecodeAudio`), `seed=42`.
   - **Wan 2.2 TI2V 5B:** `832×480`, `49` frames (`2.04 s` at `24 fps`), `20` steps, `euler` / `simple`, `cfg=5.0`, `seed=42`.
   - **Wan 2.2 T2V A14B FP8 (MoE Dual-Expert):** `832×480`, `49` frames, High-Noise + Low-Noise split; baseline `20` steps (`10 High + 10 Low`, `cfg=3.5`) vs LightX2V rank64 4-step distilled LoRA (`2 High + 2 Low`, `cfg=1.0`).
   - **Z-Image-Turbo:** `1024×1024`, `8` steps, `euler` / `simple`, `cfg=1.0`.
   - **FLUX.2-Klein-4B:** `1024×1024`, `4` steps, `euler` / `simple`, `cfg=1.0`.

---

## Telemetry Collection & Verification

- **CLI / Subprocess runs (`bench/measure.py`):** Polls `nvidia-smi -i 1` and `/proc/meminfo` (`MemAvailable`) every `0.5 s` on a background thread while capturing `wall_s`, `peak_vram_mib` / `peak_vram_gib`, `host_ram_delta_gib`, `avg_power_w`, `avg_gpu_util_pct`, and `max_temp_c`.
- **Artifact validation:**
  - `.mp4` / `.avi` / `.mov`: Verified via `ffprobe` for non-zero video stream, resolution (`width×height`), frame count (`nb_frames`), audio stream presence where applicable, and non-trivial file size.
  - `.png`: Verified via PNG magic header (`\x89PNG\r\n\x1a\n`) + `IHDR` dimensions (`1024×1024`).
- **Warm HTTP daemon runs (`tela serve`, `ed-server`, `ComfyUI`):** Startup time (`wait_ready` polling `/readyz`, `/ed/v1/health`, or `/system_stats`) is tracked separately from cold vs warm HTTP request wall times so encoder pinning and weight residency gains stay transparent.

---

## Measurement Traps Discovered on `sm_86`

| Trap | Observed Symptom | Mitigation Applied |
|---|---|---|
| **`tela` default `.safetensors` VAE filename lookup** | Exiting code 1 even without `--quant vae-video-dec` when `minimax_h3_video_vae_int8_convrot.safetensors` is absent | Fetched the 2.62 GiB `int8_convrot` VAE decoder into the lab weights dir without mutating shared `/srv/models/weights/` |
| **`tela serve` `/health` vs `/readyz`** | `/health` returned HTTP 200 while weights were still loading, causing `/v1/videos` to return HTTP 503 | Polled `/readyz` (`7.67 s` warm boot) before firing warm request waves |
| **`tela serve --step-cache tea` Bus error (`v0.5.18`)** | Passing `--step-cache tea` to `tela serve` triggered `Bus error (core dumped)` in v0.5.18 CLI parser/init | Benchmarked TeaCache + Spark cleanly in `tela render` (`51.33 s`), and ran `tela serve` with `--spark on` (`63.50 s` warm) |
| **`ed-server` HTTP API prefix** | `POST /v1/images/generations` returned HTTP 404 | Used `edge-dit.cpp`'s native `/ed/v1/images/generations` and `/ed/v1/health` routes |
| **`sd-cli` missing `SD_FFMPEG` MUX** | Exiting code 1 at final mux stage (`video output format 'mp4' requires FFmpeg`) after 92 s of valid denoising | Exported `.avi` output (`-o ...avi`), validated via `ffprobe` |
| **NVFP4 / FP8 fallback on Ampere `sm_86`** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` triggers software dequant on `sm_86` (`21.9 s` cold encode) or scale rejection in `sd-cli` | Pinned text encoder in RAM via `tela serve` (**35× encode speedup** to `0.62 s`), and prioritized `INT8` / `Q8_0` / `ConvRot` weights over `NVFP4` on Ampere |
