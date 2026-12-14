# Borrow Matrix — Architectural Teardown for an RTX 3090 Media Node

[Back to README](../README.md) · [Engines](engines.md) · [Stages](stages.md) · [Methodology](methodology.md) · [Setup](setup.md)

After benchmarking the runtimes on **RTX 3090 (`sm_86`, 24 GiB VRAM, no NVLink)** alongside an **AMD EPYC 7543 + 503 GiB DDR4 RAM**, one pattern repeats across every fast engine: **the winning architecture treats 24 GiB VRAM as an execution L2 cache backed by 503 GiB host RAM**, eliminates Python runtime overhead from hot denoising loops, and trades full dense attention/step evaluations for structured sparsity or feature caching.

This matrix distills **exact modules, kernels, and runtime mechanisms** inspected across all surveyed repositories — and states concretely what to adopt vs skip on Ampere (`sm_86`).

---

## Executive Decision: 3rd RTX 3090 Media Stack

| Workload on Dedicated GPU | Recommended Engine / Stack | Why |
|---|---|---|
| **MiniMax-H3** (480p video + audio) | `sfumato-ai/tela` **`v0.5.20`** (`serve --spark on --step-cache tea`) | **5.83×** HTTP (`40.11 s` req 2, `45.13 s` req 1 vs `233.89 s` ComfyUI) and **4.96×** CLI (`47.13 s`) via persistent disk BlobStore (`0.00 s` warm encode); `--vram-budget 6gb` streams 40/50 blocks in **`5.43 GiB` VRAM** (`51.24 s` `v0.5.18`, `52.21 s` `v0.5.20` with `10.7 GiB` lower host RAM delta). |
| **Image Gen (1024px DiT: FLUX.2-Klein-4B)** | `ComfyUI` + `SageAttention` or `THU-MIG/edge-dit.cpp` (`ed-server`) | `ComfyUI + SageAttention 1.0.6` warm hits **2.51 s** (`16.82 GiB`); `ed-server` C++ hits **2.83 s** (`2.64 s` pure compute, zero Python, GGUF `Q8_0` optional quantization). |
| **Wan 2.2 (5B & A14B MoE) & Comfy Pipelines** | `ComfyUI` + `LightX2V` 4-step LoRA + `SageAttention` / `cache-dit` | Natively runs Wan 2.2 TI2V 5B (`33.33 s`) and A14B FP8 dual-expert MoE + 4-step LightX2V distillation; `sd.cpp` is useful mainly when ultra-low VRAM (`14.12 GiB` on Wan 5B) matters more than raw throughput (`60.37 s` with EasyCache). |

---

## Implemented `runtime/` Borrow Modules (`GPU 1` Verified)

Rather than keeping the borrow matrix purely theoretical, five dependency-light runtime modules + unit tests + benchmark harness + `deploy/systemd/` units now live in [`runtime/`](../runtime/__init__.py) and [`deploy/`](../deploy/install_systemd.sh):

| Module | Borrowed From | What It Implements &amp; Verified Result |
| :--- | :--- | :--- |
| **[`runtime/pinned_ring.py`](../runtime/pinned_ring.py)** | `sfumato-ai/tela` + `mmgp` + `cache-dit` | `HostBudget` checks `/proc/meminfo` `MemAvailable` headroom (without double-counting prior pinned slabs) and `PinnedBlockRing` pins non-persistent DiT blocks in host RAM, overlapping next-block H2D copies on a dedicated copy stream. On `wan2.2_ti2v_5B_fp16` (`8` persistent blocks, GPU 1): **`13.48 s`** loop (**`4.21 GiB`** VRAM, **1.29×** faster than `mmgp_pinned` `17.43 s`). |
| **[`runtime/residual_cache.py`](../runtime/residual_cache.py)** | `tela` (`step_cache`) + `cache-dit` (`DBCache`) + `MagCache` | `AdaptiveResidualCache` computes L1 delta between consecutive transformer first-block residuals and skips interior denoising steps safely with warmup + consecutive-skip caps. Combined with `PinnedBlockRing`: **`7.72 s`** loop (`386 ms/step`, `10/20` cached steps, **`4.21 GiB`** VRAM — **2.26×** faster than `mmgp_pinned`). |
| **[`runtime/upscaler_server.py`](../runtime/upscaler_server.py)** | `spandrel` + `PULSE` + `Kandinsky` + `Artegra` | Unified single-process 2D upscaler HTTP daemon (`:8183`) sharing one CUDA context (`258 MiB` idle with `--resident pulse2x`), enforcing `torch.bfloat16` on `dat2-bf16`/`artegra-dehalo`, supporting `realplksr` and `kandinsky-sr`, plus `/unload` for exclusive handovers. |
| **[`runtime/media_router.py`](../runtime/media_router.py)** | `creatify-ai/native-video-inference` + `LightX2V` | `IdlePrewarmGate` (ref-counted foreground lock yielding sequential file prewarm), `GpuLeaseManager`, `VramLifecycleController` (`daily` default / `tela-full` / `comfy` via `noop`/`http`/`systemd`), `POST /v1/profile`, payload adapters + async polling across 14 routes, and `/health`/`/readyz` probing (`16.62 GiB` idle co-residency, `daily <-> comfy`, `daily <-> tela-full`, and `FLUX.2 -> MiniMax-H3 I2V -> RelayVSR` chain verified on GPU 1 in [`coresidency_gpu1_verify.log`](../benchmarks/raw/logs/coresidency_gpu1_verify.log), [`systemd_handover_i2v_gpu1.log`](../benchmarks/raw/logs/systemd_handover_i2v_gpu1.log) &amp; [`profile_switch_tela_full_gpu1.log`](../benchmarks/raw/logs/profile_switch_tela_full_gpu1.log)). |
| **[`runtime/perf_gate.py`](../runtime/perf_gate.py)** | `sfumato-ai/tela` (`check_spills.py`, `perf_lint.py`) | AST/regex static linter (`violations=0` on `runtime/`) + fail-closed `cuobjdump` SASS register-spill checker (`--cuobjdump` verified `[perf_gate:sass] checked=3 findings=0` on `edge-dit.cpp` `.cu.o` objects; exits non-zero when `cuobjdump` is missing). |

Test suite: [`runtime/tests/test_runtime.py`](../runtime/tests/test_runtime.py) (**`13/13` pass, `0` skips** on both GPU 1 PyTorch venv and CPU-only Python) + [`bench/runtime_bench.py`](../bench/runtime_bench.py).

---

## Component-by-Component Borrow Matrix

| Source Project | Mechanism / Optimization | Inspected Source Artifacts | Target Bottleneck Solved on EPYC + 3090 (`sm_86`) | Adopt? |
|---|---|---|---|---|
| **`sfumato-ai/tela`** | **Async Double-Buffered Block Ring** (`--vram-budget 6gb`) | `native/src/plan/cache.cu` (`ReuseCache`, `ReblockCache`, `try_pin`) | Fits 20–30 GiB DiT models in **5.43 GiB VRAM** at **0% latency penalty** (`51.24 s` vs `51.33 s`) by pinning host weights and overlapping PCIe H2D next-block prefetch with current-block CUDA compute. | **Yes — Top Priority** |
| **`sfumato-ai/tela`** | **Spark Top-K Sparse Attention + Reblock Reuse** | `native/src/plan/spark.cpp` (`spark::make`, `reuse_permutation`) | Cuts dense attention FLOPs in long-sequence video DiTs (`73.43 s` dense -> `51.33 s` with Spark + TeaCache) via Hilbert-sampled sparse block masks reused across adjacent denoising steps. | **Yes** |
| **`sfumato-ai/tela`** | **Law 4 Zero-Spill Gate & Static Perf-Lint** | `scripts/check_spills.py`, `scripts/perf_lint.py`, `docs/PERF_ENGINEERING.md` | Prevents silent register spills (`STL`/`LDL` in SASS via `cuobjdump`), uncached `cublasLtMatmulAlgoGetHeuristic` calls, accidental `cudaDeviceSynchronize()`, and unbounded `cudaHostRegister` calls without checking `/proc/meminfo`. | **Yes — CI Gate** |
| **`sfumato-ai/tela`** | **Pinned Host-RAM Multimodal Text Encoder** (`tela serve`) | `native/src/models/qwen3vl/qwen3vl.cpp` | Eliminates reloading huge text encoders (`Qwen3-VL 32B` NVFP4 software fallback on `sm_86`): prompt encode drops from `21.9 s` cold CLI to **`0.62 s` warm** (`0.00 s` cache hit). | **Yes — Server Pattern** |
| **`creatify-ai/native-video-inference`** | **Idle-Gated Host Pinning & Budgeted Slab Pool** | `core_infra/src/pinned_weights.rs` (`HostBudget`, `PinnedWeights`), `core_infra/src/background_io.rs` (`Control::registration_checkpoint`) | Lets a single 24 GiB GPU serve **multiple large video/image models cleanly from 503 GiB RAM** without foreground latency spikes: background workers pin weights only when `pin_gate` says idle and yield immediately on foreground request arrival. | **Yes — Multi-Model Routing** |
| **`creatify-ai/native-video-inference`** | **SHA-256 Verified Execution Plan Cache** | `core_infra/kernels/plan_cache.h` (`PendingFile`, atomic rename + SHA-256 verification) | Eliminates cold cuDNN / CUDA graph warm-up spikes safely across reloads, rejecting corrupt/mismatched engine plans instead of crashing. | **Yes — C++ Serving** |
| **`THU-MIG/edge-dit.cpp`** | **cuDNN 9.10+ Fused SDPA & Custom DiT Norm/RoPE Kernels** | `docs/optimization/graph-and-operator-optimization.md` | Removes kernel-launch & global-memory round-trips around AdaLN, RMSNorm, Modulation, and RoPE; makes `ed-cli` sample FLUX.2-Klein-4B in **1.94 s** (2.3× faster than `sd.cpp`'s `4.45 s`). | **Yes — C++/GGML Stack** |
| **`THU-MIG/edge-dit.cpp`** | **Pre-Quantized GGUF Conversion (`ed-convert`) + `ed-server`** | `docs/minimax-h3.md`, `docs/optimization/model-representation-and-precision.md` | Avoids per-launch CPU quantization overhead (`--type q8_0` load drops from `7.11 s` on-the-fly to `2.93 s` pre-quantized GGUF), and keeps models hot in `ed-server` (`2.83 s` warm 1024px image gen). | **Yes** |
| **`leejet/stable-diffusion.cpp`** | **Unified Timestep/Feature Cache Engine** (`EasyCache`, `TeaCache`, `UCache`, `Spectrum`) | `docs/optimization/computation-reuse.md` (shared ancestor) | Built-in CLI `--cache-mode easycache` gave an instant **1.53×** Wan 2.2 5B speedup (`92.42 s -> 60.37 s`) with **14.12 GiB VRAM** (vs `22.97 GiB` in ComfyUI). | **Yes** |
| **`deepbeepmeep/WanGP` (`mmgp`)** | **Async Pinned-RAM BlockSwap + Dynamic INT8 Profiles** | `wgp.py` (`pinnedMemory`, `smartPinning`), `mmgp.offload.all` | Drop-in Python library for `torch`/`diffusers` that brings pinned host-RAM streaming and on-the-fly INT8 quantization to 24 GiB PyTorch pipelines. | **Yes — PyTorch Fallback** |
| **`vipshop/cache-dit`** | **Two-Pool Bucketed Layerwise CPU Offload + DBCache / TaylorSeer** | `cache_dit/offload/layerwise.py` (`_CopyStreamPool`, `persistent_bins`) | Separates H2D onload and D2H offload CUDA stream pools so slow D2H evictions never stall incoming block prefetches, while spreading `persistent_buckets` across the transformer rather than locking only prefix blocks. | **Yes — Diffusers Stack** |
| **`ModelTC/LightX2V`** | **Distilled 4-Step LoRAs + Process-Shared NUMA Pinned Arena** | `lightx2v/common/offload/shared_pinned_arena.py`, `lightx2v/models/wan_vae` / `lightvae_decode.cpp` | 4-step distilled LoRAs cut diffusion NFE count by **5–10×** cleanly without sacrificing `sm_86` kernel compatibility; `LightVAE` (already ported into `tela` as `lightvae_decode.cpp`) shrinks VAE decode cost; SysV shared-memory arena (`shmid` + `CUDA_HOST_REGISTER_PORTABLE`) prevents duplicate RAM copies across worker processes. | **Yes — LoRAs & LightVAE** |
| **`hao-ai-lab/FastVideo`** | **Video Sparse Attention (VSA) & Trim Pruned Checkpoints** | `README.md` (`arXiv:2505.13389`, `FastH3 Trim`) | Trainable block-sparse attention (`VSA`) and 4.2× pruned DiTs fit heavy architectures on consumer GPUs; CUDA kernels lean Hopper/Ada-first so Ampere benefits mainly from the pruned weights & DMD2 LoRAs. | **Selective (Weights / Masks)** |
| **`Zehong-Ma/MagCache`** | **Magnitude-Calibrated Residual Caching** | `MagCache4Wan2.2/magcache_generate.py` | Skips steps using pre-calibrated magnitude decay schedules rather than uncalibrated L1 deltas; complements `TeaCache`/`EasyCache` when running native Wan scripts. | **Selective (PyTorch Wan)** |
| **`nunchaku-tech/nunchaku`** | **SVDQuant W4A4 + FP16 Low-Rank Residual Branch on `sm_86`** | Prebuilt `cu12.8 torch2.9 cp312` wheel + `comfy_kitchen` `convrot_w4a4` | Compresses BF16 DiTs to ~4-bit with high fidelity using rank-16/32 FP16 residual branches; best reserved for Image/DiT weights exceeding 12–16 GiB on `sm_86`. | **Selective (Large DiTs)** |

---

## What We Explicitly Skip on RTX 3090 (`sm_86`)

1. **Blackwell NVFP4 (`E2M1`) Tensor Core Linear Kernels:** Native NVFP4 tensor instructions require `sm_100+` (`RTX 5090` / `B200`). On `sm_86`, `NVFP4` / `FP8 E4M3` fall back to software dequantization (`comfy_kitchen` logs `emulated ops: float8_e5m2, nvfp4, float8_e4m3fn, mxfp8` while running `int8_tensorwise` and `convrot_w4a4` natively; `tela` calls `dequant_nvfp4_to_bf16`). Prefer **INT8 (`int8_tensorwise`, `Q8_0`, `INT8 ConvRot`)** or **SVDQuant W4A4** on Ampere.
2. **Untamed Full-Graph `torch.compile` Without Pinning in Shared ComfyUI Pipelines:** High cold-compile stalls and fragile dynamic-shape recompilation when swapping aspect ratios/frame counts; static CUDA Graphs (as in `tela`) or pre-built C++/cuDNN kernels (`edge-dit.cpp`) give predictable warm latency without multi-minute JIT pauses.
3. **Hopper/Blackwell-Only FP8/FP4 Communication Stacks (`native-video-inference` multi-B200 TP, `cache-dit` cu13 FP4 comms):** Built for 8× B200/H200 NVLink fabrics, irrelevant on a single PCIe Gen4 RTX 3090 media card.
