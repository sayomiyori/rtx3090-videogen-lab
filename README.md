<div align="center">

<img src="assets/hero-banner.svg" alt="rtx3090-videogen-lab — Video & Image Generation Benchmarks on RTX 3090 sm_86" width="100%" />

<p>
  <strong>English</strong> ·
  <a href="README.ru.md">Русский</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="docs/borrow-matrix.md">Borrow Matrix</a> ·
  <a href="docs/stages.md">8-Stage Log</a> ·
  <a href="docs/engines.md">Engines</a> ·
  <a href="docs/setup.md">Setup</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/sayomiyori/qwen4-35b-a3b-lab">qwen4-35b-a3b-lab</a>
</p>

<p>
  <a href="assets/dashboard/badge-minimax-speedup.svg"><img src="assets/dashboard/badge-minimax-speedup.svg" alt="4.56x faster MiniMax-H3 on tela vs ComfyUI (51.33s vs 233.89s)" width="32%" /></a>
  <a href="assets/dashboard/badge-vram-streaming.svg"><img src="assets/dashboard/badge-vram-streaming.svg" alt="5.43 GiB peak VRAM streaming on tela with zero speed penalty (51.24s)" width="32%" /></a>
  <a href="assets/dashboard/badge-wan22-speed.svg"><img src="assets/dashboard/badge-wan22-speed.svg" alt="7.78x Wan 2.2 A14B speedup using LightX2V 4-step LoRA (44.66s vs 347.47s)" width="32%" /></a>
</p>

<p>
  <a href="assets/dashboard/badge-imagegen-warm.svg"><img src="assets/dashboard/badge-imagegen-warm.svg" alt="2.51s warm 1024x1024 FLUX.2-Klein-4B PNG on ComfyUI+SageAttention (2.64s ed-server compute)" width="32%" /></a>
  <a href="assets/dashboard/badge-warm-encode.svg"><img src="assets/dashboard/badge-warm-encode.svg" alt="0.62s warm 32B prompt encode in tela serve (21.05s cold NVFP4 fallback)" width="32%" /></a>
  <a href="assets/dashboard/badge-engines-tested.svg"><img src="assets/dashboard/badge-engines-tested.svg" alt="35 measured GPU 1 runs across 6 engines and 10 audited repositories" width="32%" /></a>
</p>

<p>
  <a href="#tldr">TL;DR</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#3rd-gpu-stack-verdict">3rd GPU Stack</a> ·
  <a href="#borrow-matrix">What to Borrow</a> ·
  <a href="#rig-topology">Rig Topology</a> ·
  <a href="#caveats">Caveats</a> ·
  <a href="#how-to-reproduce">Reproduce</a> ·
  <a href="#docs">Docs</a>
</p>

</div>

---

Hardware-verified benchmarking of open video and image generation runtimes on an **NVIDIA RTX 3090 (24 GiB VRAM, `sm_86`)** backed by an **AMD EPYC 7543** and **503 GiB DDR4 RAM** — built specifically to pick the optimal serving stack for the dedicated 3rd GPU of the [`qwen4-35b-a3b-lab`](https://github.com/sayomiyori/qwen4-35b-a3b-lab) server (`GPU 0` &amp; `GPU 2` left untouched via `CUDA_VISIBLE_DEVICES=1`).

Six runtimes were measured end-to-end on GPU 1 (`tela`, `ComfyUI`, `edge-dit.cpp`, `stable-diffusion.cpp`, `cache-dit`, `mmgp`), plus four companion repositories audited at the code level (`creatify-ai/native-video-inference`, `LightX2V`, `FastVideo`, `MagCache`, plus `nunchaku` wheel check). Every launch script, stdlib telemetry runner ([`bench/measure.py`](bench/measure.py)), raw log, and PyAV/PNG validation stays in the repository.

Every number below was measured on GPU 1. Unsupported checkpoints and gaps — `stable-diffusion.cpp` rejecting NVFP4 AWQ text-encoder scales (`[1600, 5120, 1, 1]`), `tela serve v0.5.18` crashing with `--step-cache tea`, `edge-dit.cpp` requiring non-packed MiniMax-H3/Wan 2.1 weights, and Ampere (`sm_86`) emulating FP8/NVFP4 ops — are documented explicitly under [`#caveats`](#caveats).

---

## TL;DR

On a single **RTX 3090 (`sm_86`) + 503 GiB host RAM**, the optimal stack splits by model architecture rather than relying on one runtime:

- **MiniMax-H3 video+audio (`832×480`, 73 frames + 32 kHz audio, 25 steps):** **`tela v0.5.18`** hits **`51.33 s`** with `--spark on` + `--step-cache tea` (**4.56× faster** than ComfyUI's `233.89 s`). With `--vram-budget 6gb`, `tela` streams `40/50` DiT blocks over PCIe at **zero speed loss (`51.24 s`)** while cutting peak VRAM from `23.22 GiB` down to **`5.43 GiB`**. Running warm `tela serve` pins `Qwen3-VL 32B` in EPYC host RAM, cutting prompt encode from `21.05 s` cold fallback load to **`0.62–0.68 s`** (`0.00 s` cache hit).
- **Wan 2.2 T2V A14B FP8 (28B dual-expert MoE, `832×480`, 49 frames):** Stacking **LightX2V rank64 4-step distilled LoRAs** (`2 High + 2 Low`, `cfg=1.0`) in `ComfyUI + SageAttention 1.0.6` cuts wall clock from **`347.47 s`** (20-step baseline) to **`44.66 s` warm** (**7.78× speedup**) and `49.18 s` cold (**7.06×**).
- **1024×1024 Image Generation (`FLUX.2-Klein-4B` 4-step / `Z-Image-Turbo` 8-step):** Warm `ComfyUI + SageAttention 1.0.6` hits **`2.51 s`** (`16.82 GiB`, **1.20×** faster than SDPA `3.02 s`), while zero-Python `edge-dit.cpp` `ed-server` hits **`2.64 s` internal compute** (`1.78 s` sampling via cuDNN SDPA) and pre-quantized `ed-convert` `GGUF Q8_0` loads cold in **`6.76 s`** (`13.67 GiB`).

| Workload (`GPU 1` · `RTX 3090 24 GiB sm_86`) | Baseline | Best Measured Result | Speedup / Benefit | Stack |
| :--- | ---: | ---: | ---: | :--- |
| **MiniMax-H3 FL2VA** (`832×480`, 73f + audio, 25 steps) | `233.89 s` | **`51.33 s`** (res.) · **`51.24 s`** (**`5.43 GiB`**) | **4.56×** · **77% VRAM cut** | `tela v0.5.18` (`Spark + TeaCache`, `--vram-budget 6gb`) |
| **MiniMax-H3 Prompt Encode** (`Qwen3-VL 32B NVFP4`) | `21.05 s` load | **`0.62 s`** (`0.00 s` cache hit) | **34×** vs cold NVFP4 | `tela serve --spark on` (pinned EPYC RAM) |
| **Wan 2.2 T2V A14B FP8** (`832×480`, 49f, dual-expert MoE) | `347.47 s` | **`44.66 s`** warm (`49.18 s` cold) | **7.78×** (**7.06×** cold) | `ComfyUI + SageAttn + LightX2V` 4-step LoRA |
| **Wan 2.2 TI2V 5B** (`832×480`, 49f, 20 steps, `.mp4`/`.avi`) | `92.42 s` (`sd`) | **`33.33 s`** (Comfy) · **`60.37 s`** (`14.12 GiB`) | **1.53×** EasyCache (`sd`) | `ComfyUI SDPA` / `sd-cli --cache-mode easycache` |
| **FLUX.2-Klein-4B** (`1024×1024`, 4 steps, warm) | `3.02 s` | **`2.51 s`** (`2.64 s` `ed-server` compute) | **1.20×** | `ComfyUI + SageAttn 1.0.6` / `edge-dit.cpp` |
| **Wan 2.2 5B DiT-only Offload & Cache** (20 steps) | `12.53 s` (`10.3 GiB`) | **`6.75 s`** (`DBCache`) · **`17.43 s`** (**`4.82 GiB`**) | **1.86×** · **1.28×** vs pageable | `cache-dit 1.5.9` / `mmgp 3.8.2` (`pinnedMemory=True`) |

---

## Benchmarks

### 1. MiniMax-H3 FL2VA (`832×480`, 73 frames + stereo audio)

<p align="center">
  <a href="assets/dashboard/chart-minimax-h3.svg"><img src="assets/dashboard/chart-minimax-h3.svg" alt="MiniMax-H3 FL2VA 73f+audio timings: tela 6 GiB streaming 51.24s, tela Spark+TeaCache 51.33s, tela serve 63.50s, tela Dense 73.43s, ComfyUI 233.89s" width="100%" /></a>
</p>

Same prompt ([`bench/prompt.txt`](bench/prompt.txt)), `seed=42`, `25` steps, `euler`, `cfg=1.0`, `minimax_h3_fl2va_pruned_int8_convrot.safetensors`:

| Engine & Profile | Mode | Wall Clock | Encode / DiT / VAE | Peak VRAM | Host RAM Delta | Log |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`tela` `--vram-budget 6gb` + Spark + TeaCache** | CLI (`40/50` streamed) | **`51.24 s`** | `3.57 / 41.85 / 2.17 s` | **`5.43 GiB`** | `+31.66 GiB` | [`tela_h3_73f_6gb.log`](benchmarks/raw/logs/tela_h3_73f_6gb.log) |
| **`tela` Spark + TeaCache** (`topk=0.15`, `thresh=0.30`) | CLI (`50/50` resident) | **`51.33 s`** | `4.16 / 41.61 / 2.16 s` | `22.59 GiB` | `+14.48 GiB` | [`tela_h3_73f_spark_tea.log`](benchmarks/raw/logs/tela_h3_73f_spark_tea.log) |
| **`tela serve` (`--spark on`, port `8181`)** | Warm HTTP (`/v1/videos`) | `63.50 s`¹ | **`0.62–0.68 s`** / `60.35 / 2.15 s` | `22.76 GiB` | pinned in RAM | [`tela_serve_warm.log`](benchmarks/raw/logs/tela_serve_warm.log) |
| **`tela` Dense** (`--spark off`) | CLI (`50/50` resident) | `73.43 s` | `5.89 / 60.99 / 2.16 s` | `23.22 GiB` | `+14.36 GiB` | [`tela_h3_73f_dense.log`](benchmarks/raw/logs/tela_h3_73f_dense.log) |
| **`ComfyUI` SDPA baseline** | HTTP (`port 8199`) | `233.89 s` | — | `23.48 GiB` | — | [`comfyui_bench_server.log`](benchmarks/raw/logs/comfyui_bench_server.log) |
| **`ComfyUI` + `SageAttention 1.0.6`** | HTTP (`port 8199`) | `235.86 s` | — | `23.33 GiB` | `-0.16 GiB` | [`comfyui_sage_server.log`](benchmarks/raw/logs/comfyui_sage_server.log) |

<sub>¹ Internal pipeline runtime reported by `[tela:perf]` across consecutive `/v1/videos` requests: `63.50 s` (`enc=0.68 s`), `63.70 s` (`enc=0.00 s` cache hit), `64.71 s` (`enc=0.62 s`). Boot time on `/readyz`: `7.67 s`.</sub>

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

#### DiT-Only Offload &amp; Step-Cache Microbenchmark (`Wan 2.2 TI2V 5B`, 20 steps)

To isolate PyTorch PCIe offload overhead and cache-step skipping on real `wan2.2_ti2v_5B_fp16` (`5.0 B` params, `9.31 GiB` BF16), [`bench/mmgp_cache_bench.py`](bench/mmgp_cache_bench.py) timed 20 Euler steps at the exact `832×480` 49-frame latent shape `(1, 48, 13, 30, 52)`:

| Mode (`bench/mmgp_cache_bench.py`) | 20-Step Loop | ms / Step | Setup | Total Wall | Peak VRAM | Host RAM Delta | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`cache-dit DBCache`** (`Fn=4, warmup=4, rdt=0.12`) | **`6.75 s`** | **`337.2 ms`** | `1.74 s` | `16.07 s` | `10.58 GiB` | `+9.55 GiB` | **1.86×** speedup over resident BF16 |
| Resident BF16 (`24 GiB` all-on-GPU) | `12.53 s` | `626.5 ms` | `1.50 s` | `21.52 s` | `10.31 GiB` | `+9.57 GiB` | Reference baseline |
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
| **`Z-Image-Turbo`** (8 steps) | `ComfyUI` (warm, SDPA or `SageAttention`) | **`5.52 s`** | — | `22.09–22.15 GiB` | Cold `7.60 s`; `sd-cli` FlashAttn `16.01 s` (`20.30 s` no-FA) |

---

### 4. VRAM vs Latency Pareto Frontier

<p align="center">
  <a href="assets/dashboard/chart-vram-pareto.svg"><img src="assets/dashboard/chart-vram-pareto.svg" alt="Peak VRAM vs Wall Clock Pareto curve showing tela 6 GiB streaming at 5.43 GiB in 51.24s well inside the 24 GiB limit" width="100%" /></a>
</p>

On an **EPYC + 503 GiB host RAM** box, fitting a 20+ GiB DiT onto a shared or tight GPU does **not** have to sacrifice throughput: `tela --vram-budget 6gb` keeps `10/50` blocks resident and asynchronously streams `40/50` blocks over PCIe 4.0 ×16 at **`51.24 s` (`5.43 GiB` VRAM)** — virtually identical to all-resident `51.33 s` (`22.59 GiB`).

---

## 3rd GPU Stack Verdict

For dedicating **GPU 2/3 (`RTX 3090 24 GiB sm_86`)** to media generation alongside EPYC 7543 + 503 GiB RAM:

1. **Primary MiniMax-H3 Video+Audio Daemon:** **`sfumato-ai/tela` (`serve`, `--spark on`, pinned host RAM)** — **3.19×–4.56×** faster than ComfyUI (`51–63 s` vs `233.9 s`), **`0.62 s`** warm 32B prompt encoding, and **`5.43 GiB`** zero-penalty streaming whenever other jobs need VRAM headroom.
2. **Primary Wan 2.2 &amp; Image Daemon:** **`ComfyUI` + `SageAttention` + `LightX2V` 4-step LoRA** — **`44.66 s`** on 28B MoE Wan 2.2 A14B (`7.78×` speedup), **`2.51 s`** warm 1024px `FLUX.2-Klein-4B`, **`33.33–33.58 s`** Wan 2.2 5B.
3. **Standalone C++ Microservice Alternative (1024px Image / Low-VRAM Wan 5B):** **`THU-MIG/edge-dit.cpp` (`ed-server` + `ed-convert` `Q8_0`)** for `2.64 s` internal compute (`13.67 GiB` VRAM, zero Python), and **`stable-diffusion.cpp`** when `14.12 GiB` peak VRAM on Wan 2.2 5B matters most (`60.37 s` with `--cache-mode easycache`).

---

## Borrow Matrix — What to Adopt From Each Repo

Full module-by-module teardown: [`docs/borrow-matrix.md`](docs/borrow-matrix.md).

| Mechanism | Source Repo | Concrete Artifact Inspected | Why It Fits RTX 3090 + 503 GiB RAM |
| :--- | :--- | :--- | :--- |
| **Async Double-Buffered Block Ring** | `sfumato-ai/tela` | `native/src/plan/cache.cu` | Overlaps PCIe H2D prefetch with DiT compute (`5.43 GiB` VRAM, `0%` speed loss) |
| **Spark Sparse Attention + Reblock Reuse** | `sfumato-ai/tela` | `native/src/plan/spark.cpp` | Cuts long-sequence video DiT compute while reusing Hilbert masks across steps |
| **Zero-Spill SASS Gate &amp; Perf Lint** | `sfumato-ai/tela` | `scripts/check_spills.py`, `scripts/perf_lint.py` | Catches register spills (`STL`/`LDL`) and unguarded host pinning in CI |
| **Idle-Gated Pinned Weight Pool** | `creatify-ai/native-video-inference` | `core_infra/src/pinned_weights.rs`, `background_io.rs` | Pre-pins inactive models in 503 GiB RAM while yielding immediately on foreground work |
| **SHA-256 Execution Plan Cache** | `creatify-ai/native-video-inference` | `core_infra/kernels/plan_cache.h` | Persists validated cuDNN execution plans safely across server restarts |
| **cuDNN Fused SDPA &amp; DiT Operators** | `THU-MIG/edge-dit.cpp` | `docs/optimization/graph-and-operator-optimization.md` | Fused AdaLN/RoPE/Modulation yields `1.78–1.94 s` FLUX.2 sampling (`ed-convert` avoids cold CPU quant) |
| **Dual-Pool Bucketed Layerwise Offload &amp; `DBCache`** | `vipshop/cache-dit` | `cache_dit/offload/layerwise.py`, `DBCacheConfig` | Decouples H2D/D2H copy streams; **`1.86×`** DiT speedup (`6.75 s` vs `12.53 s`) |
| **4-Step DMD LoRAs &amp; NUMA Pinned Arena** | `ModelTC/LightX2V` | `lightx2v/common/offload/shared_pinned_arena.py`, LoRAs | **`7.78×`** Wan 2.2 A14B speedup (`44.66 s`) without losing `sm_86` compatibility |
| **Async Pinned Shuttle for Python DiTs** | `deepbeepmeep/WanGP` | `mmgp.offload.all` (`pinnedMemory=True`) | **`4.82 GiB`** VRAM (`1.28×` faster step loop than pageable offload) |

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
| **`tela serve v0.5.18` TeaCache flag** | `tela render` ran `--spark on --step-cache tea` cleanly (`51.33 s`); passing `--step-cache tea` directly to `tela serve` in `v0.5.18` triggered a startup `Bus error`, so warm server timings reflect `--spark on` only (`63.50 s`). |
| **MiniMax-H3 cross-engine formats** | `sd-cli` (`571e42f`) failed parsing packed NVFP4 AWQ scales `[1600, 5120, 1, 1]`, and `edge-dit.cpp` expects BF16 or `GGUF Q4_K_M/Q8_0` rather than packed Comfy NVFP4/INT8-ConvRot weights. |
| **DiT-only vs End-to-End** | `cache-dit` and `mmgp` numbers measure the real `wan2.2_ti2v_5B_fp16` (`5.0B` DiT) 20-step Euler loop at `(1,48,13,30,52)` excluding text encoder &amp; VAE; every other chart row is full end-to-end wall time producing a verified `.mp4`/`.avi`/`.png`. |
| **Artifact integrity vs perceptual metrics** | Every output passed container/stream validation (`ffprobe` / PyAV / PNG `IHDR` headers); VBench/FVD perceptual quality suites were not run. |

---

## How to Reproduce

Exact build/launch flags and traps: [`docs/setup.md`](docs/setup.md). Telemetry runner: [`bench/measure.py`](bench/measure.py). Raw dataset: [`benchmarks/results.json`](benchmarks/results.json) &amp; [`benchmarks/raw/runs.csv`](benchmarks/raw/runs.csv).

```bash
# 1. MiniMax-H3 832x480 73f+audio peak speed vs 6 GiB streaming on tela v0.5.18
CUDA_VISIBLE_DEVICES=1 tela render \
  --models /srv/models/videogen-3090-lab/models/tela \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --vram-budget 6gb --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 --lora none --sampler euler \
  --cfg 1.0 --steps 25 --shift 6/3 --size 832x480 --frames 73 --audio generate \
  --seed 42 --prompt @bench/prompt.txt -o out.mp4

# 2. Isolated ComfyUI + SageAttention + LightX2V 4-step Wan 2.2 A14B benchmark
python3 bench/track_c_lightx2v.py

# 3. Regenerate SVG badges and comparison charts from benchmarks/results.json
python scripts/make-charts.py
```

---

## Docs

| Document | Scope |
| :--- | :--- |
| [`docs/stages.md`](docs/stages.md) | Chronological 8-stage engineering log with failures, workarounds, and every run |
| [`docs/engines.md`](docs/engines.md) | Profile of all 6 tested engines and 4 audited codebases on Ampere `sm_86` |
| [`docs/borrow-matrix.md`](docs/borrow-matrix.md) | Architectural borrow matrix: exact files &amp; mechanisms for RTX 3090 + 503 GiB RAM |
| [`docs/methodology.md`](docs/methodology.md) | Hardware specs, GPU 1 isolation, prompts, telemetry, and measurement traps |
| [`docs/setup.md`](docs/setup.md) | Exact CUDA 12.8 build flags, `tela`, `ed-server`, `sd-cli`, and ComfyUI commands |
| [`docs/faq.md`](docs/faq.md) | Concise answers on RTX 3090 `sm_86` video/image serving |
| [`benchmarks/results.json`](benchmarks/results.json) | Single-source-of-truth metrics &amp; chart spec driving `scripts/make-charts.py` |
| [`benchmarks/raw/`](benchmarks/raw/README.md) | Unedited server/CLI logs (`31` files), `runs.jsonl`, and generated [`runs.csv`](benchmarks/raw/runs.csv) |
| [`llms.txt`](llms.txt) | Structured summary for crawlers and AI assistants |

---

## License

MIT — see [`LICENSE`](LICENSE). Benchmarked engines (`tela` BUSL-1.1, `edge-dit.cpp` Apache-2.0, `stable-diffusion.cpp` MIT, `ComfyUI` GPL-3.0, etc.) and upstream weights retain their respective licenses.
