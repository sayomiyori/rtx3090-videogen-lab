# Benchmark Stages Log

[Back to README](../README.md) · [Engines](engines.md) · [Borrow Matrix](borrow-matrix.md) · [Methodology](methodology.md) · [Setup](setup.md)

Chronological engineering log of all test tracks executed on `hardpro-llm` **GPU 1 (`RTX 3090 24 GiB, sm_86`)** on 12 December 2026. Every pass, failure, workaround, and verified metric is kept intact.

| Stage | Track & Subject | Headline Outcome |
|---:|---|---|
| 1 | Harness, GPU 1 isolation & merged CUDA 12.8 toolchain | Zero interference with GPU 0/2; `measure.py` + `ffprobe`/PyAV + PNG validator live |
| 2 | Track A — `ComfyUI` baseline & `tela v0.5.18` on MiniMax-H3 | **`51.33 s`** Spark+TeaCache (**4.56×** vs ComfyUI **`233.89 s`**); `--vram-budget 6gb` **`51.24 s` @ `5.43 GiB` VRAM** (`0%` streaming penalty) |
| 3 | Track A — `tela serve` warm daemon (`--spark on`) | Boot in `7.67 s`; pinned 32B text encoder drops encode from `21.05 s` cold load to **`0.62–0.68 s`** (`0.00 s` hit) |
| 4 | Track B — `stable-diffusion.cpp` (`571e42f`) vs `ComfyUI` baseline | Wan 2.2 5B **14.12 GiB** VRAM (`92.42 s` -> **`60.37 s`** EasyCache, **1.53×**); `MiniMax-H3` rejected NVFP4 AWQ scale shape |
| 5 | Track B — `edge-dit.cpp` (`ed-convert`, `ed-cli`, `ed-server`) | cuDNN SDPA samples FLUX.2 in `1.94 s` (`6.76 s` cold GGUF Q8_0); warm `ed-server` compute **`2.64 s`** (`1.78 s` sample) |
| 6 | Track C — `ComfyUI` + `SageAttention 1.0.6` (`torch==2.9.1+cu128`) | `FLUX.2-Klein-4B` warm drops `3.02 s` -> **`2.51 s`** (**1.20×**); Wan 2.2 5B saves `1.12 GiB` VRAM (`21.85 GiB`) |
| 7 | Track C — `Wan 2.2 T2V A14B FP8` (28B MoE) + `LightX2V` 4-step LoRA | **`347.47 s`** (20-step baseline) -> **`44.66 s`** warm (4-step distilled LoRA, **7.78× speedup**) |
| 8 | Track C — `mmgp` & `cache-dit` Wan 2.2 5B DiT microbench + wheel checks | `cache-dit DBCache` **`1.86×`** (`6.75 s` vs `12.53 s`); `mmgp` pinned shuttle **`4.82 GiB`** (`17.43 s` vs `22.30 s` pageable); `nunchaku` wheel imported |

---

## Stage 1 · Isolation, Rig Snapshot & CUDA 12.8 Build Root

- Captured rig telemetry in [`logs/rig/rig-snapshot-2026-12-12.txt`](../logs/rig/rig-snapshot-2026-12-12.txt): `RTX 3090 24 GiB`, Driver `580.196.07`, CUDA `13.0`, AMD EPYC 7543 (`64` threads), `503 GiB` RAM, `3.0 TB` free on `/srv/models`.
- Assembled a symlinked CUDA 12.8 root combining toolkit headers/libraries (`cublas`, `cublasLt`, `nvrtc.h`, `libnvrtc.so`) so both `stable-diffusion.cpp` and `edge-dit.cpp` built cleanly for `-DCMAKE_CUDA_ARCHITECTURES=86`.

---

## Stage 2 · Track A: `tela v0.5.18` vs `ComfyUI` (MiniMax-H3 `832×480`, 73f + Stereo Audio)

- **Setup trap:** Initial `tela` smoke tests exited `1` because `minimax_h3_video_vae_int8_convrot.safetensors` (`2.62 GiB`) was missing from `vae/`. Once fetched into the lab dir, `tela` ran cleanly (`smoke_v0518.mp4`: `31.63 s`, `990,358` bytes valid audio+video).
- **Full 73-frame 25-step runs (`seed=42`, same prompt):**
  - `ComfyUI` baseline (`port 8199`): **`233.89 s`**, peak **`23.48 GiB`** VRAM (`1,304,966` bytes).
  - `tela` Dense (`--spark off`, `50/50` resident): **`73.43 s`** (`enc=5.89 s, dit=60.99 s, vae=2.16 s`), **`23.22 GiB`** VRAM (**3.19×** speedup).
  - `tela` Spark (`topk=0.15, warmup=0.12`) + TeaCache (`thresh=0.30`): **`51.33 s`** (`enc=4.16 s, dit=41.61 s, vae=2.16 s`), **`22.59 GiB`** VRAM (**4.56×** speedup).
  - `tela` `--vram-budget 6gb` + Spark + TeaCache (`10/50` resident, `40/50` blocks streamed PCIe): **`51.24 s`** (`enc=3.57 s, dit=41.85 s, vae=2.17 s`), **`5.43 GiB`** VRAM, `31.66 GiB` host RAM delta — **zero streaming latency penalty** and bit-identical output (`2,057,238` bytes).

---

## Stage 3 · Track A: `tela serve` Warm HTTP Daemon (`--port 8181`)

- Passing `--step-cache tea` to `tela serve` in `v0.5.18` caused a startup `Bus error`; omitted `--step-cache` and ran `--spark on` cleanly.
- Polled `/readyz` (`ready_s=7.67`; note `/health` returns `200` before weights load).
- Pinned `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`14.91 GB`, `host=pinned`, `text_evictions=0`) cut encoding from `21.05 s` cold pageable load (`tela_smoke_v0518.log`) to **`0.68 s`** (miss) / **`0.62 s`** (new prompt) / **`0.00 s`** (exact cache hit), yielding `63.50–64.71 s` internal runtime (`22.76 GiB` peak).

---

## Stage 4 · Track B: `ComfyUI` Baselines & `stable-diffusion.cpp` (`571e42f`)

- **ComfyUI Baselines (`port 8199`):**
  - `Z-Image-Turbo` (`1024×1024`, 8 steps): `7.60 s` cold (`20.93 GiB`) / **`5.52 s`** warm (`22.15 GiB`).
  - `FLUX.2-Klein-4B` (`1024×1024`, 4 steps): `4.80 s` cold (`17.85 GiB`) / **`3.02 s`** warm (`15.88 GiB`).
  - `Wan 2.2 TI2V 5B` (`832×480`, 49f, 20 steps, `cfg=5.0`): **`33.33 s`** (`22.97 GiB` VRAM, `604,954` bytes mp4).
- **`sd-cli` (`stable-diffusion.cpp`, `sm_86`):**
  - `Z-Image-Turbo`: `20.30 s` (`--attn-type off`, `17.59 GiB`) -> **`16.01 s`** (FlashAttn, `15.76 GiB`).
  - `FLUX.2-Klein-4B`: **`7.40 s`** cold (`sample=4.45 s, vae=0.93 s`, `12.36 GiB`).
  - `Wan 2.2 TI2V 5B`: MP4 export failed (`requires FFmpeg`), fixed by saving `.avi`. FlashAttn ran **`92.42 s`** (`14.12 GiB`), and built-in `--cache-mode easycache` sped it up **1.53×** to **`60.37 s`** (`14.12 GiB` VRAM — **8.85 GiB** less VRAM than ComfyUI).
  - `MiniMax-H3`: Exited `1` (`unsupported weight scale ... [1600, 5120, 1, 1]` on NVFP4 AWQ text encoder).

---

## Stage 5 · Track B: `edge-dit.cpp` (cuDNN SDPA, `ed-convert` GGUF, `ed-server`)

- **`ed-cli` (`FLUX.2-Klein-4B`, `1024×1024`, 4 steps):**
  - `--type preserve` (BF16): **`7.02 s`** cold (`load=2.76 s`, `sampling=1.94 s`, `17.21 GiB`).
  - `--type q8_0` (on-the-fly CPU quantize): **`10.96 s`** cold (`load=6.68 s`, `9.43 GiB`).
  - Pre-converted `ed-convert` `GGUF Q8_0`: **`6.76 s`** cold (`load=2.39 s`, `sampling=2.01 s`, `13.67 GiB`).
- **`ed-server` warm HTTP (`port 8182`, `/ed/v1/images/generations`):** Server internal breakdown hit **`3.12 s`** on req 1 (`sampling=1.88 s`) and **`2.64 s`** on warm req 2 (`text_encode=0.12 s`, `sampling=1.78 s`, `vae_decode=0.59 s`).
- `Wan 2.2 TI2V 5B` standalone CLI flags were rejected (`ed-cli` expects Wan 2.1 layout), and `edge-dit.cpp` documents that packed Comfy NVFP4/AWQ MiniMax-H3 checkpoints require BF16 or `GGUF Q4_K_M/Q8_0`.

---

## Stage 6 · Track C: `ComfyUI` + `SageAttention 1.0.6` (`torch 2.9.1+cu128`)

- Built isolated `/srv/models/videogen-3090-lab/venvs/accel` inheriting `.venv-media` via read-only `.pth` plus `sageattention==1.0.6` (`triton 3.5.1`).
- `comfyui_sage_server.log` confirmed `Using sage attention` and printed hardware capabilities on `sm_86`: `Native ops: convrot_w4a4, int8_tensorwise, w6a8_int8, asym_w4a8_int8` vs `emulated ops: float8_e4m3fn, float8_e5m2, nvfp4, mxfp8`.
- **Measured deltas vs SDPA baseline:**
  - `FLUX.2-Klein-4B` warm: `3.02 s` -> **`2.51 s`** (**1.20× speedup**, fastest 1024px image run in the lab!).
  - `Z-Image-Turbo` warm: **`5.52 s`** (parity with `5.52 s` SDPA).
  - `Wan 2.2 TI2V 5B`: **`33.58 s`** (`21.85 GiB` VRAM — saved **`1.12 GiB`**, wall parity with `33.33 s`).
  - `MiniMax-H3`: **`235.86 s`** (`23.33 GiB` — parity with `233.89 s`, confirming Triton SageAttention 1.0.6 alone is not what makes `tela` 4.56× faster).

---

## Stage 7 · Track C: `Wan 2.2 T2V A14B FP8` (28B MoE) + `LightX2V` 4-Step LoRA

- **20-step baseline** (`10 High + 10 Low`, `cfg=3.5`, `832×480`, `49` frames, `SageAttention`): **`347.47 s`** (`21.61 GiB` VRAM, `27.91 GiB` host RAM delta).
- **`+ LightX2V` rank64 4-step distilled LoRAs** (`wan2.2_t2v_A14b_{high,low}_noise_lora_rank64_lightx2v_4step_1217.safetensors`, `2 High + 2 Low`, `cfg=1.0`, `shift=5.0`):
  - Cold first run: **`49.18 s`** (`23.15 GiB` VRAM) — **7.06× faster**.
  - Warm repeat run: **`44.66 s`** (`23.03 GiB` VRAM, `95.2%` util) — **7.78× faster**, rendering a 28B dual-expert video in under 45 seconds on one RTX 3090.
- All 5 Track C `.mp4` videos verified cleanly via PyAV (`832×480`, `24 fps`, `49` / `73` frames).

---

## Stage 8 · Track C: `mmgp` & `cache-dit` DiT Microbenchmarks + Wheel Feasibility

- Tested real `wan2.2_ti2v_5B_fp16.safetensors` (`5.0B` params, `9.31 GiB` BF16) inside `diffusers` `WanTransformer3DModel` over `20` Euler steps at `832×480` 49-frame latent shape `(1, 48, 13, 30, 52)` via `bench/mmgp_cache_bench.py`:
  - `resident_24gb`: `12.53 s` loop (`626.5 ms/step`, `10.31 GiB` peak VRAM).
  - `cache-dit DBCache` (`Fn=4, warmup=4, rdt=0.12`): **`6.75 s`** loop (`337.2 ms/step`, **1.86× speedup**, `10.58 GiB`).
  - `cache-dit Layerwise Async`: `17.01 s` loop (`850.6 ms/step`, `13.66 GiB`).
  - `mmgp` Pinned-RAM Shuttle (`4 GB` budget, `pinnedMemory=True`): **`17.43 s`** loop (`871.7 ms/step`, **`4.82 GiB`** VRAM — **1.28× faster** than pageable offload).
  - `mmgp` Pageable Offload (`pinnedMemory=False`): `22.30 s` loop (`1,114.9 ms/step`, `1.44 GiB` VRAM).
- Verified `nunchaku-1.2.1+cu12.8torch2.9-cp312-cp312-linux_x86_64.whl` installs and imports cleanly; verified host runs `vllm 0.34.0` without `vllm_omni`.
