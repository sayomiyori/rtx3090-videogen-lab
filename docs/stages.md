# Benchmark Stages Log

[Back to README](../README.md) · [Engines](engines.md) · [Upscalers](upscalers.md) · [Borrow Matrix](borrow-matrix.md) · [Methodology](methodology.md) · [Setup](setup.md)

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
| 9 | Upstream re-test — `sfumato-ai/tela` **`v0.5.19` → `v0.5.20`** | Fixed `serve --step-cache tea` (**`40.11 s`** HTTP req 2, **5.83×** vs ComfyUI); disk prompt BlobStore drops CLI Spark+Tea to **`47.13 s`** (`0.00 s` encode); `6gb` RAM delta `-10.7 GiB` |
| 10 | Borrow implementation — [`runtime/`](../runtime/__init__.py) modules & GPU 1 verification | `PinnedBlockRing` + `AdaptiveResidualCache`: **`7.72 s`** Wan 5B 20-step DiT loop @ **`4.21 GiB`** (**2.26×** vs `mmgp_pinned`); `upscaler_server.py` + `media_router.py` (`daily` default `16.62 GiB` co-residency + 3-profile `systemd` handover to `tela-full` `20.74 s` core / `30.78 s` w/ handover and `ComfyUI` `Wan 2.2 A14B`, `FLUX.2 -> H3 I2V -> RelayVSR` chain verified); `13/13` tests pass (`0` skips) |
| 11 | `nunchaku 1.2.1` SVDQuant INT4 (`Z-Image-Turbo` 1024px) | **`3.29 s`** warm / **`3.59 s`** cold (**1.68×** vs ComfyUI BF16 `5.52 s`, **`16.10 GiB`** VRAM = **−6.05 GiB**) |
| 12 | Perceptual quality audit & upstream `tela` issue | Evaluated `VMAF`, `SSIM`, `PSNR`, `LPIPS`, `CLIP`, VBench metrics & `r3d_18` (`benchmarks/quality.json`); opened &amp; closed [`sfumato-ai/tela#309`](https://github.com/sfumato-ai/tela/issues/309) |
| 13 | Video &amp; 2D Upscalers + `STUDIO-ARTEGRA v6` Halo Audit | `tela` `RelayVSR` **`4.38 s @ 2.20 GiB`** (`5.9×` vs ComfyUI); `PULSE 2x` **`0.10 s`** warm; `Kandinsky SR 2.0 W4A8` **`9.10 s`**; `DAT-2` `BF16` fix (`LPIPS 0.0923`, `halo 18.67`) |
| 14 | Engine Retest (`tela v0.5.23`, `sd.cpp 25168e5`, `ComfyUI v0.49.0`) | `sd.cpp` `25168e5` Wan 5B EasyCache **`38.20 s`** (**1.58×** vs `60.37 s`); `tela v0.5.23` `serve` **`41.03 s`** @ `21.11 GiB`, `vae=fp16` **`49.14 s`**, `--spectral` `55.34 s` (`cuda_graph=OFF`); `ComfyUI v0.49.0` `FLUX.2` **`2.42 s`** |
| 15 | Phase 2 New Models (`Krea 2 Turbo`, `Ideogram 4.6 Dev`, `Ming-Image-0.2-Design`) | `Krea 2 Turbo` **`9.73 s`** (`sd.cpp`, `16.83 GiB`, **2.22×** vs ComfyUI `21.58 s`); `Ideogram 4.6 Dev Q8_0` **`14.94 s`** (`sd.cpp`, **`13.79 GiB`**); `Ming-Image-0.2-Design` **`17.97 s`** warm (`ComfyUI v0.49.0`, `18.28 GiB`) |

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

---

## Stage 9 · `sfumato-ai/tela` `v0.5.20` Upstream Update Re-Benchmark

- Audited `v0.5.19` and `v0.5.20` changes (`2026-12-12T12:42:08Z`, `cu134`): persistent disk BlobStore for H3 prompt encodings (`#215`), dynamic byte-based host residency planning + `/health` telemetry (`#252`, `#277`), Spark dynamic SMEM + `--spark-reblock-reuse` (`#218`, `#286`), and `--swiglu-quant` / fail-closed `check_spills.py` (`#225`, `#258`).
- Initial `v0.5.20` GPU 1 probe hit `ffmpeg: posix_spawnp failed` at `progress=99` when invoked over non-interactive SSH because `ffmpeg` lives in `~/.local/bin/ffmpeg`. Prepending `~/.local/bin` to `PATH` and isolating `TELA_CACHE=/srv/models/videogen-3090-lab/cache_v0520` (after clearing `prompts/*.blob` before Run 1) resolved muxing cleanly and produced `ffprobe`-verified `832×480` `24fps` `73f` + `aac` `.mp4` outputs:
  - `tela v0.5.20 Dense` (`--spark off`): **`72.62 s`** (`enc=5.21 s, dit=61.31 s, vae=2.17 s`, `22.59 GiB` VRAM — down `-0.63 GiB` vs `v0.5.18` `23.22 GiB`).
  - `tela v0.5.20 Spark+Tea` (warm disk BlobStore): **`47.13 s`** (`enc=0.00 s` `prompt_cache=hit`, `dit=42.18 s, vae=2.17 s`, `22.59 GiB`, `+3.29 GiB` RAM — **`-4.20 s` / `-8.2%`** faster CLI than `v0.5.18` `51.33 s`). Explicit `--spark-reblock-reuse on` measured `47.20 s` (neutral on 73f H3).
  - `tela v0.5.20 --vram-budget 6gb` + Spark+Tea: **`52.21 s`** (`5.43 GiB` VRAM, `+20.91 GiB` host RAM delta vs `+31.66 GiB` in `v0.5.18`).
  - `tela v0.5.20 serve --spark on --step-cache tea`: **Bus error fixed**; `/health` reports `host_resident_bytes=17689599744` (`aux_tier=host_pinned`, `spill_bytes=0`). HTTP `/v1/videos` finished `seed=42` in **`45.13 s`** (`44.20 s` int.) and `seed=43` (warm in-memory cache hit) in **`40.11 s`** (**`39.22 s`** int., `dit=37.14 s` — **5.83× faster than ComfyUI**).

---

## Stage 10 · Borrowed Patterns Implemented in `runtime/` & GPU 1 Verification

- Translated top borrowable patterns from the borrow matrix into runnable stdlib/PyTorch modules under [`runtime/`](../runtime/__init__.py) and [`deploy/systemd/`](../deploy/systemd/hardpro-media-stack.target):
  - [`runtime/pinned_ring.py`](../runtime/pinned_ring.py): `HostBudget` + `PinnedBlockRing` with `/proc/meminfo` headroom checks and overlapped H2D CUDA copy stream (`wan5b-dit-runtime-pinned_ring`: **`13.48 s`** 20-step loop, `673.8 ms/step`, **`4.21 GiB`** peak VRAM — **1.29× faster** loop than `mmgp_pinned` `17.43 s`).
  - [`runtime/residual_cache.py`](../runtime/residual_cache.py): `AdaptiveResidualCache` L1 first-block delta cache with warmup + max consecutive skip caps (`wan5b-dit-runtime-pinned_ring_cache`: **`7.72 s`** 20-step loop, `386.0 ms/step`, `10/20` cached steps, **`4.21 GiB`** VRAM — **2.26× faster** than `mmgp_pinned` at **60% lower VRAM** than `cache-dit DBCache`).
  - [`runtime/upscaler_server.py`](../runtime/upscaler_server.py): unified single-process 2D upscaler daemon (`:8183`, `258 MiB` idle with `--resident pulse2x`, strict `bfloat16` for `dat2-bf16`/`artegra-dehalo`, `/unload` handover).
  - [`runtime/media_router.py`](../runtime/media_router.py): `IdlePrewarmGate` + `GpuLeaseManager` + `VramLifecycleController` (3-profile state machine: `daily` Always-On default / `tela-full` full-VRAM `tela serve` / `comfy` `ComfyUI :8199` + `GET`/`POST /v1/profile`) + adapters &amp; `wait=True` polling across 14 routes (`minimax-h3`, `minimax-h3-fast`, `minimax-h3-full`, `relayvsr`, `seedvr2`, `flux2-klein`, `pulse2x`, `realplksr`, `dat2`, `kandinsky-sr`, `artegra-dehalo`, `wan2.2`, `z-image-turbo`, `artegra-v6`). Live Always-On co-residency verified on GPU 1 ([`coresidency_gpu1_verify.log`](../benchmarks/raw/logs/coresidency_gpu1_verify.log)): `17,014 MiB` idle, `flux2-klein-4b` `3.39 s` (`18,250 MiB` peak), `pulse2x` `1.81 s` (`17,574 MiB`), `dat2-bf16` `19.92 s` (`21,964 MiB` → `17,622 MiB` post-unload), `minimax-h3` `39f` `24.57 s` (`19,026 MiB`). Live `systemd --user` handover &amp; I2V chain verified on GPU 1 ([`systemd_handover_i2v_gpu1.log`](../benchmarks/raw/logs/systemd_handover_i2v_gpu1.log)): `flux2-klein-4b` (`3.43 s`) → exclusive `ComfyUI` `wan2.2-a14b` (`57.39 s`, `22,297 MiB` peak) → Always-On restore (`15.44 s`, `17,316 MiB`) → `FLUX.2 -> MiniMax-H3 I2V + RelayVSR x2` (`31.58 s`, `1664×960` `39f` + audio, `18,988 MiB`). Live `daily` ↔ `tela-full` profile switching verified on GPU 1 ([`profile_switch_tela_full_gpu1.log`](../benchmarks/raw/logs/profile_switch_tela_full_gpu1.log)): `minimax-h3-fast` (`832×480` `39f` `25` steps) switched `daily` → `tela-full` and rendered in **`30.78 s`** wall / **`20.74 s`** core `tela` (`23,161 MiB` peak), then restored `daily` via `POST /v1/profile` in **`11.17 s`** (`17,014 MiB` idle).
  - [`runtime/perf_gate.py`](../runtime/perf_gate.py): AST/regex perf-linter (`violations=0` on `runtime/`) + fail-closed `cuobjdump` SASS spill checker (`[perf_gate:sass] checked=3 findings=0` on compiled `edge-dit.cpp` `.cu.o` objects; exits non-zero when `cuobjdump` is unavailable).
  - Unit tests [`runtime/tests/test_runtime.py`](../runtime/tests/test_runtime.py): **`13/13` pass** on GPU 1 venv (`torch 2.9.1+cu128`) AND **`13/13` pass** (`0` skipped) on CPU-only Python without PyTorch.

---

## Stage 11 · `nunchaku` SVDQuant INT4 (`Z-Image-Turbo`, `1024×1024`) on GPU 1

- Fetched `svdq-int4_r32-z-image-turbo.safetensors` (`3.44 GiB`) + `Tongyi-MAI/Z-Image-Turbo` configs/tokenizer and paired them cleanly with existing local `qwen_3_4b.safetensors` (`Qwen3Model`) and `ae.safetensors` (`AutoencoderKL`) in [`bench/nunchaku_zimage_bench.py`](../bench/nunchaku_zimage_bench.py).
- Bridged a `diffusers 0.43.0` API drift where `nunchaku 1.2.1` (`transformer_zimage.py:352`) calls positional `super().forward(x, t, cap_feats, patch_size, f_patch_size, return_dict)` vs keyword-reordered `ZImageTransformer2DModel.forward` while preserving `NunchakuZImageRopeHook`.
- Measured on GPU 1 (`8` steps, `guidance_scale=0.0`, `1024×1024`, validated `1,444,093`-byte PNG):
  - **`3.59 s`** cold (`load=60.86 s`, `wall_s=73.64 s`) and **`3.29 s`** warm (`13.52 GiB` PyTorch alloc, **`16.10 GiB`** `nvidia-smi` peak) — **1.68× faster** and **6.05 GiB less VRAM** than ComfyUI `Z-Image-Turbo` BF16 (`5.52 s` @ `22.15 GiB`).

---

## Stage 12 · Perceptual Quality Audit & Upstream `sfumato-ai/tela` Issue

- Built [`bench/quality_eval.py`](../bench/quality_eval.py) and ran full-reference (`ffmpeg` `libvmaf/ssim/psnr`, `lpips` AlexNet, Kinetics-400 `r3d_18` feature distance) + no-reference (`open_clip ViT-B-32` alignment, VBench-style subject consistency & temporal flicker, Laplacian variance sharpness) checks across GPU 1 outputs into [`benchmarks/quality.json`](../benchmarks/quality.json):
  - `tela` `v0.5.20` Dense vs `v0.5.18` Dense: **`SSIM = 1.0000`, `VMAF = 99.97`, `LPIPS = 0.0000`, `r3d18_cos_dist = 0.0000`**.
  - `tela` `--vram-budget 6gb` vs resident `Spark+Tea`: identical video outputs (`SSIM = 0.9032`, `PSNR = 26.00 dB`, `LPIPS = 0.1162`, `r3d18_cos_dist = 0.0137` vs Dense; `CLIP 35.25` vs `34.85`, `Subj 0.951` vs `0.948`).
  - `edge-dit.cpp` `GGUF Q8_0` vs `BF16` (`FLUX.2-Klein-4B`): **`SSIM = 0.9822`, `PSNR = 31.30 dB`, `LPIPS = 0.0139`**.
  - `nunchaku` `INT4 r32` warm: `CLIP = 33.18`, `laplacian_var = 179.66` (sharper than ComfyUI BF16 `120.64`).
- Added 5-prompt generalization audit ([`bench/multiprompt_eval.py`](../bench/multiprompt_eval.py) -> [`benchmarks/multiprompt_quality.json`](../benchmarks/multiprompt_quality.json)) covering portrait, neon signage, architecture, fast motion, and tabletop still life: `FLUX.2 Q8_0 vs BF16` mean **`SSIM 0.9743` / `PSNR 33.23 dB` / `LPIPS 0.0161`**; `MiniMax-H3 Spark+Tea vs Dense` (`39f`) mean **`SSIM 0.9509` / `PSNR 35.34 dB` / `VMAF 63.35` / `LPIPS 0.0638` / `r3d_18 0.0091`**.
- Filed upstream bug/enhancement issue [`sfumato-ai/tela#309`](https://github.com/sfumato-ai/tela/issues/309) requesting a pre-flight `ffmpeg` check before denoising and optional `~/.local/bin` / `TELA_FFMPEG` fallback (triaged, fixed, and closed upstream on `2026-12-12`).

---

## Stage 13 · Video &amp; 2D Upscaler Benchmarks + `STUDIO-ARTEGRA v6` Halo Audit

- Ran `/last30days` research (`Nov 12 – Dec 12, 2026`, `v4.10.0`) across Reddit, HN, GitHub &amp; HuggingFace (`RelayVSR`, `SeedVR2 3B INT8`, `Kandinsky ImageSR 2.0 W4A8-ConvRot`, `STUDIO-ARTEGRA v6.0.0b1`, `Z-Image-Turbo` creative upscale, `4xRealWebPhoto_v4_dat2`, `4xNomosWebPhoto_RealPLKSR`, `2x_pulse`, `FlashVSR v1.1`), summarized in [`docs/upscalers.md`](upscalers.md).
- Audited `STUDIO-ARTEGRA/artegra-enhancer` v6.0.0b1 source: multi-pass ArchViz restyler (~14.5 GiB models) pairing Stage-0 `4xRealWebPhoto_v4_dat2` with 2-pass `Juggernaut XL Ragnarok` + ControlNets (`TTPlanet Tile v2`, `MistoLine`) + `SAM 3.1` + `Hyper-SDXL 8-step LoRA`, finished with [`v4finish_halo.py`](upscalers.md) (`edge3f` Halo Reduction).
- Executed **30 isolated GPU 1 runs** (`bench/upscale_bench.py`, `bench/artegra_v6_bench.py`) and evaluated perceptual fidelity (`bench/upscale_quality_eval.py`) across `VMAF`, `PSNR`, `SSIM`, `LPIPS`, `OpenCLIP`, temporal stability, and `halo_p99_vs_lanczos`:
  - **`tela v0.5.20 --upscaler relayvsr:x2`**: **`4.38 s`** (`2.20 GiB` with `--vram-budget 3gb`), **`4.60 s`** (`auto`, `5.56 GiB`) vs `25.77 s` in ComfyUI (**5.9× faster**), and **`50.37 s`** end-to-end chained from MiniMax-H3 `832×480` generation → `1664×960`.
  - **`tela` `SeedVR2 3B INT8`**: **`57.47 s`** video (`19.95 GiB`) vs **`158.57 s`** in ComfyUI `SeedVR2TemporalChunk` (`2.76×` faster); **`4.39 s`** on `1024→2048px` image vs `8.13 s` ComfyUI.
  - **`4xRealWebPhoto_v4_dat2` Ampere precision discovery**: running DAT-2 in `FP16` overflows silently to a black `12 KB` PNG; native **`BF16`** yields **best 2D `LPIPS 0.09234 FR`** and **lowest `halo_p99 18.67`** (`16.64 s` warm `1024→2048px`).
  - **Artegra v6 `edge3f` Halo Reduction (`dat2_artegra_dehalo`)**: maintains `PSNR 31.25 dB` / `SSIM 0.9006 FR` and boosts sharpness (`laplacian_var 287.11 → 440.55`) with `+35.86 s` SciPy CPU overhead (`52.50 s` warm total).
  - **`Kandinsky ImageSR 2.0 W4A8-ConvRot`**: **`9.10 s` warm** (`17.01 s` cold, `7.43 GiB` proc / `5.75 GiB` torch), best 2D diffusion structural accuracy (`LPIPS 0.1812 FR`, `SSIM 0.8321`).
  - **`PULSE 2x FP16` &amp; `RealPLKSR`**: `PULSE 2x` finishes `1024→2048px` in **`0.10 s` warm** (`0.56 GiB`) and 73f video in **`7.10 s`** (`2.61 s` GPU, `0.85 GiB`, `VMAF 87.26`, best video **`LPIPS 0.1125 FR`**); `RealPLKSR` achieves highest **`VMAF 89.15 FR`** (`SSIM 0.9434`).
  - **`ComfyUI Z-Image-Turbo Creative`**: `37.78 s` cold (`22.00 GiB`), creative re-texturing (`laplacian_var 433.32`, `PSNR 19.93 dB FR`, `LPIPS 0.3971 FR`).

---

## Stage 14 · Engine Retest (`2026-12-17`) on GPU 1

- Re-benchmarked updated builds in isolated `/srv/models/videogen-3090-lab/engines/` directories into [`benchmarks/retest_20261217.json`](../benchmarks/retest_20261217.json):
  - **`sfumato-ai/tela v0.5.23` (`cu134`, MiniMax-H3 `832×480` 73f + audio):** `serve` warm `seed=43` completed in **`41.03 s` wall** (`40.36 s` core, `dit=38.26 s`, `vae=2.04 s`, **`21.11 GiB`** peak VRAM — parity with `v0.5.20` `40.11 s` at ~1.5 GiB lower peak). CLI `--quant vae-video-dec=fp16` on warm BlobStore ran **`49.14 s` wall** (`46.74 s` core, `vae=4.03 s`, **`20.62 GiB`**). Enabling `--spectral on` ran **`55.34 s` wall** (`52.73 s` core, `dit=49.96 s`) because `spectral_trace` disables `cuda_graph` at `832×480`.
  - **`leejet/stable-diffusion.cpp` `master-1254-25168e5` (`Wan 2.2 TI2V 5B`, `EasyCache`):** dropped from `60.37 s` (`571e42f`) to **`38.20 s` wall** (`37.49 s` DGL, `sample=19.78 s`, `vae_decode=14.49 s`, `15.12 GiB` VRAM — **1.58× speedup**).
  - **`Comfy-Org/ComfyUI v0.49.0` + `SageAttention 1.0.6`:** `FLUX.2-Klein-4B` warm **`2.42 s`** (vs `2.51 s`), `Wan 2.2 TI2V 5B` **`34.65 s`**, and confirmed `BlockSparseAttention` (`spark-attn`, `sol-attn`, `sla`, `vsa`) in `/object_info`.

---

## Stage 15 · Phase 2 New Models (`2026-12-17`) on GPU 1

- Evaluated three new `1024×1024` open-weights image models on the updated `stable-diffusion.cpp 25168e5` and `ComfyUI v0.49.0` builds ([`benchmarks/phase2_20261217.json`](../benchmarks/phase2_20261217.json)):
  - **`Krea 2 Turbo` (`12.8B`, `int8_convrot` + `Qwen3-VL-4B int8_convrot`, 8 steps):** **`9.73 s` wall** (`9.22 s` DGL, `sample=7.29 s` @ `1.43 it/s`, `vae=0.81 s`, **`16.83 GiB`** VRAM) in `sd-cli` vs **`24.63 s` cold / `21.58 s` warm** (`18.71 GiB`) in `ComfyUI v0.49.0` (**2.22× faster** in `sd.cpp` on `sm_86`).
  - **`Ideogram 4.6 Dev` (`9.3B`, `Q8_0 GGUF` + `Qwen3-VL-8B Q4_K_M`, 12 steps):** **`14.94 s` wall** (`14.42 s` DGL, `sample=12.66 s` @ `1.05 it/s`, `vae=0.60 s`, **`13.79 GiB`** VRAM) in `sd-cli` (used public `leejet/Ideogram-4.6-dev-GGUF` as `ideogram-ai/Ideogram-4.6-dev-Comfy` returned `HTTP 401`).
  - **`Ming-Image-0.2-Design` (`6B`, `int8_convrot` + `ling_mini_2.0_w4a8`, 12 steps):** **`23.98 s` cold / `17.97 s` warm** (`18.06 / 18.28 GiB` VRAM) in `ComfyUI v0.49.0` (`sd-cli` rejected the packed `w4a8` MoE text encoder shape).
  - **`LTX-2.5 Distilled` (blocked without HF token):** official repos (`Lightricks/LTX-2.5`, `Comfy-Org/LTX-2.5`, `Kijai/LTX2.5_comfy`) returned `HTTP 401`, with no public `ltx-2.5-video-vae-conv` for `sd-cli` and no `ComfyUI-GGUF` nodes in the isolated `ComfyUI v0.49.0` environment.
