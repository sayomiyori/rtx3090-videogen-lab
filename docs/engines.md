# Engines & Audited Repositories

[Back to README](../README.md) · [Stages](stages.md) · [Borrow Matrix](borrow-matrix.md) · [Methodology](methodology.md) · [Setup](setup.md)

Every engine and repository evaluated for an **RTX 3090 (`sm_86`, 24 GiB) + EPYC (503 GiB RAM)** node — clearly separated into **Benchmarked on GPU 1 (7 engines)** vs **Audited in Code Only (4 repos)**.

---

## 1. Benchmarked on GPU 1 (`sm_86`)

| Engine | Upstream | Version / Commit | Primary Sweet Spot | Measured Peak Result | Limitations Observed Here |
|---|---|---|---|---|---|
| **`tela`** | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | `v0.5.18`, `v0.5.20`, **`v0.5.23`** (cu134, `l2_hints=on`) | **MiniMax-H3 video+audio** & ultra-low-VRAM streaming | **`40.11 s`** (`v0.5.20`) / **`41.03 s`** (`v0.5.23` @ `21.11 GiB`) warm `serve+Tea`; **`47.13 s`** CLI; **`51.24 s` @ `5.43 GiB`**; `vae=fp16` **`49.14 s`** | `v0.5.18` `serve --step-cache tea` Bus error fixed in `v0.5.20`; `--spectral` disables `cuda_graph` on `832x480` (`55.34 s`); `ffmpeg` must be on `PATH`; NVFP4 text encoder uses BF16 host fallback on `sm_86` |
| **`ComfyUI` + `LightX2V` LoRA + `SageAttention`** | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) + [ModelTC/LightX2V](https://github.com/ModelTC/LightX2V) | `.venv-media` (`torch 2.9.1+cu128`) + **`v0.49.0`** + `sageattention 1.0.6` | **Wan 2.2 (5B & A14B)**, **FLUX.2-Klein-4B**, node graphs | **`44.66 s`** Wan A14B (7.78× vs `347.47 s`); **`2.42 s`** (`v0.49.0`) / `2.51 s` warm 1024px PNG; **`33.33–34.65 s`** Wan 5B | Slow on un-distilled MiniMax-H3 (`233.89–235.86 s`); `FP8`/`NVFP4` run emulated on `sm_86` |
| **`edge-dit.cpp`** | [THU-MIG/edge-dit.cpp](https://github.com/THU-MIG/edge-dit.cpp) | `sm_86` CUDA + cuDNN 9.10.2 build | **Zero-Python 1024px image serving** & `Q8_0` GGUF | **`2.64 s`** warm `ed-server` compute (`1.78 s` sampling); **`6.76 s`** cold GGUF `Q8_0` (`13.67 GiB`) | Rejects packed Comfy `NVFP4/AWQ` MiniMax-H3 & Wan 2.2 standalone `--t5xxl` layout |
| **`stable-diffusion.cpp`** | [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | `571e42f`, **`25168e5`** (`sm_86` CUDA build) | **Lowest-VRAM C++ Wan 2.2 5B** + EasyCache | **`38.20 s`** (`25168e5` @ `15.12 GiB`, **1.58×** vs `60.37 s` in `571e42f` / `92.42 s` FA) | Still slightly behind `ComfyUI` (`33.33 s`), but saves ~7.8 GiB VRAM; rejects NVFP4 AWQ scales; `.mp4` needs `SD_FFMPEG` (`.avi` works) |
| **`cache-dit`** | [vipshop/cache-dit](https://github.com/vipshop/cache-dit) | `1.5.9` (`accel` venv) | **Diffusers DiT caching (`DBCache`)** & async layerwise offload | **`6.75 s`** 20-step Wan 5B DiT loop (**1.86×** vs `12.53 s` resident); `17.01 s` layerwise async | PyTorch ecosystem (`diffusers` layout); layerwise offload carries host setup overhead (`11.07 s`) |
| **`mmgp` (`WanGP`)** | [deepbeepmeep/WanGP](https://github.com/deepbeepmeep/WanGP) | `mmgp 3.8.2` | **Drop-in PyTorch pinned-RAM BlockSwap** (`4–8 GB` VRAM ceiling) | **`17.43 s`** (`871.7 ms/step`) @ **`4.82 GiB`** VRAM vs `22.30 s` pageable (**1.28×** step speedup) | `pinnedMemory` adds `~8 s` host pinning setup and installs a default CUDA device context (`torch.Generator` must match) |
| **`nunchaku`** | [nunchaku-tech/nunchaku](https://github.com/nunchaku-tech/nunchaku) | `v1.2.1+cu12.8torch2.9` (`SVDQ-INT4 r32`) | **Native `sm_86` W4A4 + FP16 rank-32 residual DiT quantization** | **`3.29 s`** warm (`3.59 s` cold) `Z-Image-Turbo` 1024px @ **`16.10 GiB`** VRAM (**1.68×** & **−6.05 GiB** vs BF16 ComfyUI) | `diffusers 0.43.0` reordered `ZImageTransformer2DModel.forward`; requires keyword-forwarding wrapper preserving `NunchakuZImageRopeHook` (`bench/nunchaku_zimage_bench.py`) |

---

## 2. Feasibility Checked or Code-Audited Only

| Repository | Why Not End-to-End Benchmarked on GPU 1 | Key Architectural Takeaway |
|---|---|---|
| **`creatify-ai/native-video-inference`** | Targets Hopper/Blackwell (`B200`) NVFP4/FP8 cluster serving | **Best multi-model host-RAM serving blueprint:** `pinned_weights.rs` (`HostBudget` + `PinnedWeights`), `background_io.rs` (yields to foreground requests), and `plan_cache.h` (SHA-256 plan cache). See [`borrow-matrix.md`](borrow-matrix.md). |
| **`hao-ai-lab/FastVideo`** | Hopper/Ada-first VSA/STA kernels & heavyweight training deps | Provides **Video Sparse Attention** (`arXiv:2505.13389`), DMD2 step distillation, and `FastH3 Trim` 4.2× pruned checkpoints. |
| **`Zehong-Ma/MagCache`** | Requires full `Wan-AI` native repo checkout & Diffusers weights | Magnitude-calibrated residual caching (`E006K2R02`/`R04`) for Wan 2.2 and MiniMax/Hunyuan DiTs; conceptually sibling to `EasyCache`/`DBCache`. |
| **`vllm-project/vllm-omni`** | Host ships `vllm 0.34.0` without `vllm_omni` module | Unified OpenAI multimodal serving; not deployed on this host vs specialized C++/Comfy media runtimes. |
