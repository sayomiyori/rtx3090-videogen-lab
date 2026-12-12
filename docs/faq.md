# FAQ — RTX 3090 Video & Image Generation

[Back to README](../README.md) · [Stages](stages.md) · [Engines](engines.md) · [Borrow Matrix](borrow-matrix.md) · [Setup](setup.md)

Short hardware-grounded answers from real runs on **GPU 1 (`RTX 3090`, 24 GiB VRAM, `sm_86`, AMD EPYC 7543, 503 GiB RAM)**.

---

### Can a single RTX 3090 run MiniMax-H3 video+audio at reasonable speed?

Yes — **51.33 s** (`832×480`, 73 frames + 32 kHz stereo audio, 25 steps, `INT8-ConvRot`) on `tela v0.5.18` with `--spark on` + `--step-cache tea`, down from **233.89 s** in ComfyUI (**4.56× speedup**). Even Dense `tela` without caches finishes in **73.43 s** (**3.19×**).

### How do I keep a 20+ GB model from OOM'ing alongside other workloads on a 24 GiB GPU?

Enable `tela` host-RAM streaming (`--vram-budget 6gb`). On our EPYC 7543 + 503 GiB RAM node, `40/50` DiT blocks streamed over PCIe 4.0 ×16 at **zero speed penalty**: **`51.24 s`** wall time (`41.85 s` DiT vs `41.61 s` all-resident) while dropping peak VRAM from **`23.22 GiB`** down to **`5.43 GiB`** (`31.66 GiB` host RAM delta).

### Why was `tela` cold prompt encoding ~22 s while `tela serve` was 0.62 s?

`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` targets Blackwell (`sm_100+`). On RTX 3090 (`sm_86`), `tela` executes a software fallback (`dequant_nvfp4_to_bf16`) on every cold CLI load (`21.9 s`). Keeping `tela serve` running pins the encoder weights in host RAM, dropping encode time **35×** to **`0.62–0.68 s`** (and **`0.00 s`** on repeated-prompt cache hits).

### Why did `stable-diffusion.cpp` and `edge-dit.cpp` fail on MiniMax-H3 here?

Different checkpoint packaging, not a bug in our harness:
- `stable-diffusion.cpp` (`commit 571e42f`) failed parsing `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`unsupported tensor shape for weight scale [1600, 5120, 1, 1]`).
- `edge-dit.cpp` supports MiniMax-H3 via BF16 safetensors or `leejet/MiniMax-H3-GGUF` (`Q4_K_M` / `Q8_0`), and explicitly documents that packed Comfy NVFP4/AWQ checkpoints are not a converter input.

### Which engine is fastest for 1024×1024 image generation on RTX 3090?

- **Fastest warm PyTorch:** `ComfyUI` + `SageAttention 1.0.6` hits **`2.51 s`** on `FLUX.2-Klein-4B` (`16.82 GiB` VRAM, 4 steps).
- **Fastest zero-Python C++:** `edge-dit.cpp` (`ed-server`) hits **`2.83 s`** warm (`2.64 s` pure GPU compute: `0.12 s` encode + `1.78 s` sample + `0.59 s` VAE), beating stock ComfyUI SDPA (`3.02 s`).
- **Best low-VRAM C++ standalone CLI:** `ed-convert` pre-quantized `GGUF Q8_0` in `ed-cli` finishes cold in **`6.76 s`** (`13.67 GiB` VRAM, `2.01 s` sample vs `4.45 s` in `sd-cli`).

### Does `sageattention==1.0.6` speed up Wan 2.2 on RTX 3090?

On `Wan 2.2 TI2V 5B` (`832×480`, 49 frames, 20 steps), PyTorch 2.9's cuDNN SDPA already runs at **`33.33 s`** (`22.97 GiB` peak VRAM). Pure-Triton `SageAttention 1.0.6` matched wall speed at **`33.58 s`** while saving **`1.12 GiB` peak VRAM (`21.85 GiB`)**, and sped up 1024×1024 `FLUX.2-Klein-4B` from `3.02 s` to **`2.51 s`** (**1.20×**). Bigger wall-clock gains on Wan 2.2 come from **step distillation (`LightX2V` 4-step LoRA)** and **step caching (`EasyCache`)**.

### Should I use FP8 or INT8 on RTX 3090 (`sm_86`)?

Prefer **`INT8` / `Q8_0` / `INT8-ConvRot` / `SVDQuant W4A4`**. Ampere (`sm_86`) lacks native FP8/NVFP4 Tensor Core MMA instructions — ComfyUI's own `comfy_kitchen` reports `Native ops: convrot_w4a4, int8_tensorwise, w6a8_int8, asym_w4a8_int8` while explicitly listing `float8_e4m3fn, float8_e5m2, nvfp4, mxfp8` as **emulated ops** on `sm_86`.
