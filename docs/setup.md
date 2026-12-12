# Setup & Exact Reproduction Commands

[Back to README](../README.md) · [Stages](stages.md) · [Engines](engines.md) · [Borrow Matrix](borrow-matrix.md) · [Methodology](methodology.md)

Exact build recipes, launch flags, and isolation rules for reproducing these benchmarks on an **RTX 3090 (`sm_86`, 24 GiB VRAM)** + **AMD EPYC / 503 GiB host RAM** node.

---

## 1. CUDA 12.8 Merged Toolchain for Native C++ Engines

When an environment has `/usr/local/cuda-12.8` or partial conda/venv CUDA dirs missing `cublasLt` or `nvrtc.h`, assemble a clean read-only symlink root without mutating system packages:

```bash
mkdir -p /srv/models/videogen-3090-lab/cuda128-full/{bin,include,lib64,nvvm}
ln -sfn /path/to/cuda128-full/include/* /srv/models/videogen-3090-lab/cuda128-full/include/
ln -sfn /path/to/cuda128-full/lib64/*   /srv/models/videogen-3090-lab/cuda128-full/lib64/
```

Ensure `CUDA_HOME`, `CUDACXX`, `cublas_LIBRARY`, `cublasLt_LIBRARY`, `nvrtc.h`, and `libnvrtc.so` resolve under that prefix before invoking CMake.

---

## 2. `sfumato-ai/tela` (`v0.5.18`, MiniMax-H3 Leader)

Required weight files inside `--models /srv/models/videogen-3090-lab/models/tela` (use read-only symlinks for shared base weights + fetch `minimax_h3_video_vae_int8_convrot.safetensors` into `vae/`):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

# Peak speed (51.33 s, 4.56x vs ComfyUI): Spark top-k sparse attention + TeaCache
tela render \
  --models /srv/models/videogen-3090-lab/models/tela \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @bench/prompt.txt -o outputs/tela_h3_73f_spark_tea.mp4

# Low-VRAM zero-penalty streaming (51.24 s, 5.43 GiB peak VRAM, 40/50 blocks streamed)
tela render \
  --models /srv/models/videogen-3090-lab/models/tela \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --vram-budget 6gb \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @bench/prompt.txt -o outputs/tela_h3_73f_6gb.mp4

# Warm HTTP daemon (pins 32B Qwen3-VL in RAM -> 0.62-0.68 s encode; poll /readyz before POST /v1/videos)
# Note: omit --step-cache tea on tela serve v0.5.18 (triggers startup Bus error in v0.5.18)
tela serve \
  --models /srv/models/videogen-3090-lab/models/tela \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --spark on --port 8181
```

---

## 3. `THU-MIG/edge-dit.cpp` (cuDNN SDPA & `Q8_0` GGUF Image Gen)

```bash
git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/THU-MIG/edge-dit.cpp
git -C edge-dit.cpp submodule update --init --depth 1
cmake -S edge-dit.cpp -B edge-dit.cpp/build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DED_CUDA=ON -DED_CUDNN=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build edge-dit.cpp/build-cuda -j

# Pre-quantize BF16 FLUX.2-Klein-4B once to portable GGUF Q8_0 (saves 4.18 s CPU quantize per launch)
./edge-dit.cpp/build-cuda/bin/ed-convert \
  --diffusion-model flux-2-klein-4b.safetensors --type q8_0 \
  -o flux-2-klein-4b-q8_0.gguf

# Warm HTTP daemon (2.83 s total / 2.64 s GPU compute at 1024x1024; route is /ed/v1/images/generations)
CUDA_VISIBLE_DEVICES=1 ./edge-dit.cpp/build-cuda/bin/ed-server \
  --backend cuda --diffusion-model flux-2-klein-4b-q8_0.gguf \
  --llm qwen_3_4b.safetensors --vae flux2-vae.safetensors \
  --host 127.0.0.1 --port 8182
```

---

## 4. `leejet/stable-diffusion.cpp` (`sm_86` + Built-in `EasyCache`)

```bash
git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/leejet/stable-diffusion.cpp
cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build stable-diffusion.cpp/build-cuda -j

# Wan 2.2 TI2V 5B (14.12 GiB VRAM; --cache-mode easycache gives 1.53x speedup: 92.42 s -> 60.37 s)
# Note: built without -DSD_FFMPEG=ON, use .avi output extension
CUDA_VISIBLE_DEVICES=1 ./stable-diffusion.cpp/build-cuda/bin/sd-cli \
  -M vid_gen --diffusion-model wan2.2_ti2v_5B_fp16.safetensors \
  --t5xxl umt5_xxl_fp8_e4m3fn_scaled.safetensors --vae wan2.2_vae.safetensors \
  --diffusion-fa -W 832 -H 480 --video-frames 49 --fps 24 --steps 20 --cfg-scale 5.0 \
  --cache-mode easycache -s 42 -p @bench/prompt.txt -o outputs/sd_wan5b_easy.avi
```

---

## 5. Isolated ComfyUI + `SageAttention` + `LightX2V` 4-Step LoRA

Never modify production venvs or model trees; bind lab LoRAs/weights via `--extra-model-paths-config bench/extra_paths.yaml`:

```bash
CUDA_VISIBLE_DEVICES=1 /srv/models/videogen-3090-lab/venvs/accel/bin/python \
  /srv/models/hard-pro-content/comfyui/app/main.py \
  --listen 127.0.0.1 --port 8199 \
  --extra-model-paths-config /srv/models/videogen-3090-lab/bench/extra_paths.yaml \
  --use-sage-attention --disable-auto-launch
```
