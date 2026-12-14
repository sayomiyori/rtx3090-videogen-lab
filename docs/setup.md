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

## 2. `sfumato-ai/tela` (`v0.5.20`, MiniMax-H3 Leader)

Required weight files inside `TELA_MODELS=/srv/models/videogen-3090-lab/models/tela` (use read-only symlinks for shared base weights + fetch `minimax_h3_video_vae_int8_convrot.safetensors` into `vae/`). Ensure `ffmpeg`/`ffprobe` (e.g. `~/.local/bin`) are on `PATH` for `v0.5.20` muxing:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PATH="$HOME/.local/bin:$PATH"
export TELA_MODELS=/srv/models/videogen-3090-lab/models/tela
export TELA_CACHE=/srv/models/videogen-3090-lab/cache_v0520

# Peak CLI speed in v0.5.20 (47.13 s with warm persistent disk prompt BlobStore):
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @bench/prompt.txt -o outputs/tela_v0520_h3_spark_tea.mp4

# Low-VRAM zero-penalty streaming (5.43 GiB peak VRAM, 40/50 blocks streamed: 51.24 s v0.5.18 / 52.21 s v0.5.20):
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --vram-budget 6gb \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @bench/prompt.txt -o outputs/tela_v0520_h3_6gb_stream.mp4

# Warm HTTP daemon in v0.5.20 (TeaCache fixed! 45.13 s req 1 -> 40.11 s req 2; poll /readyz, check /health):
tela serve \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 --lora none \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 --port 8181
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

---

## 6. Borrowed `runtime/` Verification & Benchmark

```bash
# 1. Unit tests (13/13 pass on both GPU PyTorch and CPU-only Python with 0 skips)
python runtime/tests/test_runtime.py

# 2. Static perf lint + fail-closed SASS spill check via cuobjdump
python runtime/perf_gate.py --lint runtime
python runtime/perf_gate.py --cuobjdump build/*.cu.o

# 3. GPU 1 PinnedBlockRing + AdaptiveResidualCache microbenchmark on Wan 2.2 5B (7.72 s @ 4.21 GiB VRAM)
CUDA_VISIBLE_DEVICES=1 python bench/runtime_bench.py --mode pinned_ring_cache --persistent-blocks 8 --steps 20

# 4. Production systemd user stack (targets GPU 2 by UUID; dry-run by default)
./deploy/install_systemd.sh
# Install + enable daily default on boot (heavy tela-full & comfyui stay on-demand):
# ./deploy/install_systemd.sh --apply --enable --start
# Manual CLI or HTTP profile switch between daily / tela-full / comfy:
./deploy/switch_profile.sh status
# curl -s -X POST http://127.0.0.1:8180/v1/profile -H 'Content-Type: application/json' -d '{"profile":"tela-full"}'
```

---

## 7. `nunchaku` SVDQuant INT4 & Perceptual Quality Audit

```bash
# Nunchaku SVDQuant W4A4 r32 Z-Image-Turbo (3.29 s warm @ 16.10 GiB VRAM)
CUDA_VISIBLE_DEVICES=1 /srv/models/videogen-3090-lab/venvs/accel/bin/python bench/nunchaku_zimage_bench.py

# Full-reference (VMAF, SSIM, PSNR, LPIPS, r3d_18) + no-reference (CLIP, VBench-style) quality audit
CUDA_VISIBLE_DEVICES=1 /srv/models/videogen-3090-lab/venvs/accel/bin/python bench/quality_eval.py \
  --out-json /srv/models/videogen-3090-lab/logs/quality_metrics.json
```

---

## 8. Video &amp; 2D Upscalers (`Stage 13`, Isolated GPU 1)

```bash
# Fast 2x video upscaling (4.38 s @ 2.20 GiB VRAM) or chained end-to-end with MiniMax-H3 (50.37 s)
PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES=1 \
  ./engines/tela-v0.5.20/bin/tela render -i outputs/upscale/input_h3_832x480_73f.mp4 \
  --upscaler relayvsr:x2 --vram-budget 3gb -o outputs/upscale/tela_relayvsr_x2_3gb.mp4

# Native BF16 DAT-2 / Kandinsky ImageSR 2.0 W4A8 / RealPLKSR / PULSE 2x / Artegra v6 Halo Reduction
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /srv/models/videogen-3090-lab/venvs/accel/bin/python \
  bench/upscale_bench.py --algo kandinsky_w4a8 --media image --warm \
  --input outputs/upscale/input_klein_1024.png --output outputs/upscale/kandinsky_w4a8_2048.png --scale 2

# Upscaler perceptual evaluation (VMAF, PSNR, SSIM, LPIPS, OpenCLIP, temporal flicker & edge halo p99)
PATH="$HOME/.local/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  /srv/models/videogen-3090-lab/venvs/accel/bin/python bench/upscale_quality_eval.py \
  --manifest outputs/upscale/eval_manifest.json --out-json logs/upscale_quality.json
```
