#!/usr/bin/env python3
"""Standalone PyTorch GPU 1 upscaler benchmark runner.

Benchmarks on isolated GPU 1 (CUDA_VISIBLE_DEVICES=1):
  - spandrel: 4xRealWebPhoto_v4_dat2 & 4xNomosWebPhoto_RealPLKSR (downsampled 4x -> 2x)
  - pulse: Phips/PULSE 2x CC0 residual CNN
  - kandinsky: Kandinsky ImageSR 2.0 (BF16 / INT8-ConvRot, x2)
  - flashvsr: FlashVSR v1.1 (tiny TCDecoder & full Wan2.1 VAE, x2 video)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

FFMPEG = "/home/hp_local_llm/.local/bin/ffmpeg"
ROOT = Path("/srv/models/videogen-3090-lab")
MODELS = ROOT / "models"


def _mks_1d(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    return torch.where(
        ax <= 0.5,
        17 / 16 - (7 / 4) * ax**2,
        torch.where(
            ax <= 1.5,
            0.25 * (4 * ax**2 - 11 * ax + 7),
            torch.where(ax <= 2.5, -0.125 * (ax - 2.5) ** 2, torch.zeros_like(ax)),
        ),
    )


class _MKS2013Base(nn.Module):
    def __init__(self, channels: int = 3, upscale: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.upscale = upscale
        offsets = torch.arange(-2, 3, dtype=torch.float32)
        w = torch.empty(channels * upscale**2, 1, 5, 5)
        for c in range(channels):
            for py in range(upscale):
                for px in range(upscale):
                    wy = _mks_1d((py + 0.5) / upscale - 0.5 - offsets)
                    wx = _mks_1d((px + 0.5) / upscale - 0.5 - offsets)
                    w[c * upscale**2 + py * upscale + px, 0] = torch.outer(wy, wx)
        self.register_buffer("weight", w, persistent=False)
        self.shuffle = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (2, 2, 2, 2), mode="replicate")
        return self.shuffle(F.conv2d(x, self.get_buffer("weight"), groups=self.channels))


class _PulseBlock(nn.Module):
    def __init__(self, dim: int = 48) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class PulseNet(nn.Module):
    """Minimal self-contained Phips/PULSE 2x inference module."""

    def __init__(self, dim: int = 48, n_blocks: int = 8, upscale: int = 2) -> None:
        super().__init__()
        self.base = _MKS2013Base(3, upscale)
        self.stem = nn.Conv2d(3, dim, 3, padding=1, bias=False)
        self.body = nn.Sequential(*[_PulseBlock(dim) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.Conv2d(dim, 3 * upscale**2, 3, padding=1, bias=True),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        return (self.base(x) + self.head(feat + self.body(feat))).clamp(0.0, 1.0)


def tiled_sr_2d(
    fn,
    x: torch.Tensor,
    model_scale: int,
    target_scale: int = 2,
    tile: int = 512,
    overlap: int = 32,
) -> torch.Tensor:
    """Tile a 4D (B, 3, H, W) tensor smoothly, then downscale if model_scale != target_scale."""
    b, c, h, w = x.shape
    out_h, out_w = h * model_scale, w * model_scale
    if h <= tile and w <= tile:
        y = fn(x)
    else:
        y = torch.zeros((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        weight = torch.zeros((1, 1, out_h, out_w), device=x.device, dtype=x.dtype)
        step = tile - overlap
        ys = sorted({min(i, h - tile) for i in range(0, h, step)}) if h > tile else [0]
        xs = sorted({min(j, w - tile) for j in range(0, w, step)}) if w > tile else [0]
        for yy in ys:
            for xx in xs:
                ye, xe = min(yy + tile, h), min(xx + tile, w)
                patch = fn(x[:, :, yy:ye, xx:xe])
                y[:, :, yy * model_scale : ye * model_scale, xx * model_scale : xe * model_scale] += patch
                weight[:, :, yy * model_scale : ye * model_scale, xx * model_scale : xe * model_scale] += 1.0
        y = y / weight.clamp_min(1.0)

    if model_scale != target_scale:
        y = F.interpolate(y.float(), size=(h * target_scale, w * target_scale), mode="bicubic", align_corners=False, antialias=True)
    return y.clamp(0.0, 1.0)


def read_video_rgb(path: Path) -> Tuple[np.ndarray, float]:
    import av
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate or 24.0)
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return np.stack(frames, axis=0), fps


def write_video_with_audio(frames_rgb: np.ndarray, out_path: Path, src_audio_mp4: Path, fps: float) -> None:
    t, h, w, _ = frames_rgb.shape
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-i", str(src_audio_mp4), "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest", str(out_path),
    ]
    proc = subprocess.run(cmd, input=frames_rgb.tobytes(), check=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed for {out_path}")


def load_img_tensor(path: Path, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def save_img_tensor(t: torch.Tensor, path: Path) -> None:
    arr = (t.squeeze(0).permute(1, 2, 0).detach().float().cpu().clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def run_spandrel_or_pulse(algo: str, media: str, inp: Path, out: Path, warm: bool, target_scale: int) -> None:
    import spandrel
    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # DAT-2 (4xRealWebPhoto_v4_dat2) overflows FP16 (producing NaN/black); bfloat16 keeps full FP32 exponent range on sm_86
    dtype = torch.bfloat16 if algo == "dat2" else torch.float16
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    if algo == "pulse2x":
        net = PulseNet(dim=48, n_blocks=8, upscale=2).to(device=device, dtype=dtype).eval()
        sd = load_file(str(MODELS / "upscale_models" / "2x_pulse.safetensors"))
        net.load_state_dict(sd, strict=True)
        model_scale = 2
    else:
        ckpt = "4xRealWebPhoto_v4_dat2.safetensors" if algo == "dat2" else "4xNomosWebPhoto_RealPLKSR.safetensors"
        desc = spandrel.ModelLoader(device=device).load_from_file(str(MODELS / "upscale_models" / ckpt))
        net = desc.model.to(device=device, dtype=dtype).eval()
        model_scale = int(desc.scale)
    t_load = time.perf_counter() - t0

    def run_once():
        with torch.inference_mode():
            if media == "image":
                x = load_img_tensor(inp, device, dtype)
                y = tiled_sr_2d(net, x, model_scale=model_scale, target_scale=target_scale, tile=512, overlap=32)
                torch.cuda.synchronize()
                return y
            frames, fps = read_video_rgb(inp)
            out_frames = []
            for i in range(0, len(frames), 4):
                chunk = torch.from_numpy(frames[i : i + 4].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
                y = tiled_sr_2d(net, chunk, model_scale=model_scale, target_scale=target_scale, tile=512, overlap=32)
                arr = (y.permute(0, 2, 3, 1).float().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                out_frames.append(arr)
            torch.cuda.synchronize()
            return np.concatenate(out_frames, axis=0), fps

    t_c0 = time.perf_counter()
    res = run_once()
    t_cold = time.perf_counter() - t_c0

    t_warm = t_cold
    if warm:
        torch.cuda.reset_peak_memory_stats(device)
        t_w0 = time.perf_counter()
        res = run_once()
        t_warm = time.perf_counter() - t_w0

    if media == "image":
        save_img_tensor(res, out)
    else:
        write_video_with_audio(res[0], out, inp, res[1])
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[{algo}:{media}] load={t_load:.3f}s cold={t_cold:.3f}s warm={t_warm:.3f}s torch_peak_vram={peak_gib:.2f}GiB out={out}")


def run_kandinsky(algo: str, inp: Path, out: Path, warm: bool, target_scale: int) -> None:
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from kandinsky_image_sr.png import save_png
    from kandinsky_image_sr.quantization import load_quantized_pipeline

    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    bundle = str(MODELS / "kandinsky-imagesr2")
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    if algo == "kandinsky_w4a8":
        pipe = load_quantized_pipeline(bundle, MODELS / "kandinsky-imagesr2" / "Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors", device)
    elif algo == "kandinsky_int8":
        pipe = load_quantized_pipeline(bundle, MODELS / "kandinsky-imagesr2" / "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", device)
    else:
        pipe = KandinskyImageSRPipeline.from_pretrained(bundle, dtype=torch.bfloat16).to(device)
    t_load = time.perf_counter() - t0

    def infer():
        torch.manual_seed(42)
        with torch.inference_mode():
            img = pipe(str(inp), upscale_factor=target_scale, creativity=2).images[0]
            torch.cuda.synchronize()
            return img

    t_c0 = time.perf_counter()
    img = infer()
    t_cold = time.perf_counter() - t_c0

    t_warm = t_cold
    if warm:
        torch.cuda.reset_peak_memory_stats(device)
        t_w0 = time.perf_counter()
        img = infer()
        t_warm = time.perf_counter() - t_w0

    out.parent.mkdir(parents=True, exist_ok=True)
    save_png(img, out)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[{algo}] load={t_load:.3f}s cold={t_cold:.3f}s warm={t_warm:.3f}s size={img.size} torch_peak_vram={peak_gib:.2f}GiB out={out}")


def run_flashvsr(mode: str, inp: Path, out: Path, scale: int) -> None:
    sys.path.insert(0, str(ROOT / "custom_nodes"))
    import importlib
    fv = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.nodes")

    frames_np, fps = read_video_rgb(inp)
    frames_t = torch.from_numpy(frames_np.astype(np.float32) / 255.0)  # (T, H, W, 3)

    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    pipe = fv.init_pipeline("FlashVSR-v1.1", mode, "cuda:0", torch.float16)
    t_load = time.perf_counter() - t0

    t_c0 = time.perf_counter()
    with torch.inference_mode():
        y_t = fv.flashvsr(pipe, frames_t, scale, True, False, False, 256, 24, False, 2.0, 3.0, 11, 42, False)
        torch.cuda.synchronize()
    t_infer = time.perf_counter() - t_c0

    out_np = (y_t.float().cpu().clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    write_video_with_audio(out_np, out, inp, fps)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[flashvsr:{mode}] load={t_load:.3f}s infer={t_infer:.3f}s shape={out_np.shape} torch_peak_vram={peak_gib:.2f}GiB out={out}")


def run_dat2_artegra_dehalo(inp: Path, out: Path, warm: bool, target_scale: int) -> None:
    """Run Artegra v6 Stage-0 (4xRealWebPhoto_v4_dat2) + v6 edge3f Halo Reduction (v4finish_halo)."""
    import spandrel
    sys.path.insert(0, str(ROOT / "custom_nodes"))
    import importlib
    halo_mod = importlib.import_module("claude_creative.v4finish_halo")
    sys.path.insert(0, str(ROOT / "engines" / "STUDIO-ARTEGRA" / "artegra-enhancer"))
    from engine import controls, fast_recipe, graph_v5t, turbo_recipe

    # Quick graph-builder sanity self-check against STUDIO-ARTEGRA v6 turbo + halo_reduction
    with Image.open(inp) as im:
        iw, ih = im.size
    params, _ = controls.resolve({"preset": "Default", "scale": target_scale, "mode": "fast"})
    bg, binfo = fast_recipe.recipe()["build"]("lab_in.png", iw, ih, dict(params), "lab", f=target_scale, s=2, live_preview=None)
    tg, _ = turbo_recipe.transform(bg, binfo, look="Default")
    hg = graph_v5t.apply_halo_reduction(tg, dehalo="edge3f")
    fin_node = next(n for n in hg.values() if n["class_type"] == "ClaudeV4Finish")
    assert fin_node["inputs"].get("dehalo") == "edge3f"

    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dtype = torch.bfloat16
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    desc = spandrel.ModelLoader(device=device).load_from_file(str(MODELS / "upscale_models" / "4xRealWebPhoto_v4_dat2.safetensors"))
    net = desc.model.to(device=device, dtype=dtype).eval()
    model_scale = int(desc.scale)
    t_load = time.perf_counter() - t0

    src_pil = Image.open(inp).convert("RGB")
    pre_hwc = np.array(src_pil, dtype=np.float32) / 255.0
    init_hwc = np.array(src_pil.resize((iw * target_scale, ih * target_scale), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    def infer():
        with torch.inference_mode():
            x = load_img_tensor(inp, device, dtype)
            y = tiled_sr_2d(net, x, model_scale=model_scale, target_scale=target_scale, tile=512, overlap=32)
            torch.cuda.synchronize()
        y_hwc = y.squeeze(0).permute(1, 2, 0).detach().float().cpu().clamp(0.0, 1.0).numpy()
        assert y_hwc.mean() > 0.01, f"Unexpected black/NaN output from DAT-2: mean={y_hwc.mean()}"
        # Apply STUDIO-ARTEGRA v6.0 edge3f Halo Reduction clamp (structure-tensor edge clamp + opponent chroma clamp)
        return halo_mod.v4_finish_halo(
            y_hwc, y_hwc, init_hwc, pre_hwc,
            smooth=(0.2, 0.5), islands=True, chroma_clamp=True,
            keep_blacks="render", clamp="agree5", lf="hybmin", glow="skygaps",
        )

    t_c0 = time.perf_counter()
    res = infer()
    t_cold = time.perf_counter() - t_c0
    t_warm = t_cold
    if warm:
        torch.cuda.reset_peak_memory_stats(device)
        t_w0 = time.perf_counter()
        res = infer()
        t_warm = time.perf_counter() - t_w0

    arr = (np.clip(res, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[dat2_artegra_dehalo] load={t_load:.3f}s cold={t_cold:.3f}s warm={t_warm:.3f}s torch_peak_vram={peak_gib:.2f}GiB out={out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone RTX 3090 upscaler benchmark runner.")
    ap.add_argument("--algo", required=True, choices=["dat2", "dat2_artegra_dehalo", "realplksr", "pulse2x", "kandinsky_bf16", "kandinsky_int8", "kandinsky_w4a8", "flashvsr_tiny", "flashvsr_full"])
    ap.add_argument("--media", default="image", choices=["image", "video"])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--warm", action="store_true")
    args = ap.parse_args()

    if args.algo == "dat2_artegra_dehalo":
        run_dat2_artegra_dehalo(args.input, args.output, args.warm, args.scale)
    elif args.algo in ("dat2", "realplksr", "pulse2x"):
        run_spandrel_or_pulse(args.algo, args.media, args.input, args.output, args.warm, args.scale)
    elif args.algo.startswith("kandinsky_"):
        run_kandinsky(args.algo, args.input, args.output, args.warm, args.scale)
    elif args.algo.startswith("flashvsr_"):
        mode = "tiny" if args.algo == "flashvsr_tiny" else "full"
        run_flashvsr(mode, args.input, args.output, args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
