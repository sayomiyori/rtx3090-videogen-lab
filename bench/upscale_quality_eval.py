#!/usr/bin/env python3
"""GPU 1 upscaler quality evaluator: VMAF, PSNR, SSIM, LPIPS, CLIP, halo overshoot & flicker."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict

import av
import lpips
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

import quality_eval as qe

OUT_UP = pathlib.Path("/srv/models/videogen-3090-lab/outputs/upscale")


def compute_image_fr(dist_rgb: np.ndarray, ref_rgb: np.ndarray, lpips_fn: lpips.LPIPS, device: torch.device) -> Dict[str, float]:
    """Compute FR PSNR (dB), global SSIM, LPIPS (AlexNet), and 99th-pct edge-halo overshoot vs reference."""
    d = dist_rgb.astype(np.float32) / 255.0
    r = ref_rgb.astype(np.float32) / 255.0
    mse = float(np.mean((d - r) ** 2))
    psnr_db = 100.0 if mse < 1e-10 else round(10.0 * float(np.log10(1.0 / mse)), 3)

    # Luminance SSIM (windowed approximation via avg_pool2d on GPU)
    dt = torch.from_numpy(d).permute(2, 0, 1).unsqueeze(0).to(device)
    rt = torch.from_numpy(r).permute(2, 0, 1).unsqueeze(0).to(device)
    mu_d = F.avg_pool2d(dt, 11, 1, 5)
    mu_r = F.avg_pool2d(rt, 11, 1, 5)
    sig_d = F.avg_pool2d(dt * dt, 11, 1, 5) - mu_d * mu_d
    sig_r = F.avg_pool2d(rt * rt, 11, 1, 5) - mu_r * mu_r
    sig_dr = F.avg_pool2d(dt * rt, 11, 1, 5) - mu_d * mu_r
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_d * mu_r + c1) * (2 * sig_dr + c2)) / ((mu_d**2 + mu_r**2 + c1) * (sig_d + sig_r + c2))
    ssim_val = round(float(ssim_map.mean().item()), 5)

    lp = qe.compute_lpips_mean(lpips_fn, dist_rgb[None, ...], ref_rgb[None, ...], device)
    return {"psnr_db": psnr_db, "ssim": ssim_val, "lpips_alex": lp}


def compute_halo_index(up_rgb: np.ndarray, base_up_rgb: np.ndarray) -> float:
    """Measure edge ringing/halo intensity: mean excess local contrast vs smooth Lanczos 2x reference."""
    up_y = up_rgb.astype(np.float32).mean(axis=-1)
    bs_y = base_up_rgb.astype(np.float32).mean(axis=-1)
    # 3x3 max-min local contrast
    t_up = torch.from_numpy(up_y)[None, None, ...]
    t_bs = torch.from_numpy(bs_y)[None, None, ...]
    c_up = F.max_pool2d(t_up, 3, 1, 1) - (-F.max_pool2d(-t_up, 3, 1, 1))
    c_bs = F.max_pool2d(t_bs, 3, 1, 1) - (-F.max_pool2d(-t_bs, 3, 1, 1))
    overshoot = (c_up - c_bs).clamp_min(0.0)
    return round(float(torch.quantile(overshoot.flatten(), 0.99).item()), 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate upscaled outputs on GPU 1.")
    ap.add_argument("--manifest", type=pathlib.Path, required=True, help="JSON mapping category->list of records")
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with open("/srv/models/videogen-3090-lab/bench/prompt.txt", "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    with torch.no_grad():
        text_emb = F.normalize(clip_model.encode_text(tokenizer([prompt]).to(device)), dim=-1)
    cmean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    cstd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    report: Dict[str, Any] = {"videos": {}, "images": {}}

    ref_vid_832 = pathlib.Path(spec["ref_video_832"])
    ref_vid_frames = qe.decode_video_rgb(ref_vid_832)

    for item in spec.get("videos", []):
        name = item["id"]
        path = pathlib.Path(item["path"])
        if not path.exists():
            continue
        frames = qe.decode_video_rgb(path)
        rec: Dict[str, Any] = {
            "path": str(path),
            "frames": int(len(frames)),
            "resolution": f"{frames.shape[2]}x{frames.shape[1]}",
        }
        rec.update(qe.compute_spatial_temporal(frames))
        rec.update(qe.compute_clip_metrics(clip_model, cmean, cstd, text_emb, frames, device))
        if item.get("fr_vs_832") and frames.shape[1:3] == ref_vid_frames.shape[1:3]:
            rec.update(qe.ffmpeg_video_fr(path, ref_vid_832, include_vmaf=True))
            rec["lpips_alex"] = qe.compute_lpips_mean(lpips_fn, frames, ref_vid_frames, device)
        report["videos"][name] = rec
        print(f"VIDEO {name}: {rec}", flush=True)

    ref_img_1024 = qe.load_image_rgb(pathlib.Path(spec["ref_image_1024"]))
    lanczos_2048 = np.array(Image.fromarray(ref_img_1024).resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.uint8)

    for item in spec.get("images", []):
        name = item["id"]
        path = pathlib.Path(item["path"])
        if not path.exists():
            continue
        rgb = qe.load_image_rgb(path)
        rec = {"path": str(path), "resolution": f"{rgb.shape[1]}x{rgb.shape[0]}"}
        rec.update(qe.compute_spatial_temporal(rgb[None, ...]))
        rec.update(qe.compute_clip_metrics(clip_model, cmean, cstd, text_emb, rgb[None, ...], device))
        if item.get("fr_vs_1024") and rgb.shape[:2] == ref_img_1024.shape[:2]:
            rec.update(compute_image_fr(rgb, ref_img_1024, lpips_fn, device))
        if rgb.shape[:2] == (2048, 2048):
            rec["halo_p99_vs_lanczos"] = compute_halo_index(rgb, lanczos_2048)
        report["images"][name] = rec
        print(f"IMAGE {name}: {rec}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE:", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
