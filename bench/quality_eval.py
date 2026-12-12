#!/usr/bin/env python3
"""GPU 1 perceptual quality audit: VMAF, SSIM, PSNR, LPIPS, CLIP, VBench-style metrics & r3d_18 distance."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

import av
import lpips
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.video import R3D_18_Weights, r3d_18


FFMPEG = "/home/hp_local_llm/.local/bin/ffmpeg"
OUT = pathlib.Path("/srv/models/videogen-3090-lab/outputs")


def decode_video_rgb(path: pathlib.Path, max_frames: int | None = None) -> np.ndarray:
    """Return uint8 RGB frames of shape (T, H, W, 3)."""
    c = av.open(str(path))
    frames = []
    for frame in c.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
        if max_frames and len(frames) >= max_frames:
            break
    c.close()
    return np.stack(frames, axis=0)


def load_image_rgb(path: pathlib.Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def ffmpeg_video_fr(dist: pathlib.Path, ref: pathlib.Path, include_vmaf: bool = True) -> Dict[str, float]:
    """Compute SSIM, PSNR and VMAF via ffmpeg libvmaf/ssim/psnr."""
    metrics: Dict[str, float] = {}
    filter_parts = "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];[d][r]ssim;[d][r]psnr"
    vmaf_json = None
    if include_vmaf:
        tf = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tf.close()
        vmaf_json = pathlib.Path(tf.name)
        cmd = [
            FFMPEG,
            "-y",
            "-i",
            str(dist),
            "-i",
            str(ref),
            "-lavfi",
            (
                "[0:v]setpts=PTS-STARTPTS,split=3[d1][d2][d3];"
                "[1:v]setpts=PTS-STARTPTS,split=3[r1][r2][r3];"
                "[d1][r1]ssim;"
                "[d2][r2]psnr;"
                f"[d3][r3]libvmaf=log_fmt=json:log_path={vmaf_json}:n_threads=16"
            ),
            "-f",
            "null",
            "-",
        ]
    else:
        cmd = [
            FFMPEG,
            "-y",
            "-i",
            str(dist),
            "-i",
            str(ref),
            "-lavfi",
            (
                "[0:v]setpts=PTS-STARTPTS,split=2[d1][d2];"
                "[1:v]setpts=PTS-STARTPTS,split=2[r1][r2];"
                "[d1][r1]ssim;"
                "[d2][r2]psnr"
            ),
            "-f",
            "null",
            "-",
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stderr = res.stderr
    m_ssim = re.search(r"SSIM\s+.*?All:([0-9.]+)", stderr)
    m_psnr = re.search(r"PSNR\s+.*?average:([0-9.]+|inf)", stderr)
    if m_ssim:
        metrics["ssim"] = round(float(m_ssim.group(1)), 5)
    if m_psnr:
        val = 100.0 if m_psnr.group(1) == "inf" else float(m_psnr.group(1))
        metrics["psnr_db"] = round(val, 3)
    if vmaf_json is not None and vmaf_json.exists():
        data = json.loads(vmaf_json.read_text(encoding="utf-8"))
        metrics["vmaf"] = round(float(data["pooled_metrics"]["vmaf"]["mean"]), 3)
        vmaf_json.unlink(missing_ok=True)
    return metrics


def np_to_lpips_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32) / 127.5 - 1.0
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def compute_lpips_mean(lpips_fn: lpips.LPIPS, dist_frames: np.ndarray, ref_frames: np.ndarray, device: torch.device) -> float:
    n = min(len(dist_frames), len(ref_frames))
    vals: List[float] = []
    bs = 8
    for i in range(0, n, bs):
        d = np_to_lpips_tensor(dist_frames[i : i + bs], device)
        r = np_to_lpips_tensor(ref_frames[i : i + bs], device)
        scores = lpips_fn(d, r).view(-1).tolist()
        vals.extend(float(x) for x in scores)
    return round(float(sum(vals) / max(1, len(vals))), 5)


@torch.no_grad()
def compute_clip_metrics(
    clip_model: Any,
    preprocess_mean: torch.Tensor,
    preprocess_std: torch.Tensor,
    text_emb: torch.Tensor,
    frames: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Compute CLIP text alignment and VBench subject consistency."""
    embs: List[torch.Tensor] = []
    for i in range(0, len(frames), 16):
        batch = torch.from_numpy(frames[i : i + 16]).to(device=device, dtype=torch.float32) / 255.0
        batch = batch.permute(0, 3, 1, 2)
        batch = F.interpolate(batch, size=(224, 224), mode="bicubic", align_corners=False)
        batch = (batch - preprocess_mean) / preprocess_std
        feat = F.normalize(clip_model.encode_image(batch), dim=-1)
        embs.append(feat)
    all_emb = torch.cat(embs, dim=0)
    clip_align = float((all_emb @ text_emb.T).mean().item()) * 100.0

    out: Dict[str, float] = {"clip_score": round(clip_align, 3)}
    if len(all_emb) >= 2:
        sim_first = (all_emb[1:] * all_emb[0:1]).sum(dim=-1)
        sim_prev = (all_emb[1:] * all_emb[:-1]).sum(dim=-1)
        subj = float((0.5 * (sim_first + sim_prev)).mean().item())
        out["subject_consistency"] = round(subj, 5)
    return out


def compute_spatial_temporal(frames: np.ndarray) -> Dict[str, float]:
    """Laplacian sharpness and VBench temporal flickering / motion energy."""
    f32 = frames.astype(np.float32)
    luma = 0.299 * f32[..., 0] + 0.587 * f32[..., 1] + 0.114 * f32[..., 2]
    t_luma = torch.from_numpy(luma).unsqueeze(1)
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3)
    lap = F.conv2d(t_luma, kernel, padding=0)
    sharpness = float(lap.var(dim=(1, 2, 3)).mean().item())
    out = {"laplacian_var": round(sharpness, 2)}
    if len(frames) >= 2:
        diffs = np.abs(f32[1:] - f32[:-1]) / 255.0
        motion = float(diffs.mean())
        out["temporal_flicker"] = round(1.0 - motion, 5)
        out["motion_energy"] = round(motion, 5)
    return out


@torch.no_grad()
def r3d18_embedding(r3d: torch.nn.Module, frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """Extract Kinetics-400 R3D-18 512-d video feature embedding on evenly sampled 16 frames."""
    idx = np.linspace(0, len(frames) - 1, num=min(16, len(frames)), dtype=int)
    clip = torch.from_numpy(frames[idx]).to(device=device, dtype=torch.float32) / 255.0
    # (T, H, W, 3) -> (1, 3, T, H, W)
    clip = clip.permute(3, 0, 1, 2).unsqueeze(0)
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    b, c, t, h, w = clip.shape
    clip_2d = F.interpolate(clip.permute(0, 2, 1, 3, 4).reshape(t, c, h, w), size=(112, 112), mode="bilinear", align_corners=False)
    clip = clip_2d.reshape(b, t, c, 112, 112).permute(0, 2, 1, 3, 4)
    clip = (clip - mean) / std
    feat = r3d(clip).squeeze(0)
    return feat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", default="/srv/models/videogen-3090-lab/bench/prompt.txt")
    ap.add_argument("--out-json", default="/srv/models/videogen-3090-lab/logs/quality_metrics.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompt = pathlib.Path(args.prompt_file).read_text(encoding="utf-8").strip()

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        text_tokens = tokenizer([prompt]).to(device)
        text_emb = F.normalize(clip_model.encode_text(text_tokens), dim=-1)

    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    r3d = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    r3d.fc = torch.nn.Identity()
    r3d = r3d.to(device).eval()

    video_pairs: List[Tuple[str, str, pathlib.Path, pathlib.Path]] = [
        ("h3_v0520_spark_tea_vs_dense", "MiniMax-H3", OUT / "tela_v0520_h3_spark_tea.mp4", OUT / "tela_v0520_h3_dense.mp4"),
        ("h3_v0520_6gb_vs_dense", "MiniMax-H3", OUT / "tela_v0520_h3_6gb_stream.mp4", OUT / "tela_v0520_h3_dense.mp4"),
        ("h3_v0520_serve42_vs_dense", "MiniMax-H3", OUT / "tela_v0520_serve_seed42.mp4", OUT / "tela_v0520_h3_dense.mp4"),
        ("h3_v0520_dense_vs_v0518_dense", "MiniMax-H3", OUT / "tela_v0520_h3_dense.mp4", OUT / "tela_h3_73f_dense.mp4"),
        ("h3_comfy_sage_vs_sdpa", "MiniMax-H3", OUT / "comfy_sage" / "sage_h3_73f_00001_.mp4", OUT / "comfy" / "h3_73f_00001_.mp4"),
        ("wan5b_comfy_sage_vs_sdpa", "Wan2.2-5B", OUT / "comfy_sage" / "sage_wan5b_00001_.mp4", OUT / "comfy" / "wan5b_00001_.mp4"),
        ("wan5b_sdcpp_easycache_vs_fa", "Wan2.2-5B", OUT / "sdcpp_wan5b_easycache.avi", OUT / "sdcpp_wan5b_fa.avi"),
        ("wana14b_lightx2v_4step_vs_20step", "Wan2.2-A14B", OUT / "comfy_sage" / "sage_wana14b_4step_cold_00001_.mp4", OUT / "comfy_sage" / "sage_wana14b_20_00001_.mp4"),
    ]

    image_pairs: List[Tuple[str, str, pathlib.Path, pathlib.Path]] = [
        ("klein_comfy_sage_vs_sdpa", "FLUX.2-Klein-4B", OUT / "comfy_sage" / "sage_klein_cold_00001_.png", OUT / "comfy" / "klein_cold_00001_.png"),
        ("klein_edgedit_q8_vs_bf16", "FLUX.2-Klein-4B", OUT / "edgedit_klein_gguf_q8.png", OUT / "edgedit_klein_preserve.png"),
        ("klein_sdcpp_vs_edgedit_bf16", "FLUX.2-Klein-4B", OUT / "sdcpp_klein_fa.png", OUT / "edgedit_klein_preserve.png"),
        ("zimg_comfy_sage_vs_sdpa", "Z-Image-Turbo", OUT / "comfy_sage" / "sage_zimg_cold_00001_.png", OUT / "comfy" / "zimg_cold_00001_.png"),
        ("zimg_nunchaku_int4_vs_comfy", "Z-Image-Turbo", OUT / "nunchaku_zimg_int4_cold.png", OUT / "comfy" / "zimg_cold_00001_.png"),
        ("zimg_sdcpp_fa_vs_nofa", "Z-Image-Turbo", OUT / "sdcpp_zimg_fa.png", OUT / "sdcpp_zimg_nofa.png"),
    ]

    all_videos = sorted({p for _, _, d, r in video_pairs for p in (d, r)}) + [OUT / "tela_h3_73f_spark_tea.mp4", OUT / "tela_h3_73f_6gb.mp4", OUT / "tela_v0520_serve_seed43.mp4"]
    all_images = sorted({p for _, _, d, r in image_pairs for p in (d, r)}) + [OUT / "nunchaku_zimg_int4_warm.png", OUT / "comfy_sage" / "sage_klein_warm_00001_.png"]

    vid_cache: Dict[pathlib.Path, np.ndarray] = {}
    r3d_cache: Dict[pathlib.Path, torch.Tensor] = {}
    no_ref_videos: List[Dict[str, Any]] = []
    for vp in all_videos:
        if not vp.exists():
            continue
        frames = decode_video_rgb(vp)
        vid_cache[vp] = frames
        r3d_cache[vp] = r3d18_embedding(r3d, frames, device)
        row: Dict[str, Any] = {"file": vp.name, "frames": len(frames), "size": f"{frames.shape[2]}x{frames.shape[1]}"}
        row.update(compute_clip_metrics(clip_model, c_mean, c_std, text_emb, frames, device))
        row.update(compute_spatial_temporal(frames))
        no_ref_videos.append(row)

    fr_videos: List[Dict[str, Any]] = []
    for pid, group, dist, ref in video_pairs:
        if dist not in vid_cache or ref not in vid_cache:
            continue
        row = {"id": pid, "group": group, "dist": dist.name, "ref": ref.name}
        row.update(ffmpeg_video_fr(dist, ref, include_vmaf=True))
        row["lpips_alex"] = compute_lpips_mean(lpips_fn, vid_cache[dist], vid_cache[ref], device)
        fd, fr = r3d_cache[dist], r3d_cache[ref]
        row["r3d18_cos_dist"] = round(1.0 - float(F.cosine_similarity(fd.unsqueeze(0), fr.unsqueeze(0)).item()), 5)
        row["r3d18_l2"] = round(float(torch.norm(fd - fr, p=2).item()), 3)
        fr_videos.append(row)

    img_cache: Dict[pathlib.Path, np.ndarray] = {}
    no_ref_images: List[Dict[str, Any]] = []
    for ip in all_images:
        if not ip.exists():
            continue
        arr = load_image_rgb(ip)
        img_cache[ip] = arr
        row = {"file": ip.name, "size": f"{arr.shape[1]}x{arr.shape[0]}"}
        row.update(compute_clip_metrics(clip_model, c_mean, c_std, text_emb, arr[None, ...], device))
        row.update(compute_spatial_temporal(arr[None, ...]))
        no_ref_images.append(row)

    fr_images: List[Dict[str, Any]] = []
    for pid, group, dist, ref in image_pairs:
        if dist not in img_cache or ref not in img_cache:
            continue
        row = {"id": pid, "group": group, "dist": dist.name, "ref": ref.name}
        row.update(ffmpeg_video_fr(dist, ref, include_vmaf=False))
        row["lpips_alex"] = compute_lpips_mean(lpips_fn, img_cache[dist][None, ...], img_cache[ref][None, ...], device)
        fr_images.append(row)

    payload = {
        "prompt": prompt,
        "models": {
            "lpips": "AlexNet (lpips 0.1.4)",
            "clip": "ViT-B-32 (laion2b_s34b_b79k)",
            "vmaf_ssim_psnr": "ffmpeg libvmaf/ssim/psnr",
            "video_feature_distance": "torchvision r3d_18 Kinetics-400 (single-prompt embedding distance; not 2048-clip FVD)",
        },
        "full_reference_videos": fr_videos,
        "full_reference_images": fr_images,
        "no_reference_videos": no_ref_videos,
        "no_reference_images": no_ref_images,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}: {len(fr_videos)} vid pairs, {len(fr_images)} img pairs, {len(no_ref_videos)} vids, {len(no_ref_images)} imgs")


if __name__ == "__main__":
    main()
