#!/usr/bin/env python3
"""GPU 1 5-prompt quality validation suite: FLUX.2 (Q8_0 vs BF16) + MiniMax-H3 (Spark+Tea vs Dense)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List

import lpips
import open_clip
import torch
import torch.nn.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18

ROOT = pathlib.Path("/srv/models/videogen-3090-lab")
BENCH_DIR = pathlib.Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from quality_eval import (
    compute_clip_metrics,
    compute_lpips_mean,
    compute_spatial_temporal,
    decode_video_rgb,
    ffmpeg_video_fr,
    load_image_rgb,
    r3d18_embedding,
)

PROMPTS: List[Dict[str, str]] = [
    {
        "id": "portrait",
        "text": "Close-up editorial portrait of a smiling woman in warm golden hour sunlight, natural skin pores, shallow depth of field, 85mm lens",
    },
    {
        "id": "neon_sign",
        "text": "Rainy cyberpunk alley with glowing Japanese neon signage reading OPEN 24H, sharp typography reflections on wet metal, cinematic lighting",
    },
    {
        "id": "architecture",
        "text": "Modern minimalist glass and concrete museum facade under crisp overcast sky, clean architectural lines, realistic reflections",
    },
    {
        "id": "fast_motion",
        "text": "A cinematic slow-motion tracking shot of a red sports car drifting through rain-soaked neon Tokyo streets at night, wet asphalt reflections, volumetric fog, 35mm film grain",
    },
    {
        "id": "tabletop",
        "text": "Minimalist studio product shot of a matte black ceramic espresso cup on warm oak table, soft window light, crisp steam wisps",
    },
]

ED_CLI = ROOT / "engines" / "edge-dit.cpp" / "build-cuda" / "bin" / "ed-cli"
TELA_CLI = ROOT / "engines" / "tela-v0.5.20" / "bin" / "tela"
KLEIN_BF16 = pathlib.Path("/srv/models/hard-pro-content/comfyui/app/models/diffusion_models/flux-2-klein-4b.safetensors")
KLEIN_Q8 = ROOT / "models" / "gguf" / "flux-2-klein-4b-q8_0.gguf"
QWEN_LLM = pathlib.Path("/srv/models/hard-pro-content/comfyui/app/models/text_encoders/qwen_3_4b.safetensors")
FLUX_VAE = pathlib.Path("/srv/models/hard-pro-content/comfyui/app/models/vae/flux2-vae.safetensors")


def _summarize(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and r[k] is not None]
        if vals:
            out[k] = {
                "mean": round(sum(vals) / len(vals), 5),
                "min": round(min(vals), 5),
                "max": round(max(vals), 5),
            }
    return out


def _run_cmd(cmd: List[str], env: dict[str, str]) -> float:
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return round(time.monotonic() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/multiprompt_eval"))
    ap.add_argument("--out-json", type=pathlib.Path, default=ROOT / "logs" / "multiprompt_quality.json")
    ap.add_argument("--video-frames", type=int, default=39)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.setdefault("CUDA_VISIBLE_DEVICES", "GPU-e90cf1fc-81b5-35eb-7366-54f3b9c9afc3")
    env["PATH"] = f"/home/hp_local_llm/.local/bin:{env.get('PATH', '')}"
    env["TELA_MODELS"] = str(ROOT / "models" / "tela")
    env["TELA_CACHE"] = str(ROOT / "cache_v0520")
    env["TELA_OVERWRITE"] = "1"

    # 1. Generate 5 image pairs (FLUX.2-Klein-4B BF16 vs GGUF Q8_0) + 5 video pairs (MiniMax-H3 Dense vs Spark+Tea)
    img_jobs: List[Dict[str, Any]] = []
    vid_jobs: List[Dict[str, Any]] = []

    for item in PROMPTS:
        pid = item["id"]
        ptext = item["text"]
        pfile = args.work_dir / f"{pid}.txt"
        pfile.write_text(ptext, encoding="utf-8")

        bf16_png = args.work_dir / f"{pid}_klein_bf16.png"
        q8_png = args.work_dir / f"{pid}_klein_q8.png"
        t_bf16 = _run_cmd(
            [
                str(ED_CLI), "--backend", "cuda",
                "--diffusion-model", str(KLEIN_BF16),
                "--llm", str(QWEN_LLM),
                "--vae", str(FLUX_VAE),
                "--prompt", ptext,
                "-W", "1024", "-H", "1024", "--steps", "4", "--cfg-scale", "1.0", "-s", "42",
                "--type", "preserve", "-o", str(bf16_png),
            ],
            env,
        )
        t_q8 = _run_cmd(
            [
                str(ED_CLI), "--backend", "cuda",
                "--diffusion-model", str(KLEIN_Q8),
                "--llm", str(QWEN_LLM),
                "--vae", str(FLUX_VAE),
                "--prompt", ptext,
                "-W", "1024", "-H", "1024", "--steps", "4", "--cfg-scale", "1.0", "-s", "42",
                "-o", str(q8_png),
            ],
            env,
        )
        img_jobs.append({"id": pid, "prompt": ptext, "bf16": bf16_png, "q8": q8_png, "bf16_s": t_bf16, "q8_s": t_q8})
        print(f"[img:{pid}] bf16={t_bf16}s q8={t_q8}s", flush=True)

        dense_mp4 = args.work_dir / f"{pid}_h3_dense.mp4"
        spark_mp4 = args.work_dir / f"{pid}_h3_spark_tea.mp4"
        t_dense = _run_cmd(
            [
                str(TELA_CLI), "render",
                "--checkpoint", "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "--quant", "dit=int8", "--quant", "vae-video-dec=int8",
                "--lora", "none", "--sampler", "euler", "--cfg", "1.0", "--steps", "25", "--shift", "6/3",
                "--size", "832x480", "--frames", str(args.video_frames), "--audio", "generate", "--seed", "42",
                "--spark", "off",
                "--prompt", f"@{pfile}", "-o", str(dense_mp4),
            ],
            env,
        )
        t_spark = _run_cmd(
            [
                str(TELA_CLI), "render",
                "--checkpoint", "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "--quant", "dit=int8", "--quant", "vae-video-dec=int8",
                "--lora", "none", "--sampler", "euler", "--cfg", "1.0", "--steps", "25", "--shift", "6/3",
                "--size", "832x480", "--frames", str(args.video_frames), "--audio", "generate", "--seed", "42",
                "--spark", "on", "--spark-topk", "0.15", "--spark-warmup", "0.12",
                "--step-cache", "tea", "--step-cache-thresh", "0.30",
                "--prompt", f"@{pfile}", "-o", str(spark_mp4),
            ],
            env,
        )
        vid_jobs.append({"id": pid, "prompt": ptext, "dense": dense_mp4, "spark": spark_mp4, "dense_s": t_dense, "spark_s": t_spark})
        print(f"[vid:{pid}] dense={t_dense}s spark_tea={t_spark}s", flush=True)

    # 2. Compute perceptual metrics on GPU 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    r3d = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    r3d.fc = torch.nn.Identity()
    r3d = r3d.to(device).eval()

    img_results: List[Dict[str, Any]] = []
    for job in img_jobs:
        with torch.no_grad():
            text_emb = F.normalize(clip_model.encode_text(tokenizer([job["prompt"]]).to(device)), dim=-1)
        arr_bf16 = load_image_rgb(job["bf16"])
        arr_q8 = load_image_rgb(job["q8"])
        fr = ffmpeg_video_fr(job["q8"], job["bf16"], include_vmaf=False)
        fr["lpips_alex"] = compute_lpips_mean(lpips_fn, arr_q8[None, ...], arr_bf16[None, ...], device)
        clip_q8 = compute_clip_metrics(clip_model, c_mean, c_std, text_emb, arr_q8[None, ...], device)
        clip_bf16 = compute_clip_metrics(clip_model, c_mean, c_std, text_emb, arr_bf16[None, ...], device)
        sp_q8 = compute_spatial_temporal(arr_q8[None, ...])
        sp_bf16 = compute_spatial_temporal(arr_bf16[None, ...])
        img_results.append({
            "id": job["id"],
            "bf16_s": job["bf16_s"],
            "q8_s": job["q8_s"],
            **fr,
            "clip_q8": clip_q8["clip_score"],
            "clip_bf16": clip_bf16["clip_score"],
            "laplacian_q8": sp_q8["laplacian_var"],
            "laplacian_bf16": sp_bf16["laplacian_var"],
        })

    vid_results: List[Dict[str, Any]] = []
    for job in vid_jobs:
        with torch.no_grad():
            text_emb = F.normalize(clip_model.encode_text(tokenizer([job["prompt"]]).to(device)), dim=-1)
        f_dense = decode_video_rgb(job["dense"])
        f_spark = decode_video_rgb(job["spark"])
        fr = ffmpeg_video_fr(job["spark"], job["dense"], include_vmaf=True)
        fr["lpips_alex"] = compute_lpips_mean(lpips_fn, f_spark, f_dense, device)
        emb_d = r3d18_embedding(r3d, f_dense, device)
        emb_s = r3d18_embedding(r3d, f_spark, device)
        fr["r3d18_cos_dist"] = round(1.0 - float(F.cosine_similarity(emb_s.unsqueeze(0), emb_d.unsqueeze(0)).item()), 5)
        nr_s = compute_clip_metrics(clip_model, c_mean, c_std, text_emb, f_spark, device)
        nr_d = compute_clip_metrics(clip_model, c_mean, c_std, text_emb, f_dense, device)
        st_s = compute_spatial_temporal(f_spark)
        st_d = compute_spatial_temporal(f_dense)
        vid_results.append({
            "id": job["id"],
            "dense_s": job["dense_s"],
            "spark_tea_s": job["spark_s"],
            **fr,
            "clip_spark_tea": nr_s["clip_score"],
            "clip_dense": nr_d["clip_score"],
            "subj_spark_tea": nr_s.get("subject_consistency"),
            "subj_dense": nr_d.get("subject_consistency"),
            "flicker_spark_tea": st_s.get("temporal_flicker"),
            "flicker_dense": st_d.get("temporal_flicker"),
        })

    payload = {
        "_meta": {
            "prompts": len(PROMPTS),
            "video_size": "832x480",
            "video_frames": args.video_frames,
            "video_steps": 25,
            "image_size": "1024x1024",
            "image_steps": 4,
            "seed": 42,
        },
        "summary": {
            "flux2_q8_vs_bf16": _summarize(img_results, ["ssim", "psnr_db", "lpips_alex", "clip_q8", "clip_bf16"]),
            "minimax_h3_spark_tea_vs_dense": _summarize(
                vid_results,
                ["ssim", "psnr_db", "vmaf", "lpips_alex", "r3d18_cos_dist", "clip_spark_tea", "clip_dense", "subj_spark_tea", "subj_dense"],
            ),
        },
        "prompts": PROMPTS,
        "image_pairs": img_results,
        "video_pairs": vid_results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_JSON=" + json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
