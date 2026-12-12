#!/usr/bin/env python3
"""Isolated ComfyUI HTTP API benchmark for Artegra Enhancer v6, native RelayVSR & SeedVR2.

Runs exclusively against an isolated ComfyUI instance on GPU 1 (port 8199).
Supports:
  - artegra_turbo: STUDIO-ARTEGRA v6 Turbo recipe (Hyper-SDXL 8-step non-CFG LoRA, 4+4 steps)
  - artegra_turbo_dehalo: v6 Turbo + Halo Reduction (dehalo='edge3f')
  - artegra_bolt: v6 Bolt fast recipe (Hyper-SDXL 8-step CFG LoRA)
  - comfy_relayvsr: native ComfyUI RelayVSR x2 video upscaler (73f)
  - comfy_seedvr2_3b: native ComfyUI SeedVR2 3B INT8 video/image upscaler
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from PIL import Image

COMFY_ROOT = Path("/srv/models/hard-pro-content/comfyui/app")
COMFY_INPUT = COMFY_ROOT / "input"
COMFY_OUTPUT = COMFY_ROOT / "output"
ARTEGRA_ROOT = Path("/srv/models/videogen-3090-lab/engines/STUDIO-ARTEGRA/artegra-enhancer")
OUT_DIR = Path("/srv/models/videogen-3090-lab/outputs/upscale")


def submit_and_wait(base_url: str, graph: dict, prefix: str, timeout_s: float = 900.0) -> tuple[float, Path]:
    cid = str(uuid.uuid4())
    payload = json.dumps({"prompt": graph, "client_id": cid}).encode("utf-8")
    t0 = time.perf_counter()
    req = urllib.request.Request(f"{base_url}/prompt", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        pid = json.loads(resp.read().decode("utf-8"))["prompt_id"]

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{base_url}/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid in hist:
            item = hist[pid]
            status = item.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error on {pid}: {json.dumps(status)[:1200]}")
            if status.get("completed", True):
                wall = time.perf_counter() - t0
                outs = []
                for node_out in item.get("outputs", {}).values():
                    for key in ("images", "videos", "gifs"):
                        for meta in node_out.get(key, []):
                            fn = meta["filename"]
                            sub = meta.get("subfolder", "")
                            p = (COMFY_OUTPUT / sub / fn) if sub else (COMFY_OUTPUT / fn)
                            if p.exists():
                                outs.append(p)
                if not outs:
                    raise RuntimeError(f"Prompt {pid} finished with no output files: {item}")
                return wall, outs[-1]
        time.sleep(0.25)
    raise TimeoutError(f"ComfyUI prompt {pid} exceeded {timeout_s}s")


def stage_input(src: Path) -> str:
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)
    dst = COMFY_INPUT / f"lab_{src.name}"
    shutil.copy2(src, dst)
    return dst.name


def build_artegra_graph(mode: str, input_path: Path, look: str = "Default", factor: int = 2) -> tuple[dict, str]:
    sys.path.insert(0, str(ARTEGRA_ROOT))
    from engine import controls, fast_recipe, graph_v5t, turbo_recipe

    with Image.open(input_path) as im:
        w, h = im.size
    # Ensure stage input guarantees rw, rh multiples of 8 (already true for 512/1024; compute cleanly)
    params, _ = controls.resolve({"preset": look, "scale": factor, "mode": "fast"})
    cname = stage_input(input_path)
    prefix = f"artegra_{mode}_{w}x{h}"

    # fast_recipe produces Bolt; turbo_recipe.transform upgrades Bolt -> Turbo P2
    fast_recipe.build_raw = getattr(fast_recipe, "build", None)
    r = fast_recipe.recipe()
    bolt_graph, info = r["build"](cname, w, h, dict(params), prefix, f=factor, s=2, live_preview=None)

    if mode == "bolt":
        graph = bolt_graph
    elif mode == "turbo":
        graph, _ = turbo_recipe.transform(bolt_graph, info, look=look)
    elif mode == "turbo_dehalo":
        turbo_g, _ = turbo_recipe.transform(bolt_graph, info, look=look)
        graph = graph_v5t.apply_halo_reduction(turbo_g, dehalo="edge3f")
    else:
        raise ValueError(f"Unknown artegra mode: {mode}")
    return graph, prefix


def build_comfy_relayvsr_video(video_path: Path, prefix: str) -> dict:
    cname = stage_input(video_path)
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": cname}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "relayvsr_x2_lightx2v_int8_convrot.safetensors", "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "relayvsr_flash_vae_x2_fp32.safetensors"}},
        "5": {"class_type": "RelayVSRConditioning", "inputs": {"model": ["3", 0], "images": ["2", 0]}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["5", 0], "negative": ["5", 0], "latent_image": ["5", 1],
            "seed": 42, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        }},
        "7": {"class_type": "VSRDecode", "inputs": {"vae": ["4", 0], "samples": ["6", 0], "images": ["2", 0], "detail": 1.0}},
        "8": {"class_type": "CreateVideo", "inputs": {"images": ["7", 0], "audio": ["2", 1], "fps": ["2", 2]}},
        "9": {"class_type": "SaveVideo", "inputs": {"video": ["8", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
    }


def build_comfy_seedvr2_graph(src_path: Path, media: str, prefix: str, scale: int = 2) -> dict:
    cname = stage_input(src_path)
    g = {
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "seedvr2_3b_int8_convrot.safetensors", "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"}},
    }
    if media == "video":
        g["1"] = {"class_type": "LoadVideo", "inputs": {"file": cname}}
        g["2"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}}
        img_ref, audio_ref, fps_ref = ["2", 0], ["2", 1], ["2", 2]
    else:
        g["1"] = {"class_type": "LoadImage", "inputs": {"image": cname}}
        img_ref = ["1", 0]

    g["5"] = {"class_type": "ImageScaleBy", "inputs": {"image": img_ref, "upscale_method": "lanczos", "scale_by": float(scale)}}
    g["6"] = {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["5", 0]}}
    g["7"] = {"class_type": "VAEEncodeTiled", "inputs": {"pixels": ["6", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}}
    if media == "video":
        g["7a"] = {"class_type": "SeedVR2TemporalChunk", "inputs": {"latent": ["7", 0], "temporal_overlap": 1, "chunking_mode": "auto"}}
        lat_cond_ref, lat_decode_src = ["7a", 0], ["9a", 0]
        g["9a"] = {"class_type": "SeedVR2TemporalMerge", "inputs": {"latents": ["9", 0], "temporal_overlap": ["7a", 1]}}
    else:
        lat_cond_ref, lat_decode_src = ["7", 0], ["9", 0]
    g["8"] = {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["3", 0], "vae_conditioning": lat_cond_ref}}
    g["9"] = {"class_type": "KSampler", "inputs": {
        "model": ["3", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": lat_cond_ref,
        "seed": 42, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
    }}
    g["10"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": lat_decode_src, "vae": ["4", 0], "tile_size": 512, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}}
    g["11"] = {"class_type": "SeedVR2PostProcessing", "inputs": {"images": ["10", 0], "original_resized_images": ["5", 0], "color_correction_method": "lab"}}
    if media == "video":
        g["12"] = {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": audio_ref, "fps": fps_ref}}
        g["13"] = {"class_type": "SaveVideo", "inputs": {"video": ["12", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}}
    else:
        g["12"] = {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": prefix}}
    return g


def build_comfy_zimage_creative(src_path: Path, prefix: str, scale: int = 2, stage1_model: str = "4xRealWebPhoto_v4_dat2.safetensors") -> dict:
    """ComfyUI native Z-Image-Turbo creative 2x upscale (stage-1 SR -> 2x -> Z-Image-Turbo denoise 0.33)."""
    cname = stage_input(src_path)
    with Image.open(src_path) as im:
        tw, th = im.size[0] * scale, im.size[1] * scale
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": cname}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": stage1_model}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScale", "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "width": tw, "height": th, "crop": "disabled"}},
        "5": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "6": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["5", 0], "shift": 3.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": "masterpiece, 8k, sharp micro-detail, natural textures, deep contrast"}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": ""}},
        "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["8", 0]}},
        "12": {"class_type": "KSampler", "inputs": {
            "model": ["6", 0], "positive": ["9", 0], "negative": ["10", 0], "latent_image": ["11", 0],
            "seed": 42, "steps": 5, "cfg": 1.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "beta", "denoise": 0.33,
        }},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["8", 0]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": prefix}},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ComfyUI upscaler & Artegra v6 benchmarks.")
    ap.add_argument("--task", required=True, choices=["artegra_bolt", "artegra_turbo", "artegra_turbo_dehalo", "comfy_relayvsr", "comfy_seedvr2_3b", "comfy_zimage_creative"])
    ap.add_argument("--media", default="image", choices=["image", "video"])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8199")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--stage1-model", default="4xRealWebPhoto_v4_dat2.safetensors")
    args = ap.parse_args()

    if args.task.startswith("artegra_"):
        mode = args.task.replace("artegra_", "")
        graph, prefix = build_artegra_graph(mode, args.input, factor=args.scale)
    elif args.task == "comfy_relayvsr":
        prefix = f"comfy_relayvsr_{args.input.stem}"
        graph = build_comfy_relayvsr_video(args.input, prefix)
    elif args.task == "comfy_zimage_creative":
        prefix = f"comfy_zimage_upscale_{args.input.stem}"
        graph = build_comfy_zimage_creative(args.input, prefix, scale=args.scale, stage1_model=args.stage1_model)
    else:
        prefix = f"comfy_seedvr2_{args.media}_{args.input.stem}"
        graph = build_comfy_seedvr2_graph(args.input, args.media, prefix, scale=args.scale)

    wall_s, saved = submit_and_wait(args.comfy_url, graph, prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(saved, args.output)
    if args.output.suffix.lower() == ".png":
        import numpy as np
        with Image.open(args.output) as out_im:
            mean_val = float(np.asarray(out_im.convert("RGB"), dtype=np.float32).mean())
        assert mean_val > 5.0, f"Detected black/NaN PNG output (mean={mean_val:.3f}) in {args.output}"
    print(f"[{args.task}:{args.media}] wall_s={wall_s:.3f}s saved={saved.name} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
