#!/usr/bin/env python3
"""Benchmark mmgp (WanGP) async pinned BlockSwap & cache-dit on real Wan 2.2 5B weights (GPU 1)."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from diffusers import WanTransformer3DModel

CKPT = "/srv/models/hard-pro-content/comfyui/app/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
CFG_DIR = "/srv/models/videogen-3090-lab/cache/wan5b_cfg"


def load_wan5b_cpu():
    t0 = time.monotonic()
    m = WanTransformer3DModel.from_single_file(CKPT, config=CFG_DIR, local_files_only=True, torch_dtype=torch.bfloat16)
    m.eval()
    return m, time.monotonic() - t0


def run_steps(m, steps: int = 20, device: str = "cuda"):
    torch.manual_seed(42)
    x = torch.randn((1, 48, 13, 30, 52), dtype=torch.bfloat16).to(device)
    cond = torch.randn((1, 512, 4096), dtype=torch.bfloat16).to(device)

    # Warmup 1 forward pass so CUDA kernels / streams / cache allocations settle
    with torch.inference_mode():
        t_warm = torch.tensor([1000.0], device=device, dtype=torch.float32)
        _ = m(hidden_states=x, timestep=t_warm, encoder_hidden_states=cond, return_dict=False)[0]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    dt = 1.0 / steps
    with torch.inference_mode():
        for i in range(steps):
            sigma = 1.0 - (i / steps)
            t = torch.tensor([sigma * 1000.0], device=device, dtype=torch.float32)
            v = m(hidden_states=x, timestep=t, encoder_hidden_states=cond, return_dict=False)[0]
            # Realistic Euler latent delta (0.04 damping keeps step-to-step change comparable to flow matching)
            x = x - (dt * 0.15) * v
    torch.cuda.synchronize()
    loop_s = time.monotonic() - t0
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return loop_s, peak_alloc_gib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "resident_24gb",
        "cache_dit_dbcache",
        "cache_dit_layerwise_async",
        "mmgp_pinned",
        "mmgp_pageable",
    ])
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    m, load_s = load_wan5b_cpu()
    t_setup0 = time.monotonic()
    offload_obj = None
    extra = {}

    if args.mode == "resident_24gb":
        m.to("cuda")
    elif args.mode == "cache_dit_dbcache":
        import cache_dit
        from cache_dit import DBCacheConfig
        m.to("cuda")
        cache_dit.enable_cache(
            m,
            cache_config=DBCacheConfig(
                Fn_compute_blocks=4,
                Bn_compute_blocks=0,
                residual_diff_threshold=0.12,
                max_warmup_steps=4,
                num_inference_steps=args.steps,
            ),
        )
    elif args.mode == "cache_dit_layerwise_async":
        from cache_dit.offload import layerwise_cpu_offload
        layerwise_cpu_offload(
            m,
            onload_device="cuda",
            async_transfer=True,
            transfer_buckets=2,
            persistent_buckets=6,
            persistent_bins=2,
        )
    elif args.mode in ("mmgp_pinned", "mmgp_pageable"):
        from mmgp import offload
        pinned = (args.mode == "mmgp_pinned")
        offload_obj = offload.all(
            {"transformer": m},
            pinnedMemory=pinned,
            budgets={"transformer": 4000},
            quantizeTransformer=False,
            asyncTransfers=pinned,
            verboseLevel=1,
        )
    setup_s = time.monotonic() - t_setup0

    loop_s, peak_alloc_gib = run_steps(m, steps=args.steps, device="cuda")

    if args.mode == "cache_dit_dbcache":
        import cache_dit
        extra["cache_summary"] = str(cache_dit.summary(m))

    res = {
        "mode": args.mode,
        "steps": args.steps,
        "load_s": round(load_s, 3),
        "setup_s": round(setup_s, 3),
        "loop_s": round(loop_s, 3),
        "per_step_ms": round((loop_s / args.steps) * 1000.0, 1),
        "torch_peak_alloc_gib": round(peak_alloc_gib, 3),
        **extra,
    }
    print("RESULT_JSON=" + json.dumps(res, ensure_ascii=False), flush=True)

    if offload_obj is not None:
        try:
            offload_obj.unload_all()
        except Exception:
            pass
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
