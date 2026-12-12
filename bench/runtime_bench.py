#!/usr/bin/env python3
"""GPU 1 benchmark for runtime/pinned_ring.py and runtime/residual_cache.py on real Wan 2.2 5B."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from diffusers import WanTransformer3DModel
from diffusers.models.embeddings import get_1d_rotary_pos_embed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.pinned_ring import HostBudget, PinnedBlockRing
from runtime.residual_cache import AdaptiveResidualCache

CKPT = "/srv/models/hard-pro-content/comfyui/app/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
CFG_DIR = "/srv/models/videogen-3090-lab/cache/wan5b_cfg"


def run_step_with_ring(
    m: WanTransformer3DModel,
    ring: PinnedBlockRing,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    cache: AdaptiveResidualCache | None = None,
    step_idx: int = 0,
) -> torch.Tensor:
    """Replicates WanTransformer3DModel.forward over PinnedBlockRing + optional AdaptiveResidualCache."""
    b, c, f, h, w = hidden_states.shape
    p_t, p_h, p_w = m.config.patch_size
    post_patch_num_frames = f // p_t
    post_patch_height = h // p_h
    post_patch_width = w // p_w

    rotary_emb = m.rope(hidden_states)
    hidden_states = m.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
    temb, timestep_proj, encoder_hidden_states_proj, _ = m.condition_embedder(
        timestep, encoder_hidden_states, None, None
    )
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    def run_range(rng: range, cur: torch.Tensor) -> torch.Tensor:
        out_buf = cur

        def _exec(_idx: int, blk: torch.nn.Module) -> None:
            nonlocal out_buf
            out_buf = blk(out_buf, encoder_hidden_states_proj, timestep_proj, rotary_emb)

        ring.run_blocks(_exec, indices=rng)
        return out_buf

    if cache is None:
        hidden_states = run_range(range(0, len(m.blocks)), hidden_states)
    else:
        hidden_states = cache.step(step_idx, hidden_states, len(m.blocks), run_range)

    shift, scale = (m.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hidden_states = (m.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = m.proj_out(hidden_states)
    hidden_states = hidden_states.reshape(
        b, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pinned_ring", "pinned_ring_cache"])
    ap.add_argument("--persistent-blocks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    t0 = time.monotonic()
    m = WanTransformer3DModel.from_single_file(CKPT, config=CFG_DIR, local_files_only=True, torch_dtype=torch.bfloat16)
    m.eval()
    load_s = time.monotonic() - t0

    t_setup = time.monotonic()
    # Move lightweight embedding / norm / head modules (~150 MB) to CUDA; stream transformer blocks via ring
    for name in ("rope", "patch_embedding", "condition_embedder", "norm_out", "proj_out"):
        getattr(m, name).to("cuda")
    m.scale_shift_table.data = m.scale_shift_table.data.to("cuda")
    budget = HostBudget.from_system(safety_fraction=0.70, min_headroom_gib=16.0)
    ring = PinnedBlockRing(m.blocks, persistent_blocks=args.persistent_blocks, device="cuda", budget=budget)
    cache = (
        AdaptiveResidualCache(
            num_steps=args.steps,
            fn_probe_blocks=4,
            warmup_steps=4,
            tail_steps=2,
            rel_l1_thresh=0.14,
            max_consecutive_skips=2,
        )
        if args.mode == "pinned_ring_cache"
        else None
    )
    setup_s = time.monotonic() - t_setup

    torch.manual_seed(42)
    x = torch.randn((1, 48, 13, 30, 52), dtype=torch.bfloat16, device="cuda")
    cond = torch.randn((1, 512, 4096), dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        t_warm = torch.tensor([1000.0], device="cuda", dtype=torch.float32)
        _ = run_step_with_ring(m, ring, x, t_warm, cond, cache=None, step_idx=0)
    torch.cuda.synchronize()  # perf-gate-ok: benchmark warmup boundary
    torch.cuda.reset_peak_memory_stats()

    t_loop0 = time.monotonic()
    dt = 1.0 / args.steps
    with torch.inference_mode():
        for i in range(args.steps):
            sigma = 1.0 - (i / args.steps)
            t = torch.tensor([sigma * 1000.0], device="cuda", dtype=torch.float32)
            v = run_step_with_ring(m, ring, x, t, cond, cache=cache, step_idx=i)
            x = x - (dt * 0.15) * v
    torch.cuda.synchronize()  # perf-gate-ok: benchmark end timing boundary
    loop_s = time.monotonic() - t_loop0
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    res = {
        "mode": args.mode,
        "persistent_blocks": args.persistent_blocks,
        "steps": args.steps,
        "load_s": round(load_s, 3),
        "setup_s": round(setup_s, 3),
        "loop_s": round(loop_s, 3),
        "per_step_ms": round((loop_s / args.steps) * 1000.0, 1),
        "torch_peak_alloc_gib": round(peak_alloc_gib, 3),
        "host_reserved_gib": round(budget.reserved_bytes / (1024 ** 3), 3),
        "executed_steps": cache.report.executed_steps if cache else args.steps,
        "cached_steps": cache.report.cached_steps if cache else 0,
    }
    print("RESULT_JSON=" + json.dumps(res, ensure_ascii=False), flush=True)

    ring.release()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
