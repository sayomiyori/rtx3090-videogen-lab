#!/usr/bin/env python3
"""GPU 1 end-to-end benchmark for Nunchaku SVDQuant INT4 on Z-Image-Turbo (1024x1024, 8 steps)."""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from nunchaku import NunchakuZImageTransformer2DModel
from nunchaku.models.transformers.transformer_zimage import NunchakuZImageRopeHook
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model


def load_qwen3_text_encoder(config_path: pathlib.Path, weights_path: pathlib.Path) -> Qwen3Model:
    cfg = Qwen3Config.from_json_file(str(config_path))
    model = Qwen3Model(cfg).to(dtype=torch.bfloat16)
    sd = load_file(str(weights_path), device="cpu")
    expected = set(model.state_dict().keys())
    remapped = {}
    for k, v in sd.items():
        nk = k[6:] if (k.startswith("model.") and k not in expected and k[6:] in expected) else k
        if nk in expected:
            remapped[nk] = v
    missing, unexpected = model.load_state_dict(remapped, strict=True)
    assert not missing and not unexpected, f"Qwen3 mismatch missing={missing} unexpected={unexpected}"
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--nunchaku-ckpt",
        default="/srv/models/videogen-3090-lab/models/nunchaku/svdq-int4_r32-z-image-turbo.safetensors",
    )
    ap.add_argument(
        "--text-encoder",
        default="/srv/models/hard-pro-content/comfyui/app/models/text_encoders/qwen_3_4b.safetensors",
    )
    ap.add_argument(
        "--vae",
        default="/srv/models/hard-pro-content/comfyui/app/models/vae/ae.safetensors",
    )
    ap.add_argument("--meta-dir", default="/srv/models/videogen-3090-lab/models/zimage_meta")
    ap.add_argument("--prompt-file", default="/srv/models/videogen-3090-lab/bench/prompt.txt")
    ap.add_argument("--out-cold", default="/srv/models/videogen-3090-lab/outputs/nunchaku_zimg_int4_cold.png")
    ap.add_argument("--out-warm", default="/srv/models/videogen-3090-lab/outputs/nunchaku_zimg_int4_warm.png")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    args = ap.parse_args()

    meta = pathlib.Path(args.meta_dir)
    prompt = pathlib.Path(args.prompt_file).read_text(encoding="utf-8").strip()

    t_load0 = time.monotonic()
    transformer = NunchakuZImageTransformer2DModel.from_pretrained(
        args.nunchaku_ckpt,
        torch_dtype=torch.bfloat16,
    )

    def _forward_compat(
        x,
        t,
        cap_feats,
        patch_size=2,
        f_patch_size=1,
        return_dict=True,
        joint_attention_kwargs=None,
        **kw,
    ):
        rope_hook = NunchakuZImageRopeHook()
        transformer.register_rope_hook(rope_hook)
        try:
            return ZImageTransformer2DModel.forward(
                transformer,
                x=x,
                t=t,
                cap_feats=cap_feats,
                return_dict=return_dict,
                patch_size=patch_size,
                f_patch_size=f_patch_size,
                joint_attention_kwargs=joint_attention_kwargs,
                **kw,
            )
        finally:
            transformer.unregister_rope_hook()
            del rope_hook

    transformer.forward = _forward_compat
    text_encoder = load_qwen3_text_encoder(meta / "text_encoder" / "config.json", pathlib.Path(args.text_encoder))
    vae = AutoencoderKL.from_single_file(
        args.vae,
        config=str(meta / "vae"),
        torch_dtype=torch.bfloat16,
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(meta / "scheduler"))
    tokenizer = AutoTokenizer.from_pretrained(str(meta / "tokenizer"))
    pipe = ZImagePipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    ).to("cuda")
    torch.cuda.synchronize()
    load_s = time.monotonic() - t_load0

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    img_cold = pipe(
        prompt=prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=torch.Generator(device="cuda").manual_seed(42),
    ).images[0]
    torch.cuda.synchronize()
    cold_s = time.monotonic() - t0
    img_cold.save(args.out_cold)
    peak_cold_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    torch.cuda.reset_peak_memory_stats()
    t1 = time.monotonic()
    img_warm = pipe(
        prompt=prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=torch.Generator(device="cuda").manual_seed(43),
    ).images[0]
    torch.cuda.synchronize()
    warm_s = time.monotonic() - t1
    img_warm.save(args.out_warm)
    peak_warm_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    res = {
        "load_s": round(load_s, 3),
        "cold_s": round(cold_s, 3),
        "warm_s": round(warm_s, 3),
        "cold_total_s": round(load_s + cold_s, 3),
        "peak_cold_alloc_gib": round(peak_cold_gib, 3),
        "peak_warm_alloc_gib": round(peak_warm_gib, 3),
        "steps": args.steps,
        "size": f"{args.width}x{args.height}",
    }
    print("RESULT_JSON=" + json.dumps(res))


if __name__ == "__main__":
    main()
