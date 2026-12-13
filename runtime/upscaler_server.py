#!/usr/bin/env python3
"""Unified single-process 2D upscaler HTTP server for RTX 3090 (sm_86).

Shares one CUDA context across all 2D image upscalers (`pulse2x`, `realplksr`,
`dat2-bf16`, `kandinsky-sr`, `artegra-dehalo`) with an optional Always-On resident
model (typically `pulse2x` at ~0.56 GiB VRAM) and explicit `/unload` support for
exclusive GPU handovers.

Ampere sm_86 safety:
  - `4xRealWebPhoto_v4_dat2` (`dat2-bf16` and `artegra-dehalo`) MUST run in
    `torch.bfloat16`; FP16 silently overflows internal spatial attention to NaN/black.
  - Every generated image is validated non-black (`mean > 0.5`) before returning.
"""
from __future__ import annotations

import argparse
import base64
import gc
import http.server
import importlib
import io
import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    HAS_GPU_DEPS = True
except ImportError:  # pragma: no cover - stdlib-only tests import specs & HTTP handlers without torch
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    HAS_GPU_DEPS = False

DEFAULT_ROOT = Path("/srv/models/videogen-3090-lab")
MAX_BODY_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class UpscalerSpec:
    name: str
    aliases: Tuple[str, ...]
    dtype_name: str  # "float16" | "bfloat16"
    checkpoint: str
    kind: str  # "pulse" | "spandrel" | "kandinsky" | "artegra_dehalo"
    default_scale: int = 2


UPSCALER_SPECS: Dict[str, UpscalerSpec] = {
    "pulse2x": UpscalerSpec(
        name="pulse2x",
        aliases=("pulse", "2x_pulse"),
        dtype_name="float16",
        checkpoint="upscale_models/2x_pulse.safetensors",
        kind="pulse",
        default_scale=2,
    ),
    "realplksr": UpscalerSpec(
        name="realplksr",
        aliases=("4xnomos", "4xnomoswebphoto_realplksr"),
        dtype_name="float16",
        checkpoint="upscale_models/4xNomosWebPhoto_RealPLKSR.safetensors",
        kind="spandrel",
        default_scale=2,
    ),
    "dat2-bf16": UpscalerSpec(
        name="dat2-bf16",
        aliases=("dat2", "4xrealwebphoto", "4xrealwebphoto_v4_dat2"),
        # Strictly bfloat16 on Ampere sm_86; FP16 silently overflows to black PNG.
        dtype_name="bfloat16",
        checkpoint="upscale_models/4xRealWebPhoto_v4_dat2.safetensors",
        kind="spandrel",
        default_scale=2,
    ),
    "kandinsky-sr": UpscalerSpec(
        name="kandinsky-sr",
        aliases=("kandinsky-imagesr", "kandinsky_w4a8", "kandinsky-sr-2.0"),
        dtype_name="bfloat16",
        checkpoint="kandinsky-imagesr2/Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors",
        kind="kandinsky",
        default_scale=2,
    ),
    "artegra-dehalo": UpscalerSpec(
        name="artegra-dehalo",
        aliases=("dat2_artegra_dehalo", "artegra_dehalo"),
        dtype_name="bfloat16",
        checkpoint="upscale_models/4xRealWebPhoto_v4_dat2.safetensors",
        kind="artegra_dehalo",
        default_scale=2,
    ),
}


def resolve_upscaler_spec(model_name: str) -> Optional[UpscalerSpec]:
    key = model_name.strip().lower()
    if not key:
        return None
    if key in UPSCALER_SPECS:
        return UPSCALER_SPECS[key]
    for spec in UPSCALER_SPECS.values():
        if key == spec.name or any(alias in key for alias in spec.aliases):
            return spec
    return None


def _mks_1d(x: Any) -> Any:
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


if HAS_GPU_DEPS:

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
        """Self-contained Phips/PULSE 2x residual CNN."""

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


def _tiled_sr_2d(
    fn: Any,
    x: Any,
    model_scale: int,
    target_scale: int = 2,
    tile: int = 512,
    overlap: int = 32,
) -> Any:
    b, c, h, w = x.shape
    out_h, out_w = h * model_scale, w * model_scale
    if h <= tile and w <= tile:
        y = fn(x)
    else:
        y = torch.zeros((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        weight = torch.zeros((1, 1, out_h, out_w), device=x.device, dtype=x.dtype)
        step = max(1, tile - overlap)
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
        y = F.interpolate(
            y.float(),
            size=(h * target_scale, w * target_scale),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return y.clamp(0.0, 1.0)


class UpscalerRegistry:
    """Thread-safe model registry sharing one CUDA context across 2D upscalers."""

    def __init__(
        self,
        root: Path = DEFAULT_ROOT,
        output_dir: Optional[Path] = None,
        resident_model: Optional[str] = "pulse2x",
        device_str: str = "cuda:0",
    ) -> None:
        self.root = Path(root)
        self.models_dir = self.root / "models"
        self.output_dir = Path(output_dir) if output_dir else (self.root / "outputs" / "upscale_srv")
        self.resident_model = resident_model
        self.device_str = device_str
        self._lock = threading.Lock()
        self._loaded: Dict[str, Tuple[Any, int]] = {}
        self._halo_mod: Any = None
        self.requests_served: int = 0

    def vram_allocated_mib(self) -> float:
        if not HAS_GPU_DEPS or not torch.cuda.is_available():
            return 0.0
        dev = torch.device(self.device_str)
        if dev.type != "cuda":
            return 0.0
        return round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 1)

    def status_payload(self) -> dict:
        with self._lock:
            loaded = sorted(self._loaded.keys())
        return {
            "status": "ready",
            "resident_model": self.resident_model,
            "loaded_models": loaded,
            "device": self.device_str,
            "vram_allocated_mib": self.vram_allocated_mib(),
            "requests_served": self.requests_served,
            "supported_models": sorted(UPSCALER_SPECS.keys()),
        }

    def _torch_dtype(self, spec: UpscalerSpec) -> Any:
        return torch.bfloat16 if spec.dtype_name == "bfloat16" else torch.float16

    def _load_locked(self, spec: UpscalerSpec) -> Tuple[Any, int]:
        if not HAS_GPU_DEPS:
            raise RuntimeError("PyTorch / Pillow dependencies are not installed in this environment")
        cache_key = "dat2-bf16" if spec.kind == "artegra_dehalo" else spec.name
        if cache_key in self._loaded:
            return self._loaded[cache_key]

        device = torch.device(self.device_str)
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.set_device(device)
        dtype = self._torch_dtype(spec)

        if spec.kind == "pulse":
            from safetensors.torch import load_file
            net = PulseNet(dim=48, n_blocks=8, upscale=2).to(device=device, dtype=dtype).eval()
            sd = load_file(str(self.models_dir / spec.checkpoint))
            net.load_state_dict(sd, strict=True)
            entry = (net, 2)
        elif spec.kind in ("spandrel", "artegra_dehalo"):
            import spandrel
            ckpt = self.models_dir / spec.checkpoint
            desc = spandrel.ModelLoader(device=device).load_from_file(str(ckpt))
            net = desc.model.to(device=device, dtype=dtype).eval()
            entry = (net, int(desc.scale))
        elif spec.kind == "kandinsky":
            from kandinsky_image_sr.quantization import load_quantized_pipeline
            bundle = str(self.models_dir / "kandinsky-imagesr2")
            qpath = self.models_dir / spec.checkpoint
            pipe = load_quantized_pipeline(bundle, qpath, device)
            entry = (pipe, 2)
        else:
            raise ValueError(f"Unsupported upscaler kind: {spec.kind}")

        self._loaded[cache_key] = entry
        return entry

    def preload_resident(self) -> None:
        if not self.resident_model:
            return
        spec = resolve_upscaler_spec(self.resident_model)
        if spec is None:
            raise ValueError(f"Unknown resident upscaler: {self.resident_model}")
        with self._lock:
            self._load_locked(spec)

    def unload(self, keep_resident: bool = True) -> dict:
        with self._lock:
            keep_key = self.resident_model if keep_resident and self.resident_model else None
            removed = [k for k in list(self._loaded.keys()) if k != keep_key]
            for k in removed:
                del self._loaded[k]
            gc.collect()
            if HAS_GPU_DEPS and torch.cuda.is_available():
                torch.cuda.empty_cache()
            loaded = sorted(self._loaded.keys())
        return {
            "status": "unloaded",
            "removed": removed,
            "loaded_models": loaded,
            "vram_allocated_mib": self.vram_allocated_mib(),
        }

    def _get_halo_mod(self) -> Any:
        if self._halo_mod is None:
            cn_dir = str(self.root / "custom_nodes")
            if cn_dir not in sys.path:
                sys.path.insert(0, cn_dir)
            self._halo_mod = importlib.import_module("claude_creative.v4finish_halo")
        return self._halo_mod

    def upscale(self, body: dict) -> dict:
        if not HAS_GPU_DEPS:
            raise RuntimeError("PyTorch / Pillow dependencies are not installed")
        model_name = str(body.get("model") or self.resident_model or "pulse2x")
        spec = resolve_upscaler_spec(model_name)
        if spec is None:
            raise ValueError(f"Unknown upscaler model '{model_name}'")

        scale = int(body.get("scale", spec.default_scale))
        tile = int(body.get("tile", 512))
        overlap = int(body.get("overlap", 32))
        return_b64 = bool(body.get("return_b64", False))
        auto_unload = bool(body.get("auto_unload", False))

        input_path_raw = body.get("input_path")
        image_b64 = body.get("image_b64")
        if input_path_raw:
            in_path = Path(str(input_path_raw))
            if not in_path.is_file():
                raise FileNotFoundError(f"input_path not found: {in_path}")
            src_pil = Image.open(in_path).convert("RGB")
            tmp_kandinsky_in: Optional[Path] = None
        elif image_b64:
            raw_bytes = base64.b64decode(str(image_b64), validate=True)
            src_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            tmp_kandinsky_in = None
        else:
            raise ValueError("Provide either 'input_path' or 'image_b64'")

        out_path_raw = body.get("output_path")
        if out_path_raw:
            out_path = Path(str(out_path_raw))
        else:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / f"{spec.name}_{uuid.uuid4().hex[:10]}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        with self._lock:
            model_obj, model_scale = self._load_locked(spec)
            device = torch.device(self.device_str)
            dtype = self._torch_dtype(spec)

            if spec.kind == "kandinsky":
                if not input_path_raw:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    tmp_kandinsky_in = self.output_dir / f"_tmp_in_{uuid.uuid4().hex[:8]}.png"
                    src_pil.save(tmp_kandinsky_in)
                    k_in = str(tmp_kandinsky_in)
                else:
                    k_in = str(input_path_raw)
                try:
                    torch.manual_seed(int(body.get("seed", 42)))
                    with torch.inference_mode():
                        out_pil = model_obj(
                            k_in,
                            upscale_factor=scale,
                            creativity=int(body.get("creativity", 2)),
                        ).images[0]
                        if device.type == "cuda":
                            torch.cuda.synchronize()  # perf-gate-ok: request timing boundary
                finally:
                    if tmp_kandinsky_in and tmp_kandinsky_in.exists():
                        tmp_kandinsky_in.unlink()
                arr = np.asarray(out_pil.convert("RGB"), dtype=np.uint8)
            else:
                src_np = np.array(src_pil, dtype=np.float32) / 255.0
                x = torch.from_numpy(src_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
                with torch.inference_mode():
                    y = _tiled_sr_2d(model_obj, x, model_scale=model_scale, target_scale=scale, tile=tile, overlap=overlap)
                    if device.type == "cuda":
                        torch.cuda.synchronize()  # perf-gate-ok: request timing boundary
                y_hwc = y.squeeze(0).permute(1, 2, 0).detach().float().cpu().clamp(0.0, 1.0).numpy()
                if spec.kind == "artegra_dehalo":
                    iw, ih = src_pil.size
                    init_hwc = np.array(
                        src_pil.resize((iw * scale, ih * scale), Image.Resampling.LANCZOS),
                        dtype=np.float32,
                    ) / 255.0
                    halo_mod = self._get_halo_mod()
                    y_hwc = halo_mod.v4_finish_halo(
                        y_hwc,
                        y_hwc,
                        init_hwc,
                        src_np,
                        smooth=(0.2, 0.5),
                        islands=True,
                        chroma_clamp=True,
                        keep_blacks="render",
                        clamp="agree5",
                        lf="hybmin",
                        glow="skygaps",
                    )
                arr = (np.clip(y_hwc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

            mean_val = float(arr.mean())
            if mean_val <= 0.5:
                raise RuntimeError(f"Output validation failed: black/NaN image from {spec.name} (mean={mean_val:.3f})")

            Image.fromarray(arr).save(out_path)
            self.requests_served += 1

        if auto_unload:
            self.unload(keep_resident=True)

        elapsed_s = round(time.perf_counter() - t0, 3)
        h_out, w_out = int(arr.shape[0]), int(arr.shape[1])
        resp = {
            "status": "ok",
            "model": spec.name,
            "dtype": spec.dtype_name,
            "width": w_out,
            "height": h_out,
            "elapsed_s": elapsed_s,
            "mean_rgb": round(mean_val, 2),
            "bytes": out_path.stat().st_size,
            "output_path": str(out_path),
            "vram_allocated_mib": self.vram_allocated_mib(),
        }
        if return_b64:
            resp["b64_png"] = base64.b64encode(out_path.read_bytes()).decode("ascii")
        return resp


def make_handler(registry: UpscalerRegistry):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Optional[dict]:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "payload_too_large", "max_bytes": MAX_BODY_BYTES})
                return None
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return None
            return parsed

        def do_GET(self) -> None:
            if self.path in ("/health", "/readyz"):
                self._send_json(200, registry.status_payload())
                return
            self._send_json(404, {"error": "not_found", "path": self.path})

        def do_POST(self) -> None:
            body = self._read_json_body()
            if body is None:
                return
            if self.path == "/unload":
                keep_resident = bool(body.get("keep_resident", True))
                self._send_json(200, registry.unload(keep_resident=keep_resident))
                return
            if self.path in ("/v1/images/upscale", "/v1/upscale/fast"):
                try:
                    res = registry.upscale(body)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": "upscale_failed", "detail": str(exc)})
                    return
                self._send_json(200, res)
                return
            self._send_json(404, {"error": "not_found", "path": self.path})

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified 2D upscaler HTTP server for RTX 3090 (sm_86).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8183)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--resident", default="pulse2x", help="Model to preload at startup (or 'none').")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    resident = None if str(args.resident).lower() in ("none", "", "off") else args.resident
    registry = UpscalerRegistry(
        root=args.root,
        output_dir=args.output_dir,
        resident_model=resident,
        device_str=args.device,
    )
    if resident:
        registry.preload_resident()

    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(registry))
    print(
        f"upscaler_server listening on http://{args.host}:{args.port} "
        f"(resident={resident}, vram_mib={registry.vram_allocated_mib()})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
