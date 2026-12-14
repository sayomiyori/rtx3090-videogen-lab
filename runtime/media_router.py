#!/usr/bin/env python3
"""OpenAI-compatible single-GPU media router with cooperative prewarming & VRAM lifecycle.

Implements key serving ideas borrowed from audited engines:
  - creatify-ai/native-video-inference (background_io.rs): IdlePrewarmGate yields
    page-cache sequential read-ahead immediately when foreground inference arrives.
  - sfumato-ai/tela (/readyz + /v1/videos) & THU-MIG/edge-dit.cpp (/ed/v1/images/generations):
    unified routing, payload translation, and GpuLeaseManager + VramLifecycleController
    mutual exclusion so heavy video/image daemons never collide inside 24 GiB VRAM.
"""
from __future__ import annotations

import argparse
import http.server
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_BODY_BYTES = 32 * 1024 * 1024
DEFAULT_ALWAYS_ON_UNITS: Tuple[str, ...] = (
    "hardpro-media-tela.service",
    "hardpro-media-edserver.service",
    "hardpro-media-upscaler.service",
)
DEFAULT_COMFY_UNIT = "hardpro-media-comfyui.service"
DEFAULT_TELA_FULL_UNIT = "hardpro-media-tela-full.service"
VALID_PROFILES: Tuple[str, ...] = ("daily", "tela-full", "comfy")


@dataclass(frozen=True)
class BackendRoute:
    prefix: str
    base_url: str
    path: str
    kind: str  # "video" | "image" | "comfy" | "upscale_*"
    mode: str = "always_on"  # "always_on" | "on_demand" | "exclusive"
    adapter: str = "passthrough"  # "tela_video" | "tela_upscale" | "edge_dit" | "upscaler" | "comfyui"
    profile: str = "daily"  # "daily" | "tela-full" | "comfy"


# Ordered so more specific prefixes (minimax-h3-fast, artegra-dehalo) match before broader ones.
DEFAULT_ROUTES: Tuple[BackendRoute, ...] = (
    BackendRoute("minimax-h3-fast", "http://127.0.0.1:8181", "/v1/videos", "video_fast", "exclusive", "tela_video", "tela-full"),
    BackendRoute("minimax-h3-full", "http://127.0.0.1:8181", "/v1/videos", "video_fast", "exclusive", "tela_video", "tela-full"),
    BackendRoute("minimax-h3", "http://127.0.0.1:8181", "/v1/videos", "video", "always_on", "tela_video", "daily"),
    BackendRoute("relayvsr", "http://127.0.0.1:8181", "/v1/videos", "upscale_video_fast", "always_on", "tela_upscale", "daily"),
    BackendRoute("seedvr2", "http://127.0.0.1:8181", "/v1/videos", "upscale_video_hq", "exclusive", "tela_upscale", "tela-full"),
    BackendRoute("flux2-klein", "http://127.0.0.1:8182", "/ed/v1/images/generations", "image", "always_on", "edge_dit", "daily"),
    BackendRoute("pulse2x", "http://127.0.0.1:8183", "/v1/upscale/fast", "upscale_realtime", "always_on", "upscaler", "daily"),
    BackendRoute("realplksr", "http://127.0.0.1:8183", "/v1/upscale/fast", "upscale_realtime", "on_demand", "upscaler", "daily"),
    BackendRoute("dat2", "http://127.0.0.1:8183", "/v1/images/upscale", "upscale_image_faithful", "on_demand", "upscaler", "daily"),
    BackendRoute("kandinsky-sr", "http://127.0.0.1:8183", "/v1/images/upscale", "upscale_image_faithful", "on_demand", "upscaler", "daily"),
    BackendRoute("artegra-dehalo", "http://127.0.0.1:8183", "/v1/images/upscale", "upscale_image_faithful", "on_demand", "upscaler", "daily"),
    BackendRoute("wan2.2", "http://127.0.0.1:8199", "/prompt", "comfy", "exclusive", "comfyui", "comfy"),
    BackendRoute("z-image-turbo", "http://127.0.0.1:8199", "/prompt", "comfy", "exclusive", "comfyui", "comfy"),
    BackendRoute("artegra-v6", "http://127.0.0.1:8199", "/prompt", "upscale_image_creative", "exclusive", "comfyui", "comfy"),
)


def resolve_route(model_name: str, routes: Tuple[BackendRoute, ...] = DEFAULT_ROUTES) -> Optional[BackendRoute]:
    low = model_name.strip().lower()
    if not low:
        return None
    for r in routes:
        if r.prefix in low:
            return r
    return None


class GpuLeaseManager:
    """Single-GPU mutex tracking active model + lease telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_model: Optional[str] = None
        self.active_requests: int = 0
        self.total_served: int = 0

    def acquire(self, model_name: str, timeout_s: float = 300.0) -> bool:
        ok = self._lock.acquire(timeout=timeout_s)
        if not ok:
            return False
        self.active_model = model_name
        self.active_requests += 1
        return True

    def release(self) -> None:
        self.active_requests = max(0, self.active_requests - 1)
        self.total_served += 1
        self.active_model = None
        self._lock.release()


class IdlePrewarmGate:
    """Cooperatively warms safetensors/GGUF files into page cache only while idle."""

    def __init__(self, chunk_bytes: int = 4 * 1024 * 1024) -> None:
        self.chunk_bytes = chunk_bytes
        self._fg_lock = threading.Lock()
        self._fg_count: int = 0
        self.foreground_busy = threading.Event()
        self.stop_event = threading.Event()
        self.bytes_prewarmed: int = 0
        self.yield_count: int = 0

    def enter_foreground(self) -> None:
        with self._fg_lock:
            self._fg_count += 1
            self.foreground_busy.set()

    def leave_foreground(self) -> None:
        with self._fg_lock:
            self._fg_count = max(0, self._fg_count - 1)
            if self._fg_count == 0:
                self.foreground_busy.clear()

    @property
    def foreground_count(self) -> int:
        with self._fg_lock:
            return self._fg_count

    def prewarm_files(self, paths: List[Path], max_bytes_total: Optional[int] = None) -> int:
        read_total = 0
        for p in paths:
            if self.stop_event.is_set() or not p.is_file():
                continue
            with open(p, "rb") as fh:
                while not self.stop_event.is_set():
                    if self.foreground_busy.is_set():
                        self.yield_count += 1
                        while self.foreground_busy.is_set() and not self.stop_event.is_set():
                            time.sleep(0.01)
                    if max_bytes_total is not None and read_total >= max_bytes_total:
                        self.bytes_prewarmed += read_total
                        return read_total
                    buf = fh.read(self.chunk_bytes)
                    if not buf:
                        break
                    read_total += len(buf)
        self.bytes_prewarmed += read_total
        return read_total


def _parse_size(size_val: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(size_val, str) or "x" not in size_val.lower():
        return None
    parts = size_val.lower().split("x", 1)
    try:
        w, h = int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None
    return (w, h) if w > 0 and h > 0 else None


def _build_comfy_workflow(model: str, body: dict) -> dict:
    low = model.lower()
    prompt_text = str(body.get("prompt", ""))
    neg_text = str(body.get("negative_prompt", "blurry, distorted, low quality"))
    seed = int(body.get("seed", 42))
    parsed = _parse_size(body.get("size"))
    width = int(body.get("width", parsed[0] if parsed else (1024 if "z-image" in low else 832)))
    height = int(body.get("height", parsed[1] if parsed else (1024 if "z-image" in low else 480)))
    frames = int(body.get("frames", 49))
    prefix = str(body.get("filename_prefix", f"router_{low.replace('.', '_')}"))

    if "z-image" in low:
        steps = int(body.get("steps", 8))
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "stable_diffusion", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": steps, "cfg": float(body.get("cfg", 1.0)),
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                "model": ["1", 0], "positive": ["4", 0], "negative": ["4", 0], "latent_image": ["5", 0],
            }},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["7", 0]}},
        }

    if "wan2.2" in low and ("a14b" in low or "14b" in low or "lightx2v" in low or low == "wan2.2"):
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
            "15": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors", "strength_model": 1.0}},
            "16": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
            "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["15", 0], "shift": 5.0}},
            "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["16", 0], "shift": 5.0}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["3", 0]}},
            "8": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["3", 0]}},
            "9": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": width, "height": height, "length": frames, "batch_size": 1}},
            "10": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "add_noise": "enable", "noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0], "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable"}},
            "11": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "add_noise": "disable", "noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["10", 0], "start_at_step": 2, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
            "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
            "13": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24.0}},
            "14": {"class_type": "SaveVideo", "inputs": {"video": ["13", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
        }

    if "wan2.2" in low and "5b" in low:
        steps = int(body.get("steps", 20))
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["2", 0]}},
            "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": width, "height": height, "length": frames, "batch_size": 1}},
            "7": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": steps, "cfg": float(body.get("cfg", 5.0)),
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            }},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": 24.0}},
            "10": {"class_type": "SaveVideo", "inputs": {"video": ["9", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
        }

    raise ValueError(
        f"ComfyUI high-level prompt requires model 'wan2.2-a14b', 'wan2.2-5b', or 'z-image-turbo', "
        f"or pass a raw ComfyUI workflow dict in 'prompt' (got '{model}')"
    )


def adapt_request_payload(route: BackendRoute, body: dict) -> dict:
    """Translate OpenAI/unified router JSON into the target backend's native JSON."""
    payload = dict(body)

    if route.adapter == "edge_dit":
        parsed = _parse_size(payload.pop("size", None))
        if parsed and "width" not in payload and "height" not in payload:
            payload["width"], payload["height"] = parsed
        payload.setdefault("width", 1024)
        payload.setdefault("height", 1024)
        payload.setdefault("steps", 4)
        payload.setdefault("cfg_scale", 1.0)
        return payload

    if route.adapter == "tela_video":
        payload.pop("model", None)
        payload.pop("wait", None)
        payload.pop("response_format", None)
        if "width" in payload and "height" in payload and "size" not in payload:
            payload["size"] = f"{int(payload.pop('width'))}x{int(payload.pop('height'))}"
        payload.setdefault("size", "832x480")
        if "frames" not in payload and "seconds" not in payload:
            payload["frames"] = 73
        payload.setdefault("steps", 25)
        payload.setdefault("cfg", 1.0)
        payload.setdefault("shift", "6/3")
        payload.setdefault("sampler", "euler")
        payload.setdefault("audio", "generate")
        return payload

    if route.adapter == "tela_upscale":
        model_val = str(payload.pop("model", route.prefix)).lower()
        payload.pop("wait", None)
        payload.pop("response_format", None)
        if "upscaler" not in payload:
            scale = int(payload.pop("scale", 2))
            base = "relayvsr" if "relayvsr" in model_val or route.prefix == "relayvsr" else "seedvr2"
            payload["upscaler"] = f"{base}:x{scale}"
        return payload

    if route.adapter == "upscaler":
        if route.mode == "on_demand" and "auto_unload" not in payload:
            payload["auto_unload"] = True
        return payload

    if route.adapter == "comfyui":
        if isinstance(payload.get("prompt"), dict):
            return {"prompt": payload["prompt"], "client_id": str(payload.get("client_id", f"router_{uuid.uuid4().hex[:8]}"))}
        if isinstance(payload.get("prompt"), str):
            model_name = str(payload.get("model", route.prefix))
            return {"prompt": _build_comfy_workflow(model_name, payload), "client_id": f"router_{uuid.uuid4().hex[:8]}"}
        raise ValueError("ComfyUI payload requires either a workflow dict or string 'prompt'")

    return payload


def _default_http_post(url: str, payload: dict, timeout_s: float = 10.0) -> Tuple[int, bytes]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, resp.read()


def _default_http_get(url: str, timeout_s: float = 1.5) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, resp.read()


def _default_systemctl(args: List[str]) -> Tuple[int, str]:
    proc = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


class VramLifecycleController:
    """Manages 24 GiB VRAM transitions across `daily`, `tela-full`, and `comfy` GPU profiles."""

    def __init__(
        self,
        mode: str = "noop",
        upscaler_url: str = "http://127.0.0.1:8183",
        comfy_url: str = "http://127.0.0.1:8199",
        tela_url: str = "http://127.0.0.1:8181",
        ed_url: str = "http://127.0.0.1:8182",
        always_on_units: Tuple[str, ...] = DEFAULT_ALWAYS_ON_UNITS,
        comfy_unit: str = DEFAULT_COMFY_UNIT,
        tela_full_unit: str = DEFAULT_TELA_FULL_UNIT,
        initial_profile: str = "daily",
        http_post: Callable[[str, dict, float], Tuple[int, bytes]] = _default_http_post,
        http_get: Callable[[str, float], Tuple[int, bytes]] = _default_http_get,
        systemctl_fn: Callable[[List[str]], Tuple[int, str]] = _default_systemctl,
    ) -> None:
        if mode not in ("noop", "http", "systemd"):
            raise ValueError(f"Unsupported lifecycle mode: {mode}")
        if initial_profile not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile: {initial_profile}")
        self.mode = mode
        self.upscaler_url = upscaler_url.rstrip("/")
        self.comfy_url = comfy_url.rstrip("/")
        self.tela_url = tela_url.rstrip("/")
        self.ed_url = ed_url.rstrip("/")
        self.always_on_units = always_on_units
        self.comfy_unit = comfy_unit
        self.tela_full_unit = tela_full_unit
        self.active_profile: str = initial_profile
        self._http_post = http_post
        self._http_get = http_get
        self._systemctl = systemctl_fn

    def _safe_post(self, url: str, payload: dict, timeout_s: float = 10.0) -> None:
        try:
            self._http_post(url, payload, timeout_s)
        except Exception:
            pass

    def _wait_ready(self, url: str, timeout_s: float = 90.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                code, _ = self._http_get(url, 2.0)
                if 200 <= code < 300:
                    return
            except Exception:
                pass
            time.sleep(0.5)

    def _teardown_profile(self, profile: str) -> None:
        if profile == "daily":
            self._safe_post(f"{self.upscaler_url}/unload", {"keep_resident": False})
            if self.mode == "systemd":
                self._systemctl(["stop", *self.always_on_units])
        elif profile == "comfy":
            self._safe_post(f"{self.comfy_url}/free", {"unload_models": True, "free_memory": True})
            if self.mode == "systemd":
                self._systemctl(["stop", self.comfy_unit])
        elif profile == "tela-full":
            if self.mode == "systemd":
                self._systemctl(["stop", self.tela_full_unit])

    def _start_profile(self, profile: str) -> None:
        if self.mode != "systemd":
            return
        if profile == "daily":
            self._systemctl(["start", *self.always_on_units])
            self._wait_ready(f"{self.tela_url}/readyz", 90.0)
            self._wait_ready(f"{self.ed_url}/ed/v1/health", 60.0)
            self._wait_ready(f"{self.upscaler_url}/readyz", 30.0)
        elif profile == "tela-full":
            self._systemctl(["start", self.tela_full_unit])
            self._wait_ready(f"{self.tela_url}/readyz", 90.0)
        elif profile == "comfy":
            self._systemctl(["start", self.comfy_unit])
            self._wait_ready(f"{self.comfy_url}/system_stats", 90.0)

    def switch_profile(self, target: str) -> str:
        if target not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile '{target}'; expected one of {VALID_PROFILES}")
        if target == self.active_profile:
            return self.active_profile
        if self.mode == "noop":
            self.active_profile = target
            return self.active_profile
        self._teardown_profile(self.active_profile)
        self._start_profile(target)
        self.active_profile = target
        return self.active_profile

    def prepare_for(self, route: BackendRoute) -> None:
        if self.mode == "noop":
            return
        self.switch_profile(route.profile)

    def finish(self, route: BackendRoute) -> None:
        if self.mode == "noop":
            return
        if route.adapter == "comfyui":
            self._safe_post(f"{self.comfy_url}/free", {"unload_models": True, "free_memory": True})
        elif route.mode == "on_demand" and route.adapter == "upscaler":
            self._safe_post(f"{self.upscaler_url}/unload", {"keep_resident": True})


BACKEND_HEALTH_PATHS: Dict[str, str] = {
    "tela_video": "/readyz",
    "tela_upscale": "/readyz",
    "edge_dit": "/ed/v1/health",
    "upscaler": "/readyz",
    "comfyui": "/system_stats",
}


def probe_backends(
    routes: Tuple[BackendRoute, ...] = DEFAULT_ROUTES,
    http_get: Callable[[str, float], Tuple[int, bytes]] = _default_http_get,
) -> Dict[str, dict]:
    seen: Dict[str, BackendRoute] = {}
    for r in routes:
        seen.setdefault(r.base_url, r)
    out: Dict[str, dict] = {}
    for base_url, r in seen.items():
        hpath = BACKEND_HEALTH_PATHS.get(r.adapter, "/health")
        t0 = time.monotonic()
        try:
            code, _ = http_get(f"{base_url}{hpath}", 1.5)
            out[base_url] = {
                "healthy": 200 <= code < 300,
                "status_code": code,
                "path": hpath,
                "mode": r.mode,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
        except Exception as exc:
            out[base_url] = {
                "healthy": False,
                "error": str(exc),
                "path": hpath,
                "mode": r.mode,
            }
    return out


def _poll_tela_video(base_url: str, job: dict, timeout_s: float = 600.0) -> Tuple[int, dict]:
    job_id = str(job["id"])
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.5)
        with urllib.request.urlopen(f"{base_url}/v1/videos/{job_id}", timeout=15) as poll_r:
            job = json.loads(poll_r.read().decode("utf-8"))
        if job.get("status") in ("completed", "failed", "cancelled"):
            break
    job["content_path"] = f"/v1/videos/{job_id}/content"
    status_code = 500 if job.get("status") == "failed" else 200
    return status_code, job


def _poll_comfy_prompt(base_url: str, prompt_id: str, timeout_s: float = 600.0) -> Tuple[int, dict]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.5)
        with urllib.request.urlopen(f"{base_url}/history/{prompt_id}", timeout=15) as hr:
            hist = json.loads(hr.read().decode("utf-8"))
        if prompt_id in hist:
            item = hist[prompt_id]
            st = item.get("status", {})
            err = st.get("status_str") == "error"
            return (
                500 if err else 200,
                {
                    "prompt_id": prompt_id,
                    "status": st.get("status_str", "success"),
                    "completed": st.get("completed", True),
                    "outputs": item.get("outputs", {}),
                    "messages": st.get("messages", []),
                },
            )
    return 504, {"error": "comfy_timeout", "prompt_id": prompt_id}


def make_handler(
    lease: GpuLeaseManager,
    gate: IdlePrewarmGate,
    routes: Tuple[BackendRoute, ...],
    lifecycle: Optional[VramLifecycleController] = None,
    require_backends: bool = False,
    health_probe_fn: Optional[Callable[[Tuple[BackendRoute, ...]], Dict[str, dict]]] = None,
):
    lc = lifecycle or VramLifecycleController(mode="noop")
    probe_fn = health_probe_fn or (lambda rs: probe_backends(rs))

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _proxy_get(self, upstream_url: str) -> None:
            try:
                with urllib.request.urlopen(upstream_url, timeout=60) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/octet-stream"))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as e:
                err_bytes = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
            except Exception as exc:
                self._send_json(502, {"error": "upstream_unavailable", "target": upstream_url, "detail": str(exc)})

        def do_GET(self) -> None:
            if self.path in ("/health", "/readyz"):
                backends = probe_fn(routes)
                always_on_urls = {r.base_url for r in routes if r.mode == "always_on"}
                always_on_ok = all(backends.get(u, {}).get("healthy", False) for u in always_on_urls)
                ready = always_on_ok if require_backends else True
                code = 200 if ready else 503
                self._send_json(
                    code,
                    {
                        "status": "ready" if ready else "degraded",
                        "lifecycle_mode": lc.mode,
                        "active_profile": lc.active_profile,
                        "active_model": lease.active_model,
                        "active_requests": lease.active_requests,
                        "total_served": lease.total_served,
                        "bytes_prewarmed": gate.bytes_prewarmed,
                        "prewarm_yields": gate.yield_count,
                        "always_on_healthy": always_on_ok,
                        "backends": backends,
                    },
                )
                return
            if self.path == "/v1/profile":
                self._send_json(
                    200,
                    {
                        "active_profile": lc.active_profile,
                        "available_profiles": list(VALID_PROFILES),
                        "lifecycle_mode": lc.mode,
                    },
                )
                return
            if self.path.startswith("/v1/videos/"):
                self._proxy_get(f"{lc.tela_url}{self.path}")
                return
            if self.path.startswith("/history/") or self.path.startswith("/view"):
                self._proxy_get(f"{lc.comfy_url}{self.path}")
                return
            self._send_json(404, {"error": "not_found", "path": self.path})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "payload_too_large", "max_bytes": MAX_BODY_BYTES})
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return

            if self.path == "/v1/profile":
                target = str(body.get("profile", "")).strip().lower()
                if target not in VALID_PROFILES:
                    self._send_json(400, {"error": f"unknown profile '{target}'", "available_profiles": list(VALID_PROFILES)})
                    return
                gate.enter_foreground()
                if not lease.acquire(f"profile:{target}", timeout_s=300.0):
                    gate.leave_foreground()
                    self._send_json(503, {"error": "gpu_lease_timeout"})
                    return
                try:
                    active = lc.switch_profile(target)
                    self._send_json(200, {"status": "ok", "active_profile": active})
                except Exception as exc:
                    self._send_json(500, {"error": "profile_switch_failed", "detail": str(exc)})
                finally:
                    lease.release()
                    gate.leave_foreground()
                return

            model = str(body.get("model", ""))
            route = resolve_route(model, routes)
            if route is None:
                self._send_json(400, {"error": f"unknown model '{model}'", "routes": [r.prefix for r in routes]})
                return

            try:
                adapted = adapt_request_payload(route, body)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            gate.enter_foreground()
            if not lease.acquire(model, timeout_s=300.0):
                gate.leave_foreground()
                self._send_json(503, {"error": "gpu_lease_timeout"})
                return
            try:
                lc.prepare_for(route)
                target = f"{route.base_url}{route.path}"
                req = urllib.request.Request(
                    target,
                    data=json.dumps(adapted).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600) as resp:
                    resp_status = resp.status
                    resp_ct = resp.headers.get("Content-Type", "application/json")
                    resp_bytes = resp.read()
                if bool(body.get("wait", True)) and "application/json" in resp_ct:
                    try:
                        parsed_resp = json.loads(resp_bytes.decode("utf-8"))
                    except Exception:
                        parsed_resp = None
                    if (
                        route.adapter in ("tela_video", "tela_upscale")
                        and isinstance(parsed_resp, dict)
                        and parsed_resp.get("id")
                        and parsed_resp.get("status") in ("queued", "in_progress")
                    ):
                        resp_status, job = _poll_tela_video(route.base_url, parsed_resp)
                        resp_bytes = json.dumps(job).encode("utf-8")
                    elif (
                        route.adapter == "comfyui"
                        and isinstance(parsed_resp, dict)
                        and parsed_resp.get("prompt_id")
                    ):
                        resp_status, comfy_res = _poll_comfy_prompt(route.base_url, str(parsed_resp["prompt_id"]))
                        resp_bytes = json.dumps(comfy_res).encode("utf-8")
                self.send_response(resp_status)
                self.send_header("Content-Type", resp_ct)
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
            except urllib.error.HTTPError as e:
                self.send_response(e.code)
                err_bytes = e.read()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
            except Exception as exc:
                self._send_json(502, {"error": "upstream_unavailable", "target": route.base_url, "detail": str(exc)})
            finally:
                try:
                    lc.finish(route)
                finally:
                    lease.release()
                    gate.leave_foreground()

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-GPU OpenAI-compatible media router with cooperative prewarming.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8180)
    ap.add_argument("--lifecycle", choices=["noop", "http", "systemd"], default="http")
    ap.add_argument("--require-backends", action="store_true")
    ap.add_argument("--prewarm", nargs="*", default=[], help="Files to warm in page cache while idle.")
    args = ap.parse_args()

    lease = GpuLeaseManager()
    gate = IdlePrewarmGate()
    lifecycle = VramLifecycleController(mode=args.lifecycle)
    if args.prewarm:
        paths = [Path(p) for p in args.prewarm]
        threading.Thread(target=gate.prewarm_files, args=(paths,), daemon=True).start()

    srv = http.server.ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(lease, gate, DEFAULT_ROUTES, lifecycle=lifecycle, require_backends=args.require_backends),
    )
    print(
        f"media_router listening on http://{args.host}:{args.port} "
        f"(lifecycle={args.lifecycle}, routes={len(DEFAULT_ROUTES)})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        gate.stop_event.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
