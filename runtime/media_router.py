#!/usr/bin/env python3
"""OpenAI-compatible single-GPU media router with cooperative host-RAM prewarming.

Implements key serving ideas borrowed from audited engines:
  - creatify-ai/native-video-inference (background_io.rs): IdlePrewarmGate yields
    page-cache sequential read-ahead immediately when foreground inference arrives.
  - sfumato-ai/tela (/readyz + /v1/videos) & THU-MIG/edge-dit.cpp (/ed/v1/images/generations):
    unified routing + GpuLeaseManager mutual exclusion so heavy video/image daemons
    never collide inside 24 GiB VRAM.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class BackendRoute:
    prefix: str
    base_url: str
    path: str
    kind: str  # "video" | "image" | "comfy"


DEFAULT_ROUTES: Tuple[BackendRoute, ...] = (
    BackendRoute("minimax-h3", "http://127.0.0.1:8181", "/v1/videos", "video"),
    BackendRoute("relayvsr", "http://127.0.0.1:8181", "/v1/videos", "upscale_video_fast"),
    BackendRoute("seedvr2", "http://127.0.0.1:8181", "/v1/videos", "upscale_video_hq"),
    BackendRoute("flux2-klein", "http://127.0.0.1:8182", "/ed/v1/images/generations", "image"),
    BackendRoute("kandinsky-sr", "http://127.0.0.1:8183", "/v1/images/upscale", "upscale_image_faithful"),
    BackendRoute("realplksr", "http://127.0.0.1:8184", "/v1/upscale/fast", "upscale_realtime"),
    BackendRoute("artegra-v6", "http://127.0.0.1:8199", "/prompt", "upscale_image_creative"),
    BackendRoute("wan2.2", "http://127.0.0.1:8199", "/prompt", "comfy"),
)


def resolve_route(model_name: str, routes: Tuple[BackendRoute, ...] = DEFAULT_ROUTES) -> Optional[BackendRoute]:
    low = model_name.strip().lower()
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
        self._lock.release()


class IdlePrewarmGate:
    """Cooperatively warms safetensors/GGUF files into page cache only while idle."""

    def __init__(self, chunk_bytes: int = 4 * 1024 * 1024) -> None:
        self.chunk_bytes = chunk_bytes
        self.foreground_busy = threading.Event()
        self.stop_event = threading.Event()
        self.bytes_prewarmed: int = 0
        self.yield_count: int = 0

    def enter_foreground(self) -> None:
        self.foreground_busy.set()

    def leave_foreground(self) -> None:
        self.foreground_busy.clear()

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


def make_handler(lease: GpuLeaseManager, gate: IdlePrewarmGate, routes: Tuple[BackendRoute, ...]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/readyz"):
                self._send_json(
                    200,
                    {
                        "status": "ready",
                        "active_model": lease.active_model,
                        "active_requests": lease.active_requests,
                        "total_served": lease.total_served,
                        "bytes_prewarmed": gate.bytes_prewarmed,
                        "prewarm_yields": gate.yield_count,
                    },
                )
                return
            self._send_json(404, {"error": "not_found", "path": self.path})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            model = str(body.get("model", ""))
            route = resolve_route(model, routes)
            if route is None:
                self._send_json(400, {"error": f"unknown model '{model}'", "routes": [r.prefix for r in routes]})
                return

            gate.enter_foreground()
            if not lease.acquire(model, timeout_s=300.0):
                gate.leave_foreground()
                self._send_json(503, {"error": "gpu_lease_timeout"})
                return
            try:
                target = f"{route.base_url}{route.path}"
                req = urllib.request.Request(
                    target,
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=600) as resp:
                    resp_bytes = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.end_headers()
                    self.wfile.write(resp_bytes)
            except urllib.error.HTTPError as e:
                self.send_response(e.code)
                err_bytes = e.read()
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
            except Exception as exc:
                self._send_json(502, {"error": "upstream_unavailable", "target": route.base_url, "detail": str(exc)})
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
    ap.add_argument("--prewarm", nargs="*", default=[], help="Files to warm in page cache while idle.")
    args = ap.parse_args()

    lease = GpuLeaseManager()
    gate = IdlePrewarmGate()
    if args.prewarm:
        paths = [Path(p) for p in args.prewarm]
        threading.Thread(target=gate.prewarm_files, args=(paths,), daemon=True).start()

    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(lease, gate, DEFAULT_ROUTES))
    print(f"media_router listening on http://{args.host}:{args.port} (GPU mutex + idle prewarm)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        gate.stop_event.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
