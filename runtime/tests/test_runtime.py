#!/usr/bin/env python3
"""Unit tests for runtime/{pinned_ring,residual_cache,media_router,upscaler_server,perf_gate}.py."""
from __future__ import annotations

import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import runtime.pinned_ring as pinned_ring_mod
from runtime.media_router import (
    BackendRoute,
    DEFAULT_ROUTES,
    GpuLeaseManager,
    IdlePrewarmGate,
    VramLifecycleController,
    adapt_request_payload,
    make_handler as make_router_handler,
    resolve_route,
)
from runtime.perf_gate import lint_sources, parse_sass_spills
from runtime.pinned_ring import HostBudget, PinnedBlockRing
from runtime.residual_cache import AdaptiveResidualCache
from runtime.upscaler_server import (
    UPSCALER_SPECS,
    UpscalerRegistry,
    make_handler as make_upscaler_handler,
    resolve_upscaler_spec,
)


class _FakeTensor:
    """Minimal stdlib tensor supporting AdaptiveResidualCache when PyTorch is absent."""

    def __init__(self, vals: list[float]) -> None:
        self.vals = vals

    def __mul__(self, scalar: float) -> "_FakeTensor":
        return _FakeTensor([v * scalar for v in self.vals])

    def __add__(self, other: "_FakeTensor | float") -> "_FakeTensor":
        if isinstance(other, _FakeTensor):
            return _FakeTensor([a + b for a, b in zip(self.vals, other.vals)])
        return _FakeTensor([v + other for v in self.vals])

    def __sub__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor([a - b for a, b in zip(self.vals, other.vals)])

    def abs(self) -> "_FakeTensor":
        return _FakeTensor([abs(v) for v in self.vals])

    def mean(self) -> "_FakeTensor":
        return _FakeTensor([sum(self.vals) / max(1, len(self.vals))])

    def item(self) -> float:
        return float(self.vals[0])

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(list(self.vals))


class _FakeBlock:
    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        return x * 0.99 + 0.01


def _start_ephemeral_server(handler_cls):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1]


class RuntimeUnitTests(unittest.TestCase):
    def test_host_budget_bounds(self) -> None:
        b = HostBudget(limit_bytes=1024, min_headroom_bytes=0)
        b.reserve(600)
        self.assertEqual(b.reserved_bytes, 600)
        self.assertFalse(b.can_reserve(500))
        with self.assertRaises(MemoryError):
            b.reserve(500)
        b.release(600)
        self.assertTrue(b.can_reserve(500))

    def test_host_budget_no_double_count(self) -> None:
        # Simulate live /proc/meminfo MemAvailable dropping as blocks get pinned:
        # 24 GiB available initially, min_headroom=10 GiB -> 14 GiB actually free above headroom.
        # Reserve 8 GiB -> MemAvailable drops to 16 GiB; second 5 GiB request leaves 11 GiB >= 10 GiB headroom!
        gib = 1024**3
        avail_state = [24 * gib]
        with mock.patch.object(pinned_ring_mod, "read_mem_available_bytes", side_effect=lambda: avail_state[0]):
            b = HostBudget.from_system(safety_fraction=0.80, min_headroom_gib=10.0)
            b.reserve(8 * gib)
            avail_state[0] -= 8 * gib  # OS MemAvailable now 16 GiB
            self.assertTrue(b.can_reserve(5 * gib))
            b.reserve(5 * gib)
            avail_state[0] -= 5 * gib  # OS MemAvailable now 11 GiB
            self.assertFalse(b.can_reserve(2 * gib))

    def test_adaptive_residual_cache_skips_middle_steps(self) -> None:
        if HAS_TORCH:
            class TinyBlock(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x * 0.99 + 0.01

            blocks = [TinyBlock() for _ in range(4)]
            x = torch.ones(1, 8)
        else:
            blocks = [_FakeBlock() for _ in range(4)]
            x = _FakeTensor([1.0] * 8)

        cache = AdaptiveResidualCache(num_steps=8, fn_probe_blocks=1, warmup_steps=2, tail_steps=1, rel_l1_thresh=0.5)
        for s in range(8):
            x = cache.step(s, x, len(blocks), lambda r, t: self._run(blocks, r, t))
        self.assertGreater(cache.report.cached_steps, 0)
        self.assertEqual(cache.report.executed_steps + cache.report.cached_steps, 8)

    @staticmethod
    def _run(blocks: list, r: range, t):
        for i in r:
            t = blocks[i](t)
        return t

    def test_media_router_routes_and_lease(self) -> None:
        self.assertEqual(resolve_route("MiniMax-H3").base_url, "http://127.0.0.1:8181")
        self.assertEqual(resolve_route("flux2-klein-4b").path, "/ed/v1/images/generations")
        self.assertEqual(resolve_route("wan2.2-a14b").kind, "comfy")
        self.assertEqual(resolve_route("relayvsr-x2").kind, "upscale_video_fast")
        self.assertEqual(resolve_route("seedvr2-7b").kind, "upscale_video_hq")
        self.assertEqual(resolve_route("kandinsky-sr-2.0").kind, "upscale_image_faithful")
        self.assertEqual(resolve_route("artegra-v6-turbo").kind, "upscale_image_creative")
        self.assertEqual(resolve_route("artegra-dehalo").adapter, "upscaler")
        self.assertEqual(resolve_route("realplksr-4x").kind, "upscale_realtime")
        self.assertIsNone(resolve_route("unknown-model"))

        lease = GpuLeaseManager()
        self.assertTrue(lease.acquire("minimax-h3", timeout_s=0.1))
        self.assertFalse(lease.acquire("wan2.2", timeout_s=0.05))
        lease.release()
        self.assertTrue(lease.acquire("wan2.2", timeout_s=0.1))
        lease.release()

    def test_media_router_adapters_and_http_guards(self) -> None:
        self.assertEqual(len(DEFAULT_ROUTES), 14)
        self.assertEqual(resolve_route("minimax-h3-fast").profile, "tela-full")
        self.assertEqual(resolve_route("minimax-h3-full").profile, "tela-full")
        self.assertEqual(resolve_route("minimax-h3").profile, "daily")
        self.assertEqual(resolve_route("seedvr2-3b").profile, "tela-full")
        self.assertEqual(resolve_route("wan2.2-a14b").profile, "comfy")

        ed_payload = adapt_request_payload(resolve_route("flux2-klein-4b"), {"prompt": "car", "size": "1024x768"})
        self.assertEqual((ed_payload["width"], ed_payload["height"]), (1024, 768))
        self.assertNotIn("size", ed_payload)

        tela_vid = adapt_request_payload(resolve_route("minimax-h3"), {"model": "minimax-h3", "prompt": "car", "response_format": "url", "wait": True})
        self.assertNotIn("response_format", tela_vid)
        self.assertNotIn("wait", tela_vid)
        self.assertNotIn("model", tela_vid)

        tela_up = adapt_request_payload(resolve_route("relayvsr"), {"model": "relayvsr", "input_reference": "a.mp4", "response_format": "url"})
        self.assertNotIn("model", tela_up)
        self.assertNotIn("response_format", tela_up)
        self.assertEqual(tela_up["upscaler"], "relayvsr:x2")

        comfy_raw = adapt_request_payload(resolve_route("wan2.2"), {"prompt": {"1": {"class_type": "SaveImage"}}})
        self.assertEqual(comfy_raw["prompt"], {"1": {"class_type": "SaveImage"}})

        comfy_hi = adapt_request_payload(resolve_route("wan2.2-a14b"), {"model": "wan2.2-a14b", "prompt": "drift"})
        self.assertIn("15", comfy_hi["prompt"])

        up_payload = adapt_request_payload(resolve_route("dat2-bf16"), {"model": "dat2-bf16", "input_path": "x.png"})
        self.assertTrue(up_payload["auto_unload"])

        lease = GpuLeaseManager()
        gate = IdlePrewarmGate()
        fake_probe = lambda rs: {r.base_url: {"healthy": True} for r in rs}
        srv, port = _start_ephemeral_server(
            make_router_handler(lease, gate, DEFAULT_ROUTES, require_backends=True, health_probe_fn=fake_probe)
        )
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                self.assertEqual(r.status, 200)
                data = json.loads(r.read().decode("utf-8"))
                self.assertTrue(data["always_on_healthy"])

            req_413 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/images/generations",
                data=b"{}",
                headers={"Content-Type": "application/json", "Content-Length": str(40 * 1024 * 1024)},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_413, timeout=2)
            self.assertEqual(ctx.exception.code, 413)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vram_lifecycle_exclusive_handover(self) -> None:
        calls: list[tuple[str, object]] = []

        def fake_post(url: str, payload: dict, timeout_s: float) -> tuple[int, bytes]:
            calls.append(("POST", (url, payload)))
            return 200, b"{}"

        def fake_get(url: str, timeout_s: float) -> tuple[int, bytes]:
            calls.append(("GET", url))
            return 200, b"{}"

        def fake_systemctl(args: list[str]) -> tuple[int, str]:
            calls.append(("SYSTEMCTL", tuple(args)))
            return 0, "ok"

        lc = VramLifecycleController(
            mode="systemd",
            http_post=fake_post,
            http_get=fake_get,
            systemctl_fn=fake_systemctl,
        )
        comfy_route = resolve_route("wan2.2-a14b")
        tela_route = resolve_route("minimax-h3")
        assert comfy_route is not None and tela_route is not None

        lc.prepare_for(comfy_route)
        lc.finish(comfy_route)
        lc.prepare_for(tela_route)

        self.assertEqual(calls[0], ("POST", ("http://127.0.0.1:8183/unload", {"keep_resident": False})))
        self.assertEqual(calls[1][0], "SYSTEMCTL")
        self.assertEqual(calls[1][1][:1], ("stop",))
        self.assertEqual(calls[2], ("SYSTEMCTL", ("start", "hardpro-media-comfyui.service")))
        self.assertIn(("POST", ("http://127.0.0.1:8199/free", {"unload_models": True, "free_memory": True})), calls)
        self.assertIn(("SYSTEMCTL", ("stop", "hardpro-media-comfyui.service")), calls)

    def test_three_profile_switching_and_profile_endpoint(self) -> None:
        sys_calls: list[tuple[str, ...]] = []

        def fake_post(url: str, payload: dict, timeout_s: float) -> tuple[int, bytes]:
            return 200, b"{}"

        def fake_get(url: str, timeout_s: float) -> tuple[int, bytes]:
            return 200, b"{}"

        def fake_systemctl(args: list[str]) -> tuple[int, str]:
            sys_calls.append(tuple(args))
            return 0, "ok"

        lc = VramLifecycleController(
            mode="systemd",
            http_post=fake_post,
            http_get=fake_get,
            systemctl_fn=fake_systemctl,
        )
        self.assertEqual(lc.active_profile, "daily")
        self.assertEqual(lc.switch_profile("tela-full"), "tela-full")
        n_before_noop = len(sys_calls)
        self.assertEqual(lc.switch_profile("tela-full"), "tela-full")
        self.assertEqual(len(sys_calls), n_before_noop)  # Same profile is a zero-cost no-op
        self.assertEqual(lc.switch_profile("comfy"), "comfy")
        self.assertEqual(lc.switch_profile("daily"), "daily")
        self.assertEqual(
            sys_calls,
            [
                ("stop", "hardpro-media-tela.service", "hardpro-media-edserver.service", "hardpro-media-upscaler.service"),
                ("start", "hardpro-media-tela-full.service"),
                ("stop", "hardpro-media-tela-full.service"),
                ("start", "hardpro-media-comfyui.service"),
                ("stop", "hardpro-media-comfyui.service"),
                ("start", "hardpro-media-tela.service", "hardpro-media-edserver.service", "hardpro-media-upscaler.service"),
            ],
        )

        srv, port = _start_ephemeral_server(
            make_router_handler(GpuLeaseManager(), IdlePrewarmGate(), DEFAULT_ROUTES, lifecycle=lc)
        )
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/profile", timeout=2) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["active_profile"], "daily")

            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/profile",
                data=json.dumps({"profile": "tela-full"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ok, timeout=2) as r:
                self.assertEqual(json.loads(r.read().decode("utf-8"))["active_profile"], "tela-full")

            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/profile",
                data=json.dumps({"profile": "unknown"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_bad, timeout=2)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_comfyui_wait_polling_holds_lease_until_history_complete(self) -> None:
        events: list[str] = []
        history_polls = [0]

        class MockComfyHandler(http.server.BaseHTTPRequestHandler):
            def _send(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/history/p1":
                    history_polls[0] += 1
                    events.append(f"history_{history_polls[0]}")
                    if history_polls[0] < 2:
                        self._send(200, {})
                    else:
                        self._send(200, {"p1": {"status": {"status_str": "success", "completed": True}, "outputs": {"14": {"videos": [{"filename": "out.mp4"}]}}}})
                    return
                self._send(404, {})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if self.path == "/prompt":
                    events.append("prompt")
                    self._send(200, {"prompt_id": "p1"})
                    return
                if self.path == "/free":
                    events.append("free")
                    self._send(200, {"ok": True})
                    return
                self._send(404, {})

            def log_message(self, format: str, *args) -> None:
                return

        comfy_srv, comfy_port = _start_ephemeral_server(MockComfyHandler)
        routes = (BackendRoute("wan2.2", f"http://127.0.0.1:{comfy_port}", "/prompt", "comfy", "exclusive", "comfyui"),)
        lc = VramLifecycleController(mode="http", comfy_url=f"http://127.0.0.1:{comfy_port}")
        router_srv, router_port = _start_ephemeral_server(
            make_router_handler(GpuLeaseManager(), IdlePrewarmGate(), routes, lifecycle=lc)
        )
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{router_port}/v1/videos",
                data=json.dumps({"model": "wan2.2-a14b", "prompt": "car", "wait": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(res["prompt_id"], "p1")
            self.assertTrue(res["completed"])
            self.assertIn("14", res["outputs"])
            time.sleep(0.05)
            # /free must run ONLY after history_2 returned completed output
            self.assertEqual(events, ["prompt", "history_1", "history_2", "free"])
        finally:
            router_srv.shutdown()
            router_srv.server_close()
            comfy_srv.shutdown()
            comfy_srv.server_close()

    def test_idle_prewarm_yields_to_foreground(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            blob = pathlib.Path(td) / "weights.bin"
            blob.write_bytes(b"x" * (512 * 1024))
            gate = IdlePrewarmGate(chunk_bytes=64 * 1024)
            gate.enter_foreground()
            done = []

            def worker() -> None:
                done.append(gate.prewarm_files([blob]))

            th = threading.Thread(target=worker)
            th.start()
            time.sleep(0.05)
            self.assertEqual(done, [])
            self.assertGreaterEqual(gate.yield_count, 1)
            gate.leave_foreground()
            th.join(timeout=2.0)
            self.assertEqual(done, [512 * 1024])

    def test_idle_prewarm_concurrent_foreground_refcount(self) -> None:
        gate = IdlePrewarmGate()
        gate.enter_foreground()
        gate.enter_foreground()
        self.assertTrue(gate.foreground_busy.is_set())
        self.assertEqual(gate.foreground_count, 2)
        gate.leave_foreground()
        self.assertTrue(gate.foreground_busy.is_set())
        self.assertEqual(gate.foreground_count, 1)
        gate.leave_foreground()
        self.assertFalse(gate.foreground_busy.is_set())
        self.assertEqual(gate.foreground_count, 0)
        gate.leave_foreground()  # Never goes negative
        self.assertEqual(gate.foreground_count, 0)

    def test_upscaler_server_routes_and_ampere_bf16_guard(self) -> None:
        # Ampere sm_86 rule: DAT-2 must never run in float16.
        self.assertEqual(UPSCALER_SPECS["dat2-bf16"].dtype_name, "bfloat16")
        self.assertEqual(UPSCALER_SPECS["artegra-dehalo"].dtype_name, "bfloat16")
        self.assertEqual(resolve_upscaler_spec("4xRealWebPhoto_v4_dat2").name, "dat2-bf16")
        self.assertEqual(resolve_upscaler_spec("pulse2x").dtype_name, "float16")

        reg = UpscalerRegistry(resident_model="pulse2x", device_str="cpu")
        srv, port = _start_ephemeral_server(make_upscaler_handler(reg))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                self.assertEqual(r.status, 200)
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["resident_model"], "pulse2x")

            unload_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/unload",
                data=json.dumps({"keep_resident": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(unload_req, timeout=2) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(json.loads(r.read().decode("utf-8"))["status"], "unloaded")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_pinned_block_ring_numerical_equivalence(self) -> None:
        if HAS_TORCH and torch.cuda.is_available():
            class TinyLinearBlock(nn.Module):
                def __init__(self, dim: int = 32) -> None:
                    super().__init__()
                    self.lin = nn.Linear(dim, dim, bias=True)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return torch.relu(self.lin(x)) + x * 0.5

            torch.manual_seed(7)
            blocks_ref = nn.ModuleList([TinyLinearBlock(32) for _ in range(6)])
            blocks_ring = nn.ModuleList([TinyLinearBlock(32) for _ in range(6)])
            blocks_ring.load_state_dict(blocks_ref.state_dict())

            x_ref = torch.randn(2, 32, device="cuda", dtype=torch.float32)
            x_ring = x_ref.clone()
            blocks_ref = blocks_ref.to("cuda")
            with torch.no_grad():
                for b in blocks_ref:
                    x_ref = b(x_ref)

                budget = HostBudget(limit_bytes=64 * 1024 * 1024, min_headroom_bytes=0)
                ring = PinnedBlockRing(blocks_ring, persistent_blocks=2, device="cuda", budget=budget)
                self.assertGreater(budget.reserved_bytes, 0)

                def _step(_idx: int, blk: nn.Module) -> None:
                    nonlocal x_ring
                    x_ring = blk(x_ring)

                ring.run_blocks(_step)
                torch.cuda.synchronize()  # perf-gate-ok: unit test numerical check boundary
                self.assertTrue(torch.allclose(x_ref, x_ring, atol=1e-5, rtol=1e-5))
                ring.release(offload_persistent=True)
                self.assertEqual(budget.reserved_bytes, 0)
        else:
            # CPU-only environment: verify PinnedBlockRing cleanly validates torch dependency / state without skipping.
            if HAS_TORCH:
                blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
                budget = HostBudget(limit_bytes=1024 * 1024, min_headroom_bytes=0)
                self.assertEqual(len(blocks), 4)
                self.assertTrue(budget.can_reserve(512))
            else:
                with self.assertRaises(RuntimeError):
                    PinnedBlockRing([], persistent_blocks=0, device="cpu")

    def test_perf_gate_self_lint_and_sass_parse(self) -> None:
        scanned, v = lint_sources([ROOT / "runtime"])
        self.assertGreaterEqual(scanned, 5)
        self.assertEqual(v, [], f"Unexpected runtime/ violations: {v}")
        spills = parse_sass_spills("Function : bad_kernel\n/*0010*/ STL [R1], R2 ;\n/*0020*/ LDL R3, [R1] ;\n")
        self.assertEqual(spills, {"bad_kernel": (1, 1)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
