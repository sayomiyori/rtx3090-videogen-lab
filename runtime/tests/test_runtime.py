#!/usr/bin/env python3
"""Unit tests for runtime/{pinned_ring,residual_cache,media_router,perf_gate}.py."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import threading
import time
import unittest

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

from runtime.media_router import GpuLeaseManager, IdlePrewarmGate, resolve_route
from runtime.perf_gate import lint_sources, parse_sass_spills
from runtime.pinned_ring import HostBudget
from runtime.residual_cache import AdaptiveResidualCache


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
        self.assertEqual(resolve_route("realplksr-4x").kind, "upscale_realtime")
        self.assertIsNone(resolve_route("unknown-model"))

        lease = GpuLeaseManager()
        self.assertTrue(lease.acquire("minimax-h3", timeout_s=0.1))
        self.assertFalse(lease.acquire("wan2.2", timeout_s=0.05))
        lease.release()
        self.assertTrue(lease.acquire("wan2.2", timeout_s=0.1))
        lease.release()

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

    def test_perf_gate_self_lint_and_sass_parse(self) -> None:
        scanned, v = lint_sources([ROOT / "runtime"])
        self.assertGreaterEqual(scanned, 4)
        self.assertEqual(v, [], f"Unexpected runtime/ violations: {v}")
        spills = parse_sass_spills("Function : bad_kernel\n/*0010*/ STL [R1], R2 ;\n/*0020*/ LDL R3, [R1] ;\n")
        self.assertEqual(spills, {"bad_kernel": (1, 1)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
