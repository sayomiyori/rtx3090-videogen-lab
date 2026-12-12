#!/usr/bin/env python3
"""Timestep residual cache combining DBCache probing and MagCache-style decay guards.

Designed to compose cleanly with either GPU-resident DiT blocks or PinnedBlockRing
so step-skipping reduces both compute FLOPs and PCIe weight streaming volume.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU-only hosts exercise cache state machine without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass
class CacheReport:
    """Honest per-trajectory telemetry for residual step skipping."""

    total_steps: int = 0
    executed_steps: int = 0
    cached_steps: int = 0
    step_diffs: List[float] = field(default_factory=list)

    @property
    def skip_ratio(self) -> float:
        return (self.cached_steps / self.total_steps) if self.total_steps else 0.0


class AdaptiveResidualCache:
    """Double-block residual cache over `nn.ModuleList` DiT blocks."""

    def __init__(
        self,
        num_steps: int,
        fn_probe_blocks: int = 2,
        warmup_steps: int = 3,
        tail_steps: int = 2,
        rel_l1_thresh: float = 0.14,
        max_consecutive_skips: int = 2,
        decay_gamma: float = 0.96,
    ) -> None:
        self.num_steps = num_steps
        self.fn_probe_blocks = max(1, fn_probe_blocks)
        self.warmup_steps = warmup_steps
        self.tail_steps = tail_steps
        self.rel_l1_thresh = rel_l1_thresh
        self.max_consecutive_skips = max_consecutive_skips
        self.decay_gamma = decay_gamma
        self.reset()

    def reset(self) -> None:
        self.report = CacheReport(total_steps=self.num_steps)
        self._prev_probe_out: Optional[torch.Tensor] = None
        self._cached_tail_residual: Optional[torch.Tensor] = None
        self._accum_error: float = 0.0
        self._consecutive_skips: int = 0

    @staticmethod
    def _rel_l1(a: torch.Tensor, b: torch.Tensor) -> float:
        denom = max(float(b.abs().mean().item()), 1e-6)
        return float((a - b).abs().mean().item() / denom)

    def step(
        self,
        step_idx: int,
        x_in: torch.Tensor,
        total_blocks: int,
        run_range: Callable[[range, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Execute one denoising step across `[0, total_blocks)` or reuse tail residual."""
        probe_end = min(self.fn_probe_blocks, total_blocks)
        h_after_probe = run_range(range(0, probe_end), x_in)

        in_window = self.warmup_steps <= step_idx < (self.num_steps - self.tail_steps)
        can_reuse = (
            in_window
            and self._prev_probe_out is not None
            and self._cached_tail_residual is not None
            and self._consecutive_skips < self.max_consecutive_skips
        )

        if can_reuse:
            diff = self._rel_l1(h_after_probe, self._prev_probe_out) * (self.decay_gamma ** max(0, step_idx - self.warmup_steps))
            self.report.step_diffs.append(round(diff, 5))
            if self._accum_error + diff <= self.rel_l1_thresh:
                self._accum_error += diff
                self._consecutive_skips += 1
                self.report.cached_steps += 1
                return h_after_probe + self._cached_tail_residual

        # Full pass on remaining blocks
        h_final = run_range(range(probe_end, total_blocks), h_after_probe)
        self._prev_probe_out = h_after_probe.detach()
        self._cached_tail_residual = (h_final - h_after_probe).detach()
        self._accum_error = 0.0
        self._consecutive_skips = 0
        self.report.executed_steps += 1
        return h_final
