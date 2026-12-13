#!/usr/bin/env python3
"""Double-buffered async pinned-RAM block ring with host-memory budget guard.

Combines three architectural ideas observed across audited engines:
  - sfumato-ai/tela (native/src/plan/cache.cu): 2-slot GPU staging ring overlapped
    via async H2D copy stream + CUDA events for zero-penalty block streaming.
  - vipshop/cache-dit (cache_dit/offload/layerwise.py): persistent resident bins
    paired with explicit host pinned mirrors.
  - creatify-ai/native-video-inference (core_infra/src/pinned_weights.rs): strict
    HostBudget admission check against /proc/meminfo MemAvailable headroom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU-only hosts still run HostBudget logic
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def read_mem_available_bytes() -> Optional[int]:
    """Read Linux MemAvailable in bytes; returns None on non-Linux hosts."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


@dataclass
class HostBudget:
    """Bounded host-RAM reservation tracker preventing swap-inducing pinning."""

    limit_bytes: int
    min_headroom_bytes: int = 8 * 1024 ** 3
    reserved_bytes: int = 0

    @classmethod
    def from_system(cls, safety_fraction: float = 0.70, min_headroom_gib: float = 16.0) -> "HostBudget":
        avail = read_mem_available_bytes()
        headroom = int(min_headroom_gib * 1024 ** 3)
        if avail is None:
            return cls(limit_bytes=32 * 1024 ** 3, min_headroom_bytes=headroom)
        usable = max(0, min(int(avail * safety_fraction), avail - headroom))
        return cls(limit_bytes=usable, min_headroom_bytes=headroom)

    def can_reserve(self, num_bytes: int) -> bool:
        if num_bytes < 0 or self.reserved_bytes + num_bytes > self.limit_bytes:
            return False
        avail = read_mem_available_bytes()
        # Live MemAvailable already reflects previously pinned allocations, so check only the marginal request.
        if avail is not None and avail - num_bytes < self.min_headroom_bytes:
            return False
        return True

    def reserve(self, num_bytes: int) -> None:
        if not self.can_reserve(num_bytes):
            raise MemoryError(
                f"HostBudget exceeded: requested={num_bytes / 1024**3:.2f} GiB, "
                f"reserved={self.reserved_bytes / 1024**3:.2f} GiB, "
                f"limit={self.limit_bytes / 1024**3:.2f} GiB"
            )
        self.reserved_bytes += num_bytes

    def release(self, num_bytes: int) -> None:
        self.reserved_bytes = max(0, self.reserved_bytes - max(0, num_bytes))


def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class _BlockHostMirror:
    """Packs a block's parameters + buffers into one flat pinned CPU tensor."""

    def __init__(self, block: nn.Module, budget: HostBudget) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for _BlockHostMirror")
        tensors = [p.data for p in block.parameters()] + [b.data for b in block.buffers()]
        self.shapes = [t.shape for t in tensors]
        self.dtypes = [t.dtype for t in tensors]
        self.nbytes_each = [_tensor_nbytes(t) for t in tensors]
        # Align each tensor slice to 64 bytes for clean DMA transfers.
        offsets: List[int] = []
        cursor = 0
        for nb in self.nbytes_each:
            offsets.append(cursor)
            cursor += ((nb + 63) // 64) * 64
        self.offsets = offsets
        self.total_bytes = max(64, cursor)
        budget.reserve(self.total_bytes)
        self.budget = budget
        self.host_slab = torch.empty(self.total_bytes, dtype=torch.uint8, pin_memory=True)  # perf-gate-ok: guarded by HostBudget.reserve
        for t, off, nb in zip(tensors, offsets, self.nbytes_each):
            if nb > 0:
                src = t.detach().to(device="cpu", copy=False).contiguous().view(-1).view(torch.uint8)
                self.host_slab[off : off + nb].copy_(src)
                t.data = torch.empty(0, dtype=t.dtype, device="cpu")
        self.block = block

    def bind_stage_views(self, gpu_slab: torch.Tensor) -> None:
        tensors = list(self.block.parameters()) + list(self.block.buffers())
        for holder, shape, dtype, off, nb in zip(tensors, self.shapes, self.dtypes, self.offsets, self.nbytes_each):
            if nb == 0:
                holder.data = torch.empty(shape, dtype=dtype, device=gpu_slab.device)
            else:
                holder.data = gpu_slab[off : off + nb].view(dtype).view(shape)

    def copy_to_gpu_async(self, gpu_slab: torch.Tensor, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            gpu_slab[: self.total_bytes].copy_(self.host_slab, non_blocking=True)


class PinnedBlockRing:
    """Streams non-resident transformer blocks over an async 2-slot GPU staging ring."""

    def __init__(
        self,
        blocks: nn.ModuleList,
        persistent_blocks: int = 8,
        device: str | torch.device = "cuda",
        budget: Optional[HostBudget] = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for PinnedBlockRing")
        self.blocks = blocks
        self.device = torch.device(device)
        self.total_blocks = len(blocks)
        self.persistent_blocks = max(0, min(persistent_blocks, self.total_blocks))
        self.budget = budget or HostBudget.from_system()
        self.mirrors: dict[int, _BlockHostMirror] = {}

        for idx in range(self.persistent_blocks):
            self.blocks[idx].to(self.device)

        max_bytes = 0
        for idx in range(self.persistent_blocks, self.total_blocks):
            mirror = _BlockHostMirror(self.blocks[idx], self.budget)
            self.mirrors[idx] = mirror
            max_bytes = max(max_bytes, mirror.total_bytes)

        self.stage_slots: List[torch.Tensor] = []
        self.h2d_stream: Optional[torch.cuda.Stream] = None
        self.slot_ready: List[torch.cuda.Event] = []
        self.slot_free: List[torch.cuda.Event] = []
        if self.mirrors:
            self.stage_slots = [
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
            ]
            self.h2d_stream = torch.cuda.Stream(device=self.device)
            self.slot_ready = [torch.cuda.Event(), torch.cuda.Event()]
            self.slot_free = [torch.cuda.Event(), torch.cuda.Event()]

    def _prefetch(self, block_idx: int, slot: int) -> None:
        assert self.h2d_stream is not None
        self.h2d_stream.wait_event(self.slot_free[slot])
        self.mirrors[block_idx].copy_to_gpu_async(self.stage_slots[slot], self.h2d_stream)
        self.slot_ready[slot].record(self.h2d_stream)

    def run_blocks(self, step_fn: Callable[[int, nn.Module], None], indices: Optional[Iterable[int]] = None) -> None:
        """Execute blocks via `step_fn(idx, block)` with double-buffered H2D prefetch."""
        order = list(range(self.total_blocks)) if indices is None else list(indices)
        streamed = [i for i in order if i >= self.persistent_blocks]
        compute_stream = torch.cuda.current_stream(self.device)

        if streamed and self.h2d_stream is not None:
            # Record that both stage slots start free on the compute stream before issuing prefetch 0.
            self.slot_free[0].record(compute_stream)
            self.slot_free[1].record(compute_stream)
            self._prefetch(streamed[0], 0)

        streamed_pos = {b_idx: pos for pos, b_idx in enumerate(streamed)}
        for idx in order:
            if idx < self.persistent_blocks:
                step_fn(idx, self.blocks[idx])
                continue
            pos = streamed_pos[idx]
            slot = pos % 2
            # Enqueue prefetch for the next streamed block onto h2d_stream before waiting on slot.
            if pos + 1 < len(streamed):
                self._prefetch(streamed[pos + 1], (pos + 1) % 2)
            compute_stream.wait_event(self.slot_ready[slot])
            self.mirrors[idx].bind_stage_views(self.stage_slots[slot])
            step_fn(idx, self.blocks[idx])
            self.slot_free[slot].record(compute_stream)

    def release(self, offload_persistent: bool = False) -> None:
        """Release host pinned mirrors, GPU staging slabs, and optionally offload persistent blocks."""
        for mirror in self.mirrors.values():
            self.budget.release(mirror.total_bytes)
        self.mirrors.clear()
        self.stage_slots.clear()
        self.slot_ready.clear()
        self.slot_free.clear()
        self.h2d_stream = None
        if offload_persistent and torch is not None:
            for idx in range(self.persistent_blocks):
                self.blocks[idx].to("cpu")
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
