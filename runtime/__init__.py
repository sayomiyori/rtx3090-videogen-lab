"""Borrow-pattern runtime primitives for single-GPU media nodes with large host RAM."""

try:
    from .pinned_ring import HostBudget, PinnedBlockRing
    from .residual_cache import AdaptiveResidualCache, CacheReport
except ImportError:  # Allow stdlib-only usage of media_router and perf_gate without torch.
    HostBudget = None  # type: ignore[assignment,misc]
    PinnedBlockRing = None  # type: ignore[assignment,misc]
    AdaptiveResidualCache = None  # type: ignore[assignment,misc]
    CacheReport = None  # type: ignore[assignment,misc]

__all__ = [
    "AdaptiveResidualCache",
    "CacheReport",
    "HostBudget",
    "PinnedBlockRing",
]
