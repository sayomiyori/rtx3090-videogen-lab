"""Borrow-pattern runtime primitives and serving modules for single-GPU media nodes."""

from .media_router import (
    BackendRoute,
    DEFAULT_ROUTES,
    GpuLeaseManager,
    IdlePrewarmGate,
    VALID_PROFILES,
    VramLifecycleController,
    adapt_request_payload,
    resolve_route,
)
from .upscaler_server import UPSCALER_SPECS, UpscalerRegistry, resolve_upscaler_spec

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
    "BackendRoute",
    "CacheReport",
    "DEFAULT_ROUTES",
    "GpuLeaseManager",
    "HostBudget",
    "IdlePrewarmGate",
    "PinnedBlockRing",
    "UPSCALER_SPECS",
    "UpscalerRegistry",
    "VALID_PROFILES",
    "VramLifecycleController",
    "adapt_request_payload",
    "resolve_route",
    "resolve_upscaler_spec",
]
