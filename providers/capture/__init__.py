"""Screen capture adapters: the platform half of `core.cast.source.CaptureSource`.

Here rather than in `core/cast/` because capture is per-OS, needs a permission a person grants
outside this process, and changes between releases — the same reasons every camera lives in
`devices/` and every vision model in `providers/vision/`. `core/` may not import `providers/`,
so the port and the refusal are on that side and the backend is on this one.
"""

from providers.capture.window import (
    WindowCaptureSource,
    WindowRegionSource,
    available_windows,
    capture_backend_available,
    display_regions,
)

__all__ = [
    "WindowCaptureSource",
    "WindowRegionSource",
    "available_windows",
    "capture_backend_available",
    "display_regions",
]
