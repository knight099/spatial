"""The projector raster inside the server: when there is one, and how often.

`core.surface.raster.rasterize` is pure and cheap, but it is not free: a warp per call
over a full projector frame. The perception loop asks for it every observation, and an
idle desk's scene does not change between them, so it is cached against the
`SceneStore` version — the one number that says whether what the projector is painting
has changed.

Two things must be true before there is a raster at all, and each is a `None` rather
than a guess:

- **A calibration**, because a raster is projector pixels and the desk→projector
  homography is what puts millimetres there.
- **A connected surface**, because the raster claims light. Nothing is painting the
  scene when no surface client is attached, and claiming light on a dark desk makes
  normalization divide by it and report an object nobody put down. A headless server
  is a supported configuration, so this branch stays live and stays tested.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from apps.spatial_server.settings_parsing import parse_display_resolution
from core.calibration.models import PlanarCalibration
from core.config import settings
from core.surface import SceneStore
from core.surface.raster import rasterize

# Scene version, calibration id, projector resolution: change any one and the raster the
# projector is painting is a different image.
CacheKey = tuple[int, str, tuple[int, int]]


@dataclass
class RasterRuntime:
    # Rasters actually rendered. Counted for the same reason `perception_failures` is:
    # a cache that silently stopped caching is a cost nothing would report.
    renders: int = 0
    cached: tuple[CacheKey, NDArray[np.uint8]] | None = field(default=None, repr=False)

    def image_fn(
        self, store: SceneStore, calibration: PlanarCalibration | None, connections: int
    ) -> Callable[[], NDArray[np.uint8]] | None:
        """The callable `desk_projector_image` hands to Desk Sense, or `None`.

        Deferred rather than eager: the raster is only wanted by an observation that got
        a camera frame, and rendering one per perception cycle regardless would be work
        for a desk whose camera returned nothing.
        """
        if calibration is None or connections <= 0:
            return None
        return lambda: self.image(store, calibration)

    def image(self, store: SceneStore, calibration: PlanarCalibration) -> NDArray[np.uint8]:
        resolution = parse_display_resolution(settings.projector_resolution)
        key: CacheKey = (store.version, calibration.id, resolution)
        cached = self.cached
        if cached is not None and cached[0] == key:
            return cached[1]
        raster = rasterize(store.scene, calibration, resolution)
        self.renders += 1
        self.cached = (key, raster)
        return raster
