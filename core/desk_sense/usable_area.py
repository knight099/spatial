"""Where projected content will actually be readable.

Free is not the same as usable. A cell can be physically clear and still be a bad
place to draw: a dark surface swallows the projection, a glossy or already-bright
one washes it out. Legibility scores that separately from occupancy so layout can
prefer the good parts of the desk instead of merely the empty parts.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from core.desk_sense.models import Occupancy, SurfaceRegion
from core.desk_sense.normalize import NormalizedFrame

IDEAL_ALBEDO = 0.45
MIN_SAMPLES = 16


def estimate_legibility(
    frame: NormalizedFrame,
    region: SurfaceRegion,
    desk_x: NDArray[np.float64],
    desk_y: NDArray[np.float64],
) -> float:
    x, y, width, height = region.bounds_m
    mask = (desk_x >= x) & (desk_x < x + width) & (desk_y >= y) & (desk_y < y + height)
    usable = mask & frame.reliable
    if usable.sum() < MIN_SAMPLES:
        return 0.0

    albedo = frame.albedo[usable]
    mean = float(albedo.mean())
    # Distance from the ideal mid-grey, normalized so 0.45 scores 1.0 and both
    # black and white score 0.
    distance = abs(mean - IDEAL_ALBEDO) / max(IDEAL_ALBEDO, 1.0 - IDEAL_ALBEDO)
    uniformity = 1.0 - min(1.0, float(albedo.std()) * 2.0)
    return float(np.clip((1.0 - distance) * 0.7 + uniformity * 0.3, 0.0, 1.0))


def annotate_legibility(
    regions: Sequence[SurfaceRegion],
    frame: NormalizedFrame,
    desk_x: NDArray[np.float64],
    desk_y: NDArray[np.float64],
) -> tuple[SurfaceRegion, ...]:
    return tuple(
        region.model_copy(update={"legibility": estimate_legibility(frame, region, desk_x, desk_y)})
        for region in regions
    )


def usable_polygon(
    regions: Sequence[SurfaceRegion],
    *,
    min_legibility: float = 0.5,
) -> tuple[tuple[float, float], ...]:
    corners: list[tuple[float, float]] = []
    for region in regions:
        if region.occupancy is not Occupancy.free or region.legibility < min_legibility:
            continue
        x, y, width, height = region.bounds_m
        corners.extend(((x, y), (x + width, y), (x + width, y + height), (x, y + height)))
    if len(corners) < 3:
        return ()
    # OpenCV returns an (N, 1, 2) array; reshape rather than index through the stub's
    # loose element type.
    hull = np.asarray(cv2.convexHull(np.asarray(corners, dtype=np.float32))).reshape(-1, 2)
    return tuple((float(point[0]), float(point[1])) for point in hull)
