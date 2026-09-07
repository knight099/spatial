"""Pixel arithmetic shared by the appearance verifiers, in one place.

Presence, absence, counting and measurement all ask variations of the same question: which
pixels inside this rectangle of desk differ from the empty desk, and how big is that in
millimetres? Answering it three times would be three thresholds to keep in step.

Two rules hold throughout:

- **Nothing is measured on a raw camera frame.** The comparison is between the current
  `NormalizedFrame.albedo` and the clear-desk reference's, so a white panel the projector is
  painting cannot masquerade as a part (spec §4.4).
- **A pixel that either frame called unreliable is not evidence.** It is excluded from both
  the numerator and the denominator, and the caller is told how much of the region survived
  so it can refuse rather than average over what it could not see.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.desk_sense.occupancy import ALBEDO_DELTA
from core.guidance.models import Point
from core.surface.scene import RectMM
from core.surface.units import point_mm_to_m

# The same threshold the occupancy grid uses, imported rather than restated: "this patch of
# desk differs from the empty desk" must mean one thing across the system.
DEVIATION_DELTA = ALBEDO_DELTA

# Below this fraction of the part's expected area, a blob is sensor noise rather than a
# thing. Above it and below the identity band, it is something we cannot name — which is
# `UNCERTAIN`, never "not there".
NOISE_FRACTION = 0.2


@dataclass(frozen=True)
class RegionObservation:
    """What differs from the empty desk inside one rectangle of desk.

    `mm2_per_px` is derived from this region's own mask rather than from the homography's
    determinant: the rectangle's millimetre area is known exactly, so dividing it by the
    pixels it actually covered is both simpler and correct under perspective.
    """

    deviation: NDArray[np.bool_]
    usable: NDArray[np.bool_]
    region: NDArray[np.bool_]
    mm2_per_px: float
    #: How the pixels above become millimetres of desk. Kept here because a *length* cannot
    #: be recovered from `mm2_per_px`: a camera pixel is not square in desk millimetres, so
    #: scaling a pixel length by its square root understates one axis and overstates the
    #: other. Any length below is measured after mapping through this.
    calibration: PlanarCalibration

    @property
    def deviating_area_mm2(self) -> float:
        return float(self.deviation.sum()) * self.mm2_per_px

    @property
    def usable_fraction(self) -> float:
        covered = int(self.region.sum())
        if covered == 0:
            return 0.0
        return float(self.usable.sum()) / covered

    def points_mm(self, mask: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
        """The deviating pixels as desk millimetres, `(N, 2)`.

        Through the calibration's own homography, so the answer is right under perspective
        and under non-square pixels alike. Empty when nothing deviates.
        """
        rows, columns = np.nonzero(self.deviation if mask is None else mask)
        if rows.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        pixels = np.stack([columns, rows], axis=1).astype(np.float64)
        return np.asarray(
            self.calibration.camera_to_desk().apply_many(pixels) * 1000.0,
            dtype=np.float64,
        )

    def bounds_mm(self) -> tuple[float, float] | None:
        """The deviating pixels' extent in desk millimetres — width, height — or `None`.

        A part's identity is not its area: a 20 x 50 mm part and a 40 x 25 mm part cover the
        same 1000 mm², so an area-only check passes the wrong part. The extent is the
        cheapest thing that separates them without a trained detector.
        """
        points = self.points_mm()
        if points.shape[0] == 0:
            return None
        span = points.max(axis=0) - points.min(axis=0)
        return (float(span[0]), float(span[1]))


def region_corners_px(
    calibration: PlanarCalibration, region_mm: RectMM
) -> NDArray[np.float64]:
    """The region's four corners in camera pixels.

    Desk millimetres to desk metres through `core.surface.units`, then to camera pixels
    through the calibration's own homography inverted. No second solver, and no second
    metre/millimetre seam.
    """
    desk_to_camera = calibration.camera_to_desk().inverse()
    corners_mm: tuple[Point, ...] = (
        (region_mm.x_mm, region_mm.y_mm),
        (region_mm.x_mm + region_mm.w_mm, region_mm.y_mm),
        (region_mm.x_mm + region_mm.w_mm, region_mm.y_mm + region_mm.h_mm),
        (region_mm.x_mm, region_mm.y_mm + region_mm.h_mm),
    )
    return np.asarray(
        [desk_to_camera.apply(point_mm_to_m(point)) for point in corners_mm],
        dtype=np.float64,
    )


def region_mask(
    shape: tuple[int, ...], calibration: PlanarCalibration, region_mm: RectMM
) -> NDArray[np.bool_]:
    """Which camera pixels fall inside a rectangle of desk."""
    mask = np.zeros((shape[0], shape[1]), dtype=np.uint8)
    corners = region_corners_px(calibration, region_mm).round().astype(np.int32)
    cv2.fillPoly(mask, [corners], 1)
    return np.asarray(mask.astype(bool), dtype=np.bool_)


def observe_region(
    frame: NormalizedFrame,
    reference: NormalizedFrame,
    calibration: PlanarCalibration,
    region_mm: RectMM,
    *,
    delta: float = DEVIATION_DELTA,
) -> RegionObservation:
    """Compare a rectangle of desk against the same rectangle of empty desk."""
    mask = region_mask(frame.albedo.shape, calibration, region_mm)
    usable = mask & frame.reliable & reference.reliable
    deviation = usable & (np.abs(frame.albedo - reference.albedo) >= delta)
    covered = int(mask.sum())
    area_mm2 = region_mm.w_mm * region_mm.h_mm
    return RegionObservation(
        deviation=np.asarray(deviation, dtype=np.bool_),
        usable=np.asarray(usable, dtype=np.bool_),
        region=mask,
        mm2_per_px=(area_mm2 / covered) if covered else 0.0,
        calibration=calibration,
    )


def polygon_area_mm2(outline_mm: tuple[Point, ...]) -> float:
    """The shoelace area of a part's outline. `0.0` for anything degenerate."""
    if len(outline_mm) < 3:
        return 0.0
    xs = np.asarray([point[0] for point in outline_mm], dtype=np.float64)
    ys = np.asarray([point[1] for point in outline_mm], dtype=np.float64)
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)


@dataclass(frozen=True)
class Blob:
    """One deviating thing, measured along its own axes rather than the camera's."""

    long_mm: float
    short_mm: float
    area_mm2: float


def largest_blob(observation: RegionObservation) -> Blob | None:
    """The biggest deviating thing in the region, or `None` when nothing deviates.

    Two decisions, and each is a test in `tests/test_stage5_5_measurement.py`:

    - The lengths come from a minimum-area rectangle rather than from a bounding box, so a
      part lying at 45° measures its own length instead of about 70 % of it. A measurement
      that changes when the operator turns the part is not a measurement.
    - The rectangle is fitted in desk millimetres, not in pixels, because a camera pixel is
      not square on the desk: scaling a pixel length by `sqrt(mm2_per_px)` understated a
      60 mm bar as 51 mm on this desk's own geometry.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        observation.deviation.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None
    label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    points_mm = observation.points_mm(np.asarray(labels == label, dtype=np.bool_))
    _centre, sides_mm, _angle = cv2.minAreaRect(points_mm.astype(np.float32))
    long_mm, short_mm = sorted((float(sides_mm[0]), float(sides_mm[1])), reverse=True)
    return Blob(
        long_mm=long_mm,
        short_mm=short_mm,
        area_mm2=float(stats[label, cv2.CC_STAT_AREA]) * observation.mm2_per_px,
    )


def component_areas_mm2(observation: RegionObservation) -> tuple[float, ...]:
    """Each deviating thing's area in square millimetres, largest first.

    Areas only. A per-component *length* belongs to `largest_blob`, which fits it in desk
    millimetres — a length scaled off `mm2_per_px` would be wrong on non-square pixels, and
    an unused wrong number is a trap for the next caller.
    """
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        observation.deviation.astype(np.uint8), connectivity=8
    )
    found = [
        float(stats[index, cv2.CC_STAT_AREA]) * observation.mm2_per_px
        for index in range(1, count)
    ]
    return tuple(sorted(found, reverse=True))


__all__ = [
    "DEVIATION_DELTA",
    "NOISE_FRACTION",
    "Blob",
    "RegionObservation",
    "component_areas_mm2",
    "largest_blob",
    "observe_region",
    "polygon_area_mm2",
    "region_corners_px",
    "region_mask",
]
