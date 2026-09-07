"""Desk Sense state.

Three-state occupancy is deliberate. A surface region the system cannot see
reliably — because projector normalization was unreliable there, or a hand was in
the way — is `unknown`, and `unknown` is never treated as `free`. Collapsing it to
a boolean would make the system confidently place UI on top of a customer's part.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

BoundsM = tuple[float, float, float, float]

# Calibration must be at least twice as accurate as the tolerance it is asked to
# judge. Anything closer and the measurement is dominated by our own error.
ACCURACY_SAFETY_FACTOR = 2.0


class Occupancy(StrEnum):
    free = "free"
    occupied = "occupied"
    unknown = "unknown"


class ScaleSource(StrEnum):
    spoken_measurement = "spoken_measurement"
    charuco = "charuco"
    assumed = "assumed"


class CalibrationAccuracy(BaseModel):
    model_config = ConfigDict(frozen=True)

    rms_mm: float = Field(ge=0.0)
    p95_mm: float = Field(ge=0.0)
    inlier_count: int = Field(ge=0)
    sample_count: int = Field(ge=0)

    def is_sufficient_for(self, tolerance_mm: float) -> bool:
        if tolerance_mm <= 0.0:
            return False
        return tolerance_mm >= self.p95_mm * ACCURACY_SAFETY_FACTOR


class SurfaceRegion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    bounds_m: BoundsM
    occupancy: Occupancy = Occupancy.unknown
    legibility: float = Field(default=0.0, ge=0.0, le=1.0)
    reserved_by: str | None = None

    def contains(self, point_m: tuple[float, float]) -> bool:
        x, y, w, h = self.bounds_m
        return x <= point_m[0] <= x + w and y <= point_m[1] <= y + h

    def overlaps(self, bounds_m: BoundsM) -> bool:
        x, y, w, h = self.bounds_m
        ox, oy, ow, oh = bounds_m
        return x < ox + ow and ox < x + w and y < oy + oh and oy < y + h


class DeskSenseState(BaseModel):
    model_config = ConfigDict(frozen=True)

    desk_id: str
    calibration_id: str
    accuracy: CalibrationAccuracy
    scale_source: ScaleSource
    regions: tuple[SurfaceRegion, ...] = ()
    # One entry per region whose occupancy changed in the observation that produced this
    # state, from `OccupancyGrid.observe`. The service appends these to the world timeline
    # rather than re-deriving them, so "the occupancy changed" is defined in one place.
    transitions: tuple[tuple[str, Occupancy], ...] = ()
    usable_polygon_m: tuple[tuple[float, float], ...] = ()
    drift_score: float = Field(default=0.0, ge=0.0)
    needs_recalibration: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def region(self, region_id: str) -> SurfaceRegion | None:
        return next((item for item in self.regions if item.id == region_id), None)

    def free_regions(self) -> tuple[SurfaceRegion, ...]:
        return tuple(item for item in self.regions if item.occupancy is Occupancy.free)

    def is_usable_for(self, bounds_m: BoundsM, min_legibility: float = 0.5) -> bool:
        touched = [item for item in self.regions if item.overlaps(bounds_m)]
        if not touched:
            return False
        return all(
            item.occupancy is Occupancy.free and item.legibility >= min_legibility
            for item in touched
        )
