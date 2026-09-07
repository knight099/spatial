from typing import Literal

from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.room.plane_detection import DominantPlaneCandidate
from core.room.plane_patch import PlanePatchCandidate, PlanePatchSurfaceType


class PlanePatchSemanticHint(BaseModel):
    """Non-authoritative operator guidance for a stable geometric plane patch."""

    status: Literal["ready", "unavailable"] = "unavailable"
    orientation: Literal["horizontal", "vertical", "inclined", "unknown"] = "unknown"
    suggested_surface_types: list[PlanePatchSurfaceType] = Field(default_factory=list)
    normal_alignment_to_world_up: float | None = Field(default=None, ge=0, le=1)
    requires_operator_review: bool = True
    rationale: str


class PlanePatchSemanticHintEvaluator:
    """Suggests review labels from WORLD-axis orientation without classifying a room automatically."""

    def __init__(
        self,
        horizontal_alignment_threshold: float = 0.9,
        vertical_alignment_threshold: float = 0.2,
    ) -> None:
        if not 0 < vertical_alignment_threshold < horizontal_alignment_threshold < 1:
            raise ValueError("Plane semantic orientation thresholds are invalid")
        self.horizontal_alignment_threshold = horizontal_alignment_threshold
        self.vertical_alignment_threshold = vertical_alignment_threshold

    def evaluate(
        self,
        plane: DominantPlaneCandidate | None,
        patch: PlanePatchCandidate | None,
        room: RoomModel | None,
    ) -> PlanePatchSemanticHint:
        if plane is None or patch is None:
            return PlanePatchSemanticHint(
                rationale="A stable plane and convex footprint are required before semantic review guidance is available",
            )
        world_up_alignment = abs(plane.normal.z)
        if world_up_alignment >= self.horizontal_alignment_threshold:
            return self._horizontal_hint(plane, room, world_up_alignment)
        if world_up_alignment <= self.vertical_alignment_threshold:
            return PlanePatchSemanticHint(
                status="ready",
                orientation="vertical",
                suggested_surface_types=["wall", "door", "window"],
                normal_alignment_to_world_up=world_up_alignment,
                rationale="The patch normal is nearly perpendicular to WORLD up; review it as a wall, door, or window candidate",
            )
        return PlanePatchSemanticHint(
            status="ready",
            orientation="inclined",
            suggested_surface_types=["obstacle", "unknown"],
            normal_alignment_to_world_up=world_up_alignment,
            rationale="The patch is neither horizontal nor vertical in WORLD; review it as an obstacle or leave it unlabelled",
        )

    def _horizontal_hint(
        self,
        plane: DominantPlaneCandidate,
        room: RoomModel | None,
        world_up_alignment: float,
    ) -> PlanePatchSemanticHint:
        suggested_surface_types: list[PlanePatchSurfaceType] = ["floor", "ceiling", "desk", "table"]
        rationale = "The patch normal is aligned with WORLD up; review it as a floor, ceiling, desk, or table candidate"
        if room is not None and room.bounds_min is not None and room.bounds_max is not None:
            lower_distance = abs(plane.origin.z - room.bounds_min.z)
            upper_distance = abs(room.bounds_max.z - plane.origin.z)
            boundary_tolerance_m = max(0.1, (room.bounds_max.z - room.bounds_min.z) * 0.1)
            if lower_distance <= boundary_tolerance_m and lower_distance < upper_distance:
                suggested_surface_types = ["floor", "desk", "table", "ceiling"]
                rationale = "The horizontal patch is near the current room lower bound; review it first as a floor candidate"
            elif upper_distance <= boundary_tolerance_m and upper_distance < lower_distance:
                suggested_surface_types = ["ceiling", "table", "desk", "floor"]
                rationale = "The horizontal patch is near the current room upper bound; review it first as a ceiling candidate"
        return PlanePatchSemanticHint(
            status="ready",
            orientation="horizontal",
            suggested_surface_types=suggested_surface_types,
            normal_alignment_to_world_up=world_up_alignment,
            rationale=rationale,
        )
