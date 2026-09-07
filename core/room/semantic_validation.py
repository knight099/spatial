from math import sqrt
from typing import Literal

from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.world.models import Surface


class RoomSurfaceSemanticIssue(BaseModel):
    """One advisory mismatch between a declared surface role and its geometry."""

    surface_id: str | None = None
    code: str
    message: str


class RoomSurfaceSemanticValidation(BaseModel):
    """Read-only semantic consistency diagnostics for an explicit room model."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    requires_operator_review: bool = True
    checked_surface_count: int = 0
    issues: list[RoomSurfaceSemanticIssue] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)


class RoomSurfaceSemanticValidator:
    """Flags label/geometry inconsistencies without mutating room surfaces."""

    def __init__(
        self,
        horizontal_alignment_threshold: float = 0.9,
        vertical_alignment_threshold: float = 0.2,
        min_floor_ceiling_separation_m: float = 0.05,
    ) -> None:
        if not 0 < vertical_alignment_threshold < horizontal_alignment_threshold <= 1:
            raise ValueError("Surface orientation thresholds must be ordered between zero and one")
        if min_floor_ceiling_separation_m < 0:
            raise ValueError("Minimum floor/ceiling separation must be non-negative")
        self.horizontal_alignment_threshold = horizontal_alignment_threshold
        self.vertical_alignment_threshold = vertical_alignment_threshold
        self.min_floor_ceiling_separation_m = min_floor_ceiling_separation_m

    def validate(
        self,
        room: RoomModel | None,
        surfaces: list[Surface],
    ) -> RoomSurfaceSemanticValidation:
        if room is None:
            return RoomSurfaceSemanticValidation(
                blockers=["A semantic room model is required before surface validation"],
            )
        surfaces_by_id = {surface.id: surface for surface in surfaces}
        room_surfaces = [
            surfaces_by_id[surface_id]
            for surface_id in room.surface_ids
            if surface_id in surfaces_by_id
        ]
        issues = [
            RoomSurfaceSemanticIssue(
                surface_id=surface_id,
                code="missing_surface",
                message="The room references a surface that is not present in the active world",
            )
            for surface_id in room.surface_ids
            if surface_id not in surfaces_by_id
        ]
        for surface in room_surfaces:
            issues.extend(self._orientation_issues(surface))
        issues.extend(self._role_count_issues(room_surfaces))
        issues.extend(self._floor_ceiling_issues(room, surfaces_by_id))
        return RoomSurfaceSemanticValidation(
            room_id=room.id,
            status="ready",
            checked_surface_count=len(room_surfaces),
            issues=issues,
        )

    def _orientation_issues(self, surface: Surface) -> list[RoomSurfaceSemanticIssue]:
        normal_magnitude = sqrt(
            surface.normal.x**2 + surface.normal.y**2 + surface.normal.z**2
        )
        if normal_magnitude <= 1e-12:
            return [
                RoomSurfaceSemanticIssue(
                    surface_id=surface.id,
                    code="zero_normal",
                    message="The surface has a zero-length normal and cannot be checked against its semantic role",
                )
            ]
        world_up_alignment = abs(surface.normal.z) / normal_magnitude
        if surface.type in {"floor", "ceiling", "desk", "table", "paper"} and (
            world_up_alignment < self.horizontal_alignment_threshold
        ):
            return [
                RoomSurfaceSemanticIssue(
                    surface_id=surface.id,
                    code="expected_horizontal",
                    message=f"Declared {surface.type} surface is not sufficiently horizontal in WORLD",
                )
            ]
        if surface.type in {"wall", "door", "window"} and (
            world_up_alignment > self.vertical_alignment_threshold
        ):
            return [
                RoomSurfaceSemanticIssue(
                    surface_id=surface.id,
                    code="expected_vertical",
                    message=f"Declared {surface.type} surface is not sufficiently vertical in WORLD",
                )
            ]
        return []

    @staticmethod
    def _role_count_issues(surfaces: list[Surface]) -> list[RoomSurfaceSemanticIssue]:
        issues: list[RoomSurfaceSemanticIssue] = []
        for surface_type in ("floor", "ceiling"):
            matches = [surface for surface in surfaces if surface.type == surface_type]
            if len(matches) > 1:
                issues.append(
                    RoomSurfaceSemanticIssue(
                        code=f"multiple_{surface_type}_surfaces",
                        message=f"{len(matches)} {surface_type} surfaces are present; the room model uses only one primary {surface_type}",
                    )
                )
        return issues

    def _floor_ceiling_issues(
        self,
        room: RoomModel,
        surfaces_by_id: dict[str, Surface],
    ) -> list[RoomSurfaceSemanticIssue]:
        if room.floor_id is None or room.ceiling_id is None:
            return []
        floor = surfaces_by_id.get(room.floor_id)
        ceiling = surfaces_by_id.get(room.ceiling_id)
        if floor is None or ceiling is None:
            return []
        if ceiling.origin.z - floor.origin.z >= self.min_floor_ceiling_separation_m:
            return []
        return [
            RoomSurfaceSemanticIssue(
                code="floor_ceiling_order",
                message="The declared ceiling is not sufficiently above the declared floor in WORLD",
            )
        ]
