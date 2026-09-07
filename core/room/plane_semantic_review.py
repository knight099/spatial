from typing import Literal

from pydantic import BaseModel, Field

from core.room.plane_patch import PlanePatchSurfaceType
from core.room.plane_segmentation import RoomPlaneSegmentationDiagnostics, SegmentedPlaneCandidate


class PlaneSemanticReviewProposal(BaseModel):
    """One non-authoritative semantic suggestion for a segmented geometric plane."""

    index: int = Field(ge=1)
    orientation: Literal["horizontal", "vertical", "inclined"]
    suggested_surface_types: list[PlanePatchSurfaceType] = Field(min_length=1)
    rationale: str


class RoomPlaneSemanticReview(BaseModel):
    """Cross-plane semantic review guidance that never changes the room model."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    requires_operator_review: bool = True
    proposals: list[PlaneSemanticReviewProposal] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)


class RoomPlaneSemanticReviewEvaluator:
    """Ranks geometry-only semantic suggestions across segmented WORLD planes."""

    def __init__(
        self,
        horizontal_alignment_threshold: float = 0.9,
        vertical_alignment_threshold: float = 0.2,
    ) -> None:
        if not 0 < vertical_alignment_threshold < horizontal_alignment_threshold < 1:
            raise ValueError("Plane semantic review orientation thresholds are invalid")
        self.horizontal_alignment_threshold = horizontal_alignment_threshold
        self.vertical_alignment_threshold = vertical_alignment_threshold

    def evaluate(self, segments: RoomPlaneSegmentationDiagnostics) -> RoomPlaneSemanticReview:
        if segments.status != "ready" or not segments.candidates:
            return RoomPlaneSemanticReview(
                room_id=segments.room_id,
                blockers=["High-quality segmented plane candidates are required for semantic review"],
            )
        horizontal = [
            candidate
            for candidate in segments.candidates
            if abs(candidate.plane.normal.z) >= self.horizontal_alignment_threshold
        ]
        lowest_horizontal = min(horizontal, key=lambda candidate: candidate.plane.origin.z) if horizontal else None
        highest_horizontal = max(horizontal, key=lambda candidate: candidate.plane.origin.z) if len(horizontal) >= 2 else None
        proposals = [
            self._proposal(candidate, lowest_horizontal, highest_horizontal)
            for candidate in sorted(segments.candidates, key=lambda candidate: candidate.index)
        ]
        return RoomPlaneSemanticReview(
            room_id=segments.room_id,
            status="ready",
            proposals=proposals,
        )

    def _proposal(
        self,
        candidate: SegmentedPlaneCandidate,
        lowest_horizontal: SegmentedPlaneCandidate | None,
        highest_horizontal: SegmentedPlaneCandidate | None,
    ) -> PlaneSemanticReviewProposal:
        world_up_alignment = abs(candidate.plane.normal.z)
        if world_up_alignment >= self.horizontal_alignment_threshold:
            if candidate.index == (None if lowest_horizontal is None else lowest_horizontal.index) and highest_horizontal is not None:
                return PlaneSemanticReviewProposal(
                    index=candidate.index,
                    orientation="horizontal",
                    suggested_surface_types=["floor", "table", "desk", "ceiling"],
                    rationale="This is the lowest horizontal segmented plane in WORLD; review it first as a floor candidate",
                )
            if candidate.index == (None if highest_horizontal is None else highest_horizontal.index):
                return PlaneSemanticReviewProposal(
                    index=candidate.index,
                    orientation="horizontal",
                    suggested_surface_types=["ceiling", "table", "desk", "floor"],
                    rationale="This is the highest horizontal segmented plane in WORLD; review it first as a ceiling candidate",
                )
            return PlaneSemanticReviewProposal(
                index=candidate.index,
                orientation="horizontal",
                suggested_surface_types=["table", "desk", "floor", "ceiling"],
                rationale="This horizontal plane has no unique floor or ceiling role; review it as furniture or a boundary candidate",
            )
        if world_up_alignment <= self.vertical_alignment_threshold:
            return PlaneSemanticReviewProposal(
                index=candidate.index,
                orientation="vertical",
                suggested_surface_types=["wall", "door", "window"],
                rationale="This segmented plane is vertical in WORLD; review it as a wall, door, or window candidate",
            )
        return PlaneSemanticReviewProposal(
            index=candidate.index,
            orientation="inclined",
            suggested_surface_types=["obstacle", "unknown"],
            rationale="This segmented plane is inclined in WORLD; review it as an obstacle or leave it unlabelled",
        )
