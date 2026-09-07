from typing import Literal

from pydantic import BaseModel, Field

from core.room.plane_segmentation import RoomPlaneSegmentationDiagnostics
from core.room.point_cloud import RoomPointCloudDiagnostics
from core.room.point_cloud_fusion import RoomFusedPointCloud


class RoomScanReadiness(BaseModel):
    """Readiness for reviewing scan candidates, not for metric reconstruction."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    ready_for_plane_review: bool = False
    ready_for_metric_reconstruction: Literal[False] = False
    input_source_count: int = 0
    fused_point_count: int = 0
    plane_candidate_count: int = 0
    blockers: list[str] = Field(default_factory=list)


class RoomScanReadinessEvaluator:
    """Reports minimum evidence required to review point-cloud plane candidates."""

    def __init__(self, min_fused_points: int = 100, min_plane_candidates: int = 2) -> None:
        if min_fused_points < 3 or min_plane_candidates <= 0:
            raise ValueError("Room scan readiness thresholds are invalid")
        self.min_fused_points = min_fused_points
        self.min_plane_candidates = min_plane_candidates

    def evaluate(
        self,
        point_cloud: RoomPointCloudDiagnostics,
        fused: RoomFusedPointCloud,
        planes: RoomPlaneSegmentationDiagnostics,
    ) -> RoomScanReadiness:
        blockers: list[str] = []
        if point_cloud.source_count == 0:
            blockers.append("No WORLD-framed point-cloud source is available")
        if fused.status != "ready":
            blockers.append("Fused point-cloud evidence is unavailable")
        elif fused.fused_point_count < self.min_fused_points:
            blockers.append(
                f"At least {self.min_fused_points} fused points are required for plane review"
            )
        if len(planes.candidates) < self.min_plane_candidates:
            blockers.append(
                f"At least {self.min_plane_candidates} unlabelled plane candidates are required"
            )
        return RoomScanReadiness(
            room_id=point_cloud.room_id,
            status="ready" if not blockers else "unavailable",
            ready_for_plane_review=not blockers,
            input_source_count=point_cloud.source_count,
            fused_point_count=fused.fused_point_count,
            plane_candidate_count=len(planes.candidates),
            blockers=blockers,
        )
