from typing import Literal

from pydantic import BaseModel, Field

from core.room.point_cloud import RoomPointCloudFrame
from core.room.scan_session import RoomScanSessionDiagnostics


class RoomReconstructionEvidence(BaseModel):
    """Captured scan provenance for operator review; it never certifies metric reconstruction."""

    scan_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    ready_for_operator_validation: bool = False
    ready_for_metric_reconstruction: Literal[False] = False
    captured_frame_count: int = 0
    source_count: int = 0
    total_point_count: int = 0
    registered_frame_count: int = 0
    world_declared_frame_count: int = 0
    source_coordinate_frames: list[str] = Field(default_factory=list)
    operator_validation_blockers: list[str] = Field(default_factory=list)
    metric_reconstruction_blockers: list[str] = Field(
        default_factory=lambda: ["Physical sensor, calibration, and reconstruction validation are required"]
    )


class RoomReconstructionEvidenceEvaluator:
    """Summarizes captured point-cloud provenance without inferring reconstruction quality."""

    def evaluate(
        self,
        session: RoomScanSessionDiagnostics,
        frames: list[RoomPointCloudFrame],
    ) -> RoomReconstructionEvidence:
        registered_frames = [frame for frame in frames if frame.source_coordinate_frame is not None]
        world_declared_frames = [frame for frame in frames if frame.source_coordinate_frame is None]
        blockers: list[str] = []
        if not frames:
            blockers.append("Capture at least one WORLD-framed point-cloud frame")
        if world_declared_frames:
            blockers.append("Some captured frames lack source-frame registration provenance")
        if frames and not registered_frames:
            blockers.append("No captured frame was registered from a calibrated native sensor frame")
        return RoomReconstructionEvidence(
            scan_id=session.scan_id,
            status="ready" if not blockers else "unavailable",
            ready_for_operator_validation=not blockers,
            captured_frame_count=len(frames),
            source_count=len({frame.sensor_id for frame in frames}),
            total_point_count=sum(len(frame.points) for frame in frames),
            registered_frame_count=len(registered_frames),
            world_declared_frame_count=len(world_declared_frames),
            source_coordinate_frames=sorted(
                {frame.source_coordinate_frame for frame in registered_frames if frame.source_coordinate_frame is not None}
            ),
            operator_validation_blockers=blockers,
        )
