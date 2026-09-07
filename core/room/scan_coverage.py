from typing import Literal

from pydantic import BaseModel

from core.room.models import RoomModel
from core.room.point_cloud import RoomPointCloudFrame
from core.room.scan_session import RoomScanSessionDiagnostics
from core.room.spatial import RoomSpatialValidator


class RoomScanCoverageDiagnostics(BaseModel):
    """Room-bound coverage diagnostics for explicitly captured scan evidence."""

    scan_id: str | None = None
    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    captured_frame_count: int = 0
    source_count: int = 0
    total_point_count: int = 0
    inside_room_points: int = 0
    outside_room_points: int = 0
    unclassified_points: int = 0


class RoomScanCoverageAnalyzer:
    """Classifies captured WORLD points against explicit room bounds."""

    def __init__(self) -> None:
        self.validator = RoomSpatialValidator()

    def analyze(
        self,
        session: RoomScanSessionDiagnostics,
        frames: list[RoomPointCloudFrame],
        room: RoomModel | None,
    ) -> RoomScanCoverageDiagnostics:
        inside_room_points = 0
        outside_room_points = 0
        unclassified_points = 0
        for frame in frames:
            for point in frame.points:
                contained = None if room is None else self.validator.contains_point(room, point)
                if contained is True:
                    inside_room_points += 1
                elif contained is False:
                    outside_room_points += 1
                else:
                    unclassified_points += 1
        return RoomScanCoverageDiagnostics(
            scan_id=session.scan_id,
            room_id=None if room is None else room.id,
            status="ready" if frames else "unavailable",
            captured_frame_count=len(frames),
            source_count=len({frame.sensor_id for frame in frames}),
            total_point_count=sum(len(frame.points) for frame in frames),
            inside_room_points=inside_room_points,
            outside_room_points=outside_room_points,
            unclassified_points=unclassified_points,
        )
