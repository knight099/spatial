from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, Field

from core.geometry.transforms import Transform
from core.room.models import RoomModel
from core.room.spatial import RoomSpatialValidator
from core.world.models import Vector3


class RoomPointCloudFrame(BaseModel):
    """Bounded world-framed point-cloud input for future room reconstruction."""

    sensor_id: str = Field(min_length=1, max_length=96)
    frame_id: str = Field(min_length=1, max_length=96)
    coordinate_frame: str = "WORLD"
    source_coordinate_frame: str | None = None
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    points: list[Vector3] = Field(min_length=1, max_length=50_000)


class PointCloudSourceDiagnostics(BaseModel):
    sensor_id: str
    frame_id: str
    captured_at: datetime
    source_coordinate_frame: str | None = None
    point_count: int
    inside_room_points: int = 0
    outside_room_points: int = 0
    unclassified_points: int = 0


class RoomPointCloudDiagnostics(BaseModel):
    """Coverage diagnostics for the latest bounded point cloud from each sensor."""

    room_id: str | None = None
    source_count: int = 0
    registered_source_count: int = 0
    total_points: int = 0
    inside_room_points: int = 0
    outside_room_points: int = 0
    unclassified_points: int = 0
    sources: list[PointCloudSourceDiagnostics] = Field(default_factory=list)


class RoomPointCloudStore:
    """Stores one bounded latest point-cloud frame per sensor."""

    def __init__(self) -> None:
        self._frames: dict[str, RoomPointCloudFrame] = {}
        self.validator = RoomSpatialValidator()

    def upsert(self, frame: RoomPointCloudFrame) -> RoomPointCloudFrame:
        if frame.coordinate_frame != "WORLD":
            raise ValueError("Room point clouds must be transformed into the WORLD frame")
        self._frames[frame.sensor_id] = frame
        return frame

    def frames(self) -> list[RoomPointCloudFrame]:
        return [self._frames[sensor_id] for sensor_id in sorted(self._frames)]

    def diagnostics(self, room: RoomModel | None) -> RoomPointCloudDiagnostics:
        source_diagnostics: list[PointCloudSourceDiagnostics] = []
        for frame in self.frames():
            inside_room_points = 0
            outside_room_points = 0
            unclassified_points = 0
            for point in frame.points:
                contained = None if room is None else self.validator.contains_point(room, point)
                if contained is True:
                    inside_room_points += 1
                elif contained is False:
                    outside_room_points += 1
                else:
                    unclassified_points += 1
            source_diagnostics.append(
                PointCloudSourceDiagnostics(
                    sensor_id=frame.sensor_id,
                    frame_id=frame.frame_id,
                    captured_at=frame.captured_at,
                    source_coordinate_frame=frame.source_coordinate_frame,
                    point_count=len(frame.points),
                    inside_room_points=inside_room_points,
                    outside_room_points=outside_room_points,
                    unclassified_points=unclassified_points,
                )
            )
        return RoomPointCloudDiagnostics(
            room_id=None if room is None else room.id,
            source_count=len(source_diagnostics),
            registered_source_count=sum(
                source.source_coordinate_frame is not None for source in source_diagnostics
            ),
            total_points=sum(source.point_count for source in source_diagnostics),
            inside_room_points=sum(source.inside_room_points for source in source_diagnostics),
            outside_room_points=sum(source.outside_room_points for source in source_diagnostics),
            unclassified_points=sum(source.unclassified_points for source in source_diagnostics),
            sources=source_diagnostics,
        )


class RoomPointCloudRegistrar:
    """Registers bounded point clouds into WORLD through a named rigid transform."""

    def register(
        self,
        frame: RoomPointCloudFrame,
        transform_to_world: Transform,
    ) -> RoomPointCloudFrame:
        if transform_to_world.source != frame.coordinate_frame:
            raise ValueError("Point-cloud frame does not match the transform source frame")
        if transform_to_world.target != "WORLD":
            raise ValueError("Point-cloud registration must target the WORLD frame")
        points: list[Vector3] = []
        for point in frame.points:
            transformed = transform_to_world.apply(
                np.asarray([point.x, point.y, point.z], dtype=float)
            )
            points.append(
                Vector3(
                    x=float(transformed[0]),
                    y=float(transformed[1]),
                    z=float(transformed[2]),
                )
            )
        return frame.model_copy(
            update={
                "coordinate_frame": "WORLD",
                "source_coordinate_frame": frame.coordinate_frame,
                "points": points,
            }
        )
