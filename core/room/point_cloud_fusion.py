from math import floor
from typing import Literal

from pydantic import BaseModel, Field

from core.room.point_cloud import RoomPointCloudFrame
from core.world.models import Vector3


class RoomFusedPointCloud(BaseModel):
    """Bounded voxel-deduplicated aggregation of already WORLD-registered clouds."""

    room_id: str | None = None
    status: Literal["ready", "unavailable", "too_large"] = "unavailable"
    voxel_size_m: float = Field(gt=0)
    input_source_count: int = 0
    input_point_count: int = 0
    fused_point_count: int = 0
    points: list[Vector3] = Field(default_factory=list)


class RoomPointCloudFusion:
    """Aggregates point clouds only after their coordinate frames already match."""

    def __init__(self, voxel_size_m: float = 0.02, max_points: int = 100_000) -> None:
        if voxel_size_m <= 0:
            raise ValueError("Voxel size must be positive")
        if max_points <= 0:
            raise ValueError("Maximum fused point count must be positive")
        self.voxel_size_m = voxel_size_m
        self.max_points = max_points

    def fuse(
        self,
        frames: list[RoomPointCloudFrame],
        room_id: str | None = None,
    ) -> RoomFusedPointCloud:
        if not frames:
            return RoomFusedPointCloud(room_id=room_id, voxel_size_m=self.voxel_size_m)
        cells: dict[tuple[int, int, int], tuple[float, float, float, int]] = {}
        input_point_count = 0
        for frame in sorted(frames, key=lambda item: item.sensor_id):
            if frame.coordinate_frame != "WORLD":
                raise ValueError("Only WORLD-registered point clouds may be fused")
            for point in sorted(frame.points, key=lambda item: (item.x, item.y, item.z)):
                input_point_count += 1
                index = self._index(point)
                current = cells.get(index)
                if current is None:
                    if len(cells) >= self.max_points:
                        return RoomFusedPointCloud(
                            room_id=room_id,
                            status="too_large",
                            voxel_size_m=self.voxel_size_m,
                            input_source_count=len({frame.sensor_id for frame in frames}),
                            input_point_count=input_point_count,
                            fused_point_count=len(cells),
                        )
                    cells[index] = (point.x, point.y, point.z, 1)
                else:
                    cells[index] = (
                        current[0] + point.x,
                        current[1] + point.y,
                        current[2] + point.z,
                        current[3] + 1,
                    )
        points = [
            Vector3(x=values[0] / values[3], y=values[1] / values[3], z=values[2] / values[3])
            for _, values in sorted(cells.items())
        ]
        return RoomFusedPointCloud(
            room_id=room_id,
            status="ready",
            voxel_size_m=self.voxel_size_m,
            input_source_count=len({frame.sensor_id for frame in frames}),
            input_point_count=input_point_count,
            fused_point_count=len(points),
            points=points,
        )

    def _index(self, point: Vector3) -> tuple[int, int, int]:
        return (
            floor(point.x / self.voxel_size_m),
            floor(point.y / self.voxel_size_m),
            floor(point.z / self.voxel_size_m),
        )
