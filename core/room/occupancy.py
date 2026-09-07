from math import ceil, floor
from typing import Literal

from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.room.spatial import RoomSpatialValidator
from core.world.models import Vector3, WorldObject


class OccupiedCell(BaseModel):
    index: tuple[int, int, int]
    object_ids: list[str] = Field(default_factory=list)


class RoomOccupancyGrid(BaseModel):
    """Sparse room-local occupancy derived only from already-localized objects."""

    room_id: str | None = None
    status: Literal["ready", "unavailable", "too_large"] = "unavailable"
    voxel_size_m: float = Field(gt=0)
    origin: Vector3 | None = None
    dimensions: tuple[int, int, int] | None = None
    cell_count: int = 0
    localized_object_count: int = 0
    occupied_cells: list[OccupiedCell] = Field(default_factory=list)


class RoomOccupancyBuilder:
    """Builds a bounded sparse occupancy grid without inferring unseen geometry."""

    def __init__(self, voxel_size_m: float = 0.25, max_cells: int = 100_000) -> None:
        if voxel_size_m <= 0:
            raise ValueError("Voxel size must be positive")
        if max_cells <= 0:
            raise ValueError("Maximum cell count must be positive")
        self.voxel_size_m = voxel_size_m
        self.max_cells = max_cells
        self.validator = RoomSpatialValidator()

    def build(
        self,
        room: RoomModel | None,
        objects: list[WorldObject],
    ) -> RoomOccupancyGrid:
        if room is None or room.bounds_min is None or room.bounds_max is None:
            return RoomOccupancyGrid(voxel_size_m=self.voxel_size_m)
        dimensions = (
            max(1, ceil((room.bounds_max.x - room.bounds_min.x) / self.voxel_size_m)),
            max(1, ceil((room.bounds_max.y - room.bounds_min.y) / self.voxel_size_m)),
            max(1, ceil((room.bounds_max.z - room.bounds_min.z) / self.voxel_size_m)),
        )
        cell_count = dimensions[0] * dimensions[1] * dimensions[2]
        if cell_count > self.max_cells:
            return RoomOccupancyGrid(
                room_id=room.id,
                status="too_large",
                voxel_size_m=self.voxel_size_m,
                origin=room.bounds_min,
                dimensions=dimensions,
                cell_count=cell_count,
            )
        cell_objects: dict[tuple[int, int, int], list[str]] = {}
        localized_object_count = 0
        for item in objects:
            if item.visibility == "lost" or item.position_3d is None:
                continue
            if self.validator.contains_point(room, item.position_3d) is not True:
                continue
            localized_object_count += 1
            index = self._cell_index(room.bounds_min, dimensions, item.position_3d)
            cell_objects.setdefault(index, []).append(item.id)
        return RoomOccupancyGrid(
            room_id=room.id,
            status="ready",
            voxel_size_m=self.voxel_size_m,
            origin=room.bounds_min,
            dimensions=dimensions,
            cell_count=cell_count,
            localized_object_count=localized_object_count,
            occupied_cells=[
                OccupiedCell(index=index, object_ids=sorted(object_ids))
                for index, object_ids in sorted(cell_objects.items())
            ],
        )

    def _cell_index(
        self,
        origin: Vector3,
        dimensions: tuple[int, int, int],
        point: Vector3,
    ) -> tuple[int, int, int]:
        return (
            self._clamp_index(floor((point.x - origin.x) / self.voxel_size_m), dimensions[0]),
            self._clamp_index(floor((point.y - origin.y) / self.voxel_size_m), dimensions[1]),
            self._clamp_index(floor((point.z - origin.z) / self.voxel_size_m), dimensions[2]),
        )

    @staticmethod
    def _clamp_index(index: int, size: int) -> int:
        return min(size - 1, max(0, index))
