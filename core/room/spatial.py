from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.world.models import Vector3, WorldObject


class RoomObjectDiagnostics(BaseModel):
    """Room-bound status for objects with optional world-space localization."""

    room_id: str | None = None
    inside_bounds_ids: list[str] = Field(default_factory=list)
    outside_bounds_ids: list[str] = Field(default_factory=list)
    unlocalized_ids: list[str] = Field(default_factory=list)


class RoomSpatialValidator:
    """Validates localized objects against a room envelope without inferring depth."""

    def contains_point(self, room: RoomModel, point: Vector3) -> bool | None:
        if room.bounds_min is None or room.bounds_max is None:
            return None
        return (
            room.bounds_min.x <= point.x <= room.bounds_max.x
            and room.bounds_min.y <= point.y <= room.bounds_max.y
            and room.bounds_min.z <= point.z <= room.bounds_max.z
        )

    def diagnose_objects(
        self,
        room: RoomModel | None,
        objects: list[WorldObject],
    ) -> RoomObjectDiagnostics:
        diagnostics = RoomObjectDiagnostics(room_id=None if room is None else room.id)
        for item in objects:
            if item.visibility == "lost" or item.position_3d is None:
                diagnostics.unlocalized_ids.append(item.id)
                continue
            contained = None if room is None else self.contains_point(room, item.position_3d)
            if contained is None:
                diagnostics.unlocalized_ids.append(item.id)
            elif contained:
                diagnostics.inside_bounds_ids.append(item.id)
            else:
                diagnostics.outside_bounds_ids.append(item.id)
        return diagnostics
