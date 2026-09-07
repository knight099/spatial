from math import sqrt

from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.safety.models import SafetyZone, ZoneType
from core.world.models import Surface, Vector3


class RoomSafetyZones(BaseModel):
    """Read-only safety zones derived from explicit semantic room surfaces."""

    room_id: str | None = None
    zones: list[SafetyZone] = Field(default_factory=list)
    protected_surface_ids: list[str] = Field(default_factory=list)


class RoomSafetyZoneBuilder:
    """Derives no-projection zones without treating unknown space as unsafe geometry."""

    def build(self, room: RoomModel | None, surfaces: list[Surface]) -> RoomSafetyZones:
        if room is None:
            return RoomSafetyZones()
        surfaces_by_id = {surface.id: surface for surface in surfaces}
        protected_surface_ids = [
            surface_id
            for surface_id in [*room.obstacle_ids, *room.door_ids, *room.window_ids]
            if surface_id in surfaces_by_id
        ]
        return RoomSafetyZones(
            room_id=room.id,
            protected_surface_ids=protected_surface_ids,
            zones=[
                self._zone(room.id, surfaces_by_id[surface_id])
                for surface_id in protected_surface_ids
            ],
        )

    def _zone(self, room_id: str, surface: Surface) -> SafetyZone:
        center = self._center(surface)
        return SafetyZone(
            id=f"{room_id}:{surface.id}:no-projection",
            type=ZoneType.no_projection,
            center=center,
            radius_m=self._radius(surface, center),
            reason=f"Explicit {surface.type} surface",
        )

    @staticmethod
    def _center(surface: Surface) -> Vector3:
        if not surface.polygon:
            return surface.origin
        return Vector3(
            x=sum(point.x for point in surface.polygon) / len(surface.polygon),
            y=sum(point.y for point in surface.polygon) / len(surface.polygon),
            z=sum(point.z for point in surface.polygon) / len(surface.polygon),
        )

    @staticmethod
    def _radius(surface: Surface, center: Vector3) -> float:
        if not surface.polygon:
            return 0.05
        return max(
            0.05,
            max(
                sqrt(
                    (point.x - center.x) ** 2
                    + (point.y - center.y) ** 2
                    + (point.z - center.z) ** 2
                )
                for point in surface.polygon
            ),
        )
