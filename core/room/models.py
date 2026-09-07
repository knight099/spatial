from pydantic import BaseModel, Field

from core.world.models import Surface, Vector3


class RoomModel(BaseModel):
    """Semantic room envelope derived from sensor-agnostic world surfaces."""

    id: str
    floor_id: str | None = None
    ceiling_id: str | None = None
    wall_ids: list[str] = Field(default_factory=list)
    door_ids: list[str] = Field(default_factory=list)
    window_ids: list[str] = Field(default_factory=list)
    obstacle_ids: list[str] = Field(default_factory=list)
    surface_ids: list[str] = Field(default_factory=list)
    bounds_min: Vector3 | None = None
    bounds_max: Vector3 | None = None
    source_sensor_ids: list[str] = Field(default_factory=list)
    reconstruction_method: str = "semantic_surface_aggregation"
    confidence: float | None = Field(default=None, ge=0, le=1)


class RoomDiagnostics(BaseModel):
    """Readiness of a semantic room model for later reconstruction stages."""

    room_id: str | None = None
    has_room: bool
    surface_count: int
    source_sensor_ids: list[str] = Field(default_factory=list)
    missing_elements: list[str] = Field(default_factory=list)
    ready_for_semantic_room: bool
    ready_for_metric_reconstruction: bool = False


class RoomSceneBuilder:
    """Builds a typed room model from already-semantic surface observations."""

    def build(
        self,
        room_id: str,
        surfaces: list[Surface],
        source_sensor_ids: list[str] | None = None,
    ) -> RoomModel:
        floor = next((surface for surface in surfaces if surface.type == "floor"), None)
        ceiling = next((surface for surface in surfaces if surface.type == "ceiling"), None)
        walls = [surface for surface in surfaces if surface.type == "wall"]
        doors = [surface for surface in surfaces if surface.type == "door"]
        windows = [surface for surface in surfaces if surface.type == "window"]
        obstacles = [surface for surface in surfaces if surface.type == "obstacle"]
        points = [point for surface in surfaces for point in surface.polygon] or [
            surface.origin for surface in surfaces
        ]
        bounds_min = (
            None
            if not points
            else Vector3(
                x=min(point.x for point in points),
                y=min(point.y for point in points),
                z=min(point.z for point in points),
            )
        )
        bounds_max = (
            None
            if not points
            else Vector3(
                x=max(point.x for point in points),
                y=max(point.y for point in points),
                z=max(point.z for point in points),
            )
        )
        return RoomModel(
            id=room_id,
            floor_id=None if floor is None else floor.id,
            ceiling_id=None if ceiling is None else ceiling.id,
            wall_ids=[surface.id for surface in walls],
            door_ids=[surface.id for surface in doors],
            window_ids=[surface.id for surface in windows],
            obstacle_ids=[surface.id for surface in obstacles],
            surface_ids=[surface.id for surface in surfaces],
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            source_sensor_ids=sorted(set(source_sensor_ids or [])),
            confidence=(
                None
                if not surfaces
                else sum(surface.confidence for surface in surfaces) / len(surfaces)
            ),
        )

    def diagnostics(self, room: RoomModel | None) -> RoomDiagnostics:
        if room is None:
            return RoomDiagnostics(
                has_room=False,
                surface_count=0,
                missing_elements=["room_model", "floor", "walls"],
                ready_for_semantic_room=False,
            )
        missing_elements: list[str] = []
        if room.floor_id is None:
            missing_elements.append("floor")
        if not room.wall_ids:
            missing_elements.append("walls")
        if room.ceiling_id is None:
            missing_elements.append("ceiling")
        return RoomDiagnostics(
            room_id=room.id,
            has_room=True,
            surface_count=len(room.surface_ids),
            source_sensor_ids=room.source_sensor_ids,
            missing_elements=missing_elements,
            ready_for_semantic_room=room.floor_id is not None and bool(room.wall_ids),
        )
