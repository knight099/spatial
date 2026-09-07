from math import sqrt

from core.interaction.models import Gesture
from core.world.models import Vector3, WorldObject


class RayTargetSelector:
    """Selects the nearest object center intersected by a bounded 3D pointing ray."""

    def __init__(self, max_distance_m: float = 3.0, hit_radius_m: float = 0.08) -> None:
        if max_distance_m <= 0 or hit_radius_m <= 0:
            raise ValueError("Ray targeting distances must be positive")
        self.max_distance_m = max_distance_m
        self.hit_radius_m = hit_radius_m

    def select(self, gesture: Gesture, objects: list[WorldObject]) -> WorldObject | None:
        ray = self._ray(gesture)
        if ray is None:
            return None
        origin, direction = ray
        candidates: list[tuple[float, WorldObject]] = []
        for item in objects:
            if item.position_3d is None or item.visibility == "lost":
                continue
            distance = self._ray_distance(origin, direction, item.position_3d)
            if distance is not None:
                candidates.append((distance, item))
        nearest = min(candidates, key=lambda item: item[0], default=None)
        return None if nearest is None else nearest[1]

    def _ray(self, gesture: Gesture) -> tuple[Vector3, Vector3] | None:
        if gesture.type != "point" or gesture.position_3d is None or gesture.parameters.get("dimension") != "3d":
            return None
        try:
            direction = Vector3(
                x=float(gesture.parameters["direction_x"]),
                y=float(gesture.parameters["direction_y"]),
                z=float(gesture.parameters["direction_z"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        return gesture.position_3d, direction

    def _ray_distance(self, origin: Vector3, direction: Vector3, point: Vector3) -> float | None:
        delta = Vector3(x=point.x - origin.x, y=point.y - origin.y, z=point.z - origin.z)
        along = delta.x * direction.x + delta.y * direction.y + delta.z * direction.z
        if along < 0 or along > self.max_distance_m:
            return None
        perpendicular = sqrt(
            (delta.x - along * direction.x) ** 2
            + (delta.y - along * direction.y) ** 2
            + (delta.z - along * direction.z) ** 2
        )
        return along if perpendicular <= self.hit_radius_m else None
