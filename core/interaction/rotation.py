from __future__ import annotations

from typing import TYPE_CHECKING

from core.interaction.gestures.palm_twist import PalmTwistRecognizer
from core.interaction.models import Gesture
from core.world.models import WorldObject

if TYPE_CHECKING:
    from core.world.world import SpatialWorld


class VirtualObjectRotationController:
    """Applies local 3D palm-twist deltas to non-physical object rotations."""

    def __init__(self, world: SpatialWorld) -> None:
        self.world = world

    def apply(self, object_id: str, gesture: Gesture) -> WorldObject:
        if gesture.type != "rotate" or gesture.parameters.get("dimension") != "3d":
            raise ValueError("A 3D rotation gesture is required")
        item = self.world.objects.get(object_id)
        if item is None or item.entity_kind == "physical":
            raise ValueError("Only non-physical objects can be rotated")
        delta = (
            float(gesture.parameters["rotation_x"]),
            float(gesture.parameters["rotation_y"]),
            float(gesture.parameters["rotation_z"]),
            float(gesture.parameters["rotation_w"]),
        )
        current = item.rotation_3d or (0.0, 0.0, 0.0, 1.0)
        rotated = PalmTwistRecognizer._multiply(delta, current)
        updated = item.model_copy(update={"rotation_3d": rotated})
        self.world.objects.upsert(updated)
        return updated
