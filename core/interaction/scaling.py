from __future__ import annotations

from typing import TYPE_CHECKING

from core.interaction.models import Gesture
from core.world.models import WorldObject

if TYPE_CHECKING:
    from core.world.world import SpatialWorld


class VirtualObjectScaleController:
    """Applies bounded two-hand scale gestures to virtual, projected, or hybrid objects."""

    def __init__(self, world: SpatialWorld, min_scale: float = 0.05, max_scale: float = 10.0) -> None:
        if min_scale <= 0 or max_scale < min_scale:
            raise ValueError("Scale limits must be positive and ordered")
        self.world = world
        self.min_scale = min_scale
        self.max_scale = max_scale

    def apply(self, object_id: str, gesture: Gesture) -> WorldObject:
        if gesture.type != "two_hand_scale" or gesture.parameters.get("dimension") != "3d":
            raise ValueError("A 3D two-hand scale gesture is required")
        item = self.world.objects.get(object_id)
        if item is None:
            raise ValueError("Object was not found")
        if item.entity_kind == "physical":
            raise ValueError("Physical objects cannot be scaled")
        factor = float(gesture.parameters["scale_factor"])
        if factor <= 0:
            raise ValueError("Scale factor must be positive")
        scale = min(self.max_scale, max(self.min_scale, item.scale * factor))
        scaled = item.model_copy(update={"scale": scale})
        self.world.objects.upsert(scaled)
        return scaled
