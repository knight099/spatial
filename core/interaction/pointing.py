from __future__ import annotations

from typing import TYPE_CHECKING

from core.interaction.models import Gesture
from core.interaction.raycast import RayTargetSelector
from core.world.models import SpatialRelation, WorldRelationship

if TYPE_CHECKING:
    from core.world.world import SpatialWorld


class PointingController:
    """Publishes current 3D point-ray targets as semantic world relationships."""

    def __init__(self, world: SpatialWorld, selector: RayTargetSelector | None = None) -> None:
        self.world = world
        self.selector = selector or RayTargetSelector()
        self._active_hands: set[str] = set()

    def update(self, gestures: list[Gesture]) -> None:
        active_hands: set[str] = set()
        for gesture in gestures:
            if gesture.type != "point" or gesture.hand_id is None:
                continue
            active_hands.add(gesture.hand_id)
            self.world.clear_relationships(gesture.hand_id, SpatialRelation.pointing_at)
            target = self.selector.select(gesture, list(self.world.objects.all()))
            if target is not None:
                self.world.set_relationship(
                    WorldRelationship(
                        subject_id=gesture.hand_id,
                        relation=SpatialRelation.pointing_at,
                        object_id=target.id,
                        confidence=gesture.confidence,
                    )
                )
        for hand_id in self._active_hands - active_hands:
            self.world.clear_relationships(hand_id, SpatialRelation.pointing_at)
        self._active_hands = active_hands
