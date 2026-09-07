from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING

from core.interaction.engine import InteractionEngine
from core.interaction.gestures.pinch import PinchRecognizer
from core.interaction.manipulation import ObjectTransform
from core.interaction.models import HandState
from core.world.models import Vector3, WorldObject

if TYPE_CHECKING:
    from core.world.world import SpatialWorld


@dataclass(frozen=True)
class _ActiveGrab:
    object_id: str
    offset: Vector3


class ThreeDManipulationController:
    """Locally grabs and moves nearby non-physical objects with a 3D pinch."""

    def __init__(self, world: SpatialWorld, engine: InteractionEngine, pinch_threshold_m: float = 0.05, grab_distance_m: float = 0.15) -> None:
        if pinch_threshold_m <= 0 or grab_distance_m <= 0:
            raise ValueError("3D manipulation thresholds must be positive")
        self.world = world
        self.engine = engine
        self.pinch_threshold_m = pinch_threshold_m
        self.grab_distance_m = grab_distance_m
        self._active: dict[str, _ActiveGrab] = {}
        self._pinch = PinchRecognizer()

    def update(self, hands: list[HandState]) -> None:
        positions = {hand.id: self._hand_position(hand) for hand in hands}
        active_hand_ids = {
            gesture.hand_id
            for gesture in self._pinch.recognize(hands)
            if gesture.hand_id is not None
            and gesture.parameters.get("dimension") == "3d"
            and float(gesture.parameters["distance"]) <= self.pinch_threshold_m
        }
        for hand_id, grab in list(self._active.items()):
            position = positions.get(hand_id)
            if hand_id not in active_hand_ids or position is None:
                del self._active[hand_id]
                if not any(active.object_id == grab.object_id for active in self._active.values()):
                    self.engine.release(grab.object_id)
                continue
            self._move(grab, position)
        for hand_id in active_hand_ids - self._active.keys():
            position = positions.get(hand_id)
            if position is not None:
                self._start_grab(hand_id, position)

    def active_object_for_hand(self, hand_id: str) -> str | None:
        grab = self._active.get(hand_id)
        return None if grab is None else grab.object_id

    def _start_grab(self, hand_id: str, hand_position: Vector3) -> None:
        item = self._nearest_grabbable(hand_position)
        if item is None or item.position_3d is None:
            return
        offset = Vector3(x=item.position_3d.x - hand_position.x, y=item.position_3d.y - hand_position.y, z=item.position_3d.z - hand_position.z)
        self.engine.grab(item.id, hand_id, ObjectTransform(position_3d=offset))
        self._active[hand_id] = _ActiveGrab(object_id=item.id, offset=offset)

    def _move(self, grab: _ActiveGrab, hand_position: Vector3) -> None:
        position = Vector3(
            x=hand_position.x + grab.offset.x,
            y=hand_position.y + grab.offset.y,
            z=hand_position.z + grab.offset.z,
        )
        item = self.world.objects.get(grab.object_id)
        if item is None:
            self.engine.release(grab.object_id)
            return
        self.world.objects.upsert(item.model_copy(update={"position_3d": position}))
        self.engine.move(grab.object_id, ObjectTransform(position_3d=position))

    def _nearest_grabbable(self, hand_position: Vector3) -> WorldObject | None:
        candidates = [
            (item, item.position_3d)
            for item in self.world.objects.all()
            if item.entity_kind != "physical" and item.position_3d is not None and self._distance(item.position_3d, hand_position) <= self.grab_distance_m
        ]
        nearest = min(candidates, key=lambda item: self._distance(item[1], hand_position), default=None)
        return None if nearest is None else nearest[0]

    @staticmethod
    def _hand_position(hand: HandState) -> Vector3 | None:
        return hand.palm_position_3d or hand.wrist_position_3d

    @staticmethod
    def _distance(first: Vector3, second: Vector3) -> float:
        return sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)
