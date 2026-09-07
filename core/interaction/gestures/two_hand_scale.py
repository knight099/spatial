from math import sqrt

from core.interaction.models import Gesture, HandState
from core.world.models import Vector3


class TwoHandScaleRecognizer:
    """Emits a relative 3D scale factor from two visible palm positions."""

    name = "two_hand_scale"

    def __init__(self) -> None:
        self._previous_distance: float | None = None

    def recognize(self, hands: list[HandState]) -> list[Gesture]:
        palms = sorted((hand for hand in hands if hand.palm_position_3d is not None), key=lambda hand: hand.id)
        if len(palms) != 2:
            self._previous_distance = None
            return []
        first, second = palms
        first_palm = first.palm_position_3d
        second_palm = second.palm_position_3d
        if first_palm is None or second_palm is None:
            return []
        distance = self._distance(first_palm, second_palm)
        previous_distance = self._previous_distance
        self._previous_distance = distance
        if previous_distance is None or previous_distance <= 1e-9:
            return []
        midpoint = (
            (first_palm.x + second_palm.x) / 2,
            (first_palm.y + second_palm.y) / 2,
            (first_palm.z + second_palm.z) / 2,
        )
        return [
            Gesture(
                type="two_hand_scale",
                confidence=min(first.confidence, second.confidence),
                position_3d=Vector3(x=midpoint[0], y=midpoint[1], z=midpoint[2]),
                parameters={"dimension": "3d", "scale_factor": distance / previous_distance},
            )
        ]

    @staticmethod
    def _distance(first: Vector3, second: Vector3) -> float:
        return sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)
