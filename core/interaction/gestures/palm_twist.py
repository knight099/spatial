from math import sqrt

from core.interaction.models import Gesture, HandState


class PalmTwistRecognizer:
    """Emits a relative quaternion delta between successive 3D palm orientations."""

    name = "rotate"

    def __init__(self) -> None:
        self._previous: dict[str, tuple[float, float, float, float]] = {}

    def recognize(self, hands: list[HandState]) -> list[Gesture]:
        gestures: list[Gesture] = []
        current_ids = {hand.id for hand in hands}
        self._previous = {hand_id: orientation for hand_id, orientation in self._previous.items() if hand_id in current_ids}
        for hand in hands:
            orientation = hand.orientation_3d
            if orientation is None:
                continue
            current = self._normalize(orientation)
            previous = self._previous.get(hand.id)
            self._previous[hand.id] = current
            if previous is None:
                continue
            delta = self._multiply(current, self._inverse(previous))
            gestures.append(
                Gesture(
                    type="rotate",
                    hand_id=hand.id,
                    confidence=hand.confidence,
                    position_3d=hand.palm_position_3d,
                    parameters={
                        "dimension": "3d",
                        "rotation_x": delta[0],
                        "rotation_y": delta[1],
                        "rotation_z": delta[2],
                        "rotation_w": delta[3],
                    },
                )
            )
        return gestures

    @staticmethod
    def _normalize(value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        magnitude = sqrt(sum(component**2 for component in value))
        if magnitude <= 1e-9:
            raise ValueError("Palm orientation quaternion must be non-zero")
        return (
            value[0] / magnitude,
            value[1] / magnitude,
            value[2] / magnitude,
            value[3] / magnitude,
        )

    @staticmethod
    def _inverse(value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return -value[0], -value[1], -value[2], value[3]

    @staticmethod
    def _multiply(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, z1, w1 = first
        x2, y2, z2, w2 = second
        return (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )
