from typing import Protocol

from core.interaction.models import Gesture, HandState


class GestureRecognizer(Protocol):
    name: str

    def recognize(self, hands: list[HandState]) -> list[Gesture]: ...


class GestureRecognizerRegistry:
    """Deterministic local recognizers; applications consume only Gesture values."""

    def __init__(self, recognizers: list[GestureRecognizer] | None = None) -> None:
        self._recognizers = recognizers or []

    def register(self, recognizer: GestureRecognizer) -> None:
        self._recognizers.append(recognizer)

    def recognize(self, hands: list[HandState]) -> list[Gesture]:
        return [gesture for recognizer in self._recognizers for gesture in recognizer.recognize(hands)]

