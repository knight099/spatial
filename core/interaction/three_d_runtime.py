from __future__ import annotations

from typing import TYPE_CHECKING

from core.interaction.capabilities import InteractionCapabilities
from core.interaction.engine import InteractionEngine
from core.interaction.gestures.palm_twist import PalmTwistRecognizer
from core.interaction.gestures.pinch import PinchRecognizer
from core.interaction.gestures.point import PointRecognizer
from core.interaction.gestures.recognizer import GestureRecognizerRegistry
from core.interaction.gestures.two_hand_scale import TwoHandScaleRecognizer
from core.interaction.models import Gesture, HandState
from core.interaction.pointing import PointingController
from core.interaction.rotation import VirtualObjectRotationController
from core.interaction.scaling import VirtualObjectScaleController
from core.interaction.three_d import ThreeDManipulationController

if TYPE_CHECKING:
    from core.world.world import SpatialWorld


class ThreeDInteractionRuntime:
    """Runs local 3D hand recognition, pointing, and pinch manipulation together."""

    def __init__(self, world: SpatialWorld, engine: InteractionEngine | None = None) -> None:
        self.world = world
        self.engine = engine or InteractionEngine(InteractionCapabilities.three_d())
        self.gestures = GestureRecognizerRegistry(
            [PinchRecognizer(), PointRecognizer(), PalmTwistRecognizer(), TwoHandScaleRecognizer()]
        )
        self.pointing = PointingController(world)
        self.manipulation = ThreeDManipulationController(world, self.engine)
        self.rotation = VirtualObjectRotationController(world)
        self.scaling = VirtualObjectScaleController(world)

    def update(self, hands: list[HandState]) -> list[Gesture]:
        recognized = self.gestures.recognize(hands)
        self.engine.ingest_hands(hands)
        self.engine.ingest_gestures(recognized)
        self.pointing.update(recognized)
        self.manipulation.update(hands)
        for gesture in recognized:
            if gesture.type == "rotate" and gesture.hand_id is not None:
                object_id = self.manipulation.active_object_for_hand(gesture.hand_id)
                if object_id is not None:
                    self.rotation.apply(object_id, gesture)
        scale_gestures = [gesture for gesture in recognized if gesture.type == "two_hand_scale"]
        active_objects = {
            object_id
            for hand in hands
            if (object_id := self.manipulation.active_object_for_hand(hand.id)) is not None
        }
        if len(active_objects) == 1:
            for gesture in scale_gestures:
                self.scaling.apply(next(iter(active_objects)), gesture)
        return recognized
