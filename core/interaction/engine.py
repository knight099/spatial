from collections.abc import Callable
from enum import StrEnum

from core.events.bus import EventBus
from core.events.models import Event
from core.interaction.capabilities import InteractionCapabilities
from core.interaction.manipulation import GrabConstraint, ManipulationAction, ObjectTransform
from core.interaction.models import Gesture, HandState


class InteractionState(StrEnum):
    idle = "idle"
    hand_detected = "hand_detected"
    pointing = "pointing"
    hover = "hover"
    pinching = "pinching"
    grabbing = "grabbing"
    dragging = "dragging"
    rotating = "rotating"
    scaling = "scaling"
    releasing = "releasing"


class InteractionEngine:
    """Stable semantic interaction API shared by planar and 3D implementations."""

    def __init__(self, capabilities: InteractionCapabilities | None = None, events: EventBus | None = None) -> None:
        self.capabilities = capabilities or InteractionCapabilities.rgb_only()
        self.events = events
        self.state = InteractionState.idle
        self.constraints: dict[str, GrabConstraint] = {}
        self._listeners: list[Callable[[ManipulationAction, str, ObjectTransform | None], None]] = []

    def add_listener(self, listener: Callable[[ManipulationAction, str, ObjectTransform | None], None]) -> None:
        self._listeners.append(listener)

    def ingest_hands(self, hands: list[HandState]) -> None:
        self.state = InteractionState.hand_detected if hands else InteractionState.idle

    def ingest_gestures(self, gestures: list[Gesture]) -> None:
        if any(gesture.type == "point" for gesture in gestures):
            self.state = InteractionState.pointing
        elif any(gesture.type == "pinch" for gesture in gestures):
            self.state = InteractionState.pinching

    def grab(self, object_id: str, hand_id: str, relative_transform: ObjectTransform) -> GrabConstraint:
        constraint = GrabConstraint(hand_id=hand_id, object_id=object_id, relative_transform=relative_transform)
        self.constraints[object_id] = constraint
        self.state = InteractionState.grabbing
        self._emit(ManipulationAction.grab_start, object_id, relative_transform)
        return constraint

    def move(self, object_id: str, pose: ObjectTransform) -> None:
        if object_id not in self.constraints:
            raise ValueError(f"Object is not grabbed: {object_id}")
        self.state = InteractionState.dragging
        self._emit(ManipulationAction.grab_move, object_id, pose)

    def release(self, object_id: str) -> None:
        self.constraints.pop(object_id, None)
        self.state = InteractionState.releasing
        self._emit(ManipulationAction.grab_end, object_id, None)
        self.state = InteractionState.idle

    def _emit(self, action: ManipulationAction, object_id: str, pose: ObjectTransform | None) -> None:
        if self.events is not None:
            self.events.publish_nowait(Event(type="interaction.action", payload={"action": action, "object_id": object_id, "pose": None if pose is None else pose.model_dump(mode="json")}))
        for listener in self._listeners:
            listener(action, object_id, pose)
