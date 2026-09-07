from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from core.world.models import WorldObject


class EventType:
    sensor_connected = "sensor.connected"
    sensor_disconnected = "sensor.disconnected"
    object_created = "object.created"
    object_updated = "object.updated"
    object_moved = "object.moved"
    object_removed = "object.removed"
    hand_created = "hand.created"
    hand_updated = "hand.updated"
    hand_moved = "hand.moved"
    pointer_enter = "pointer.enter"
    pointer_leave = "pointer.leave"
    pointer_down = "pointer.down"
    pointer_up = "pointer.up"
    pointer_click = "pointer.click"
    # Emitted while a dwell charges, so the projector can draw how much of the wait is
    # left. Without it the timer is invisible and withdrawal is not a usable cancel.
    pointer_dwell_progress = "pointer.dwell_progress"
    pointer_drag = "pointer.drag"
    gesture_pinch = "gesture.pinch"
    gesture_grab = "gesture.grab"
    gesture_release = "gesture.release"
    gesture_swipe = "gesture.swipe"
    gesture_rotate = "gesture.rotate"
    projection_created = "projection.created"
    projection_updated = "projection.updated"
    projection_removed = "projection.removed"


class Event(BaseModel):
    type: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Arbitrary JSON payload crossing event system boundary
    payload: dict[str, Any] = Field(default_factory=dict)


class ObjectMovedEvent(Event):
    type: str = "object.moved"
    object_id: str
    previous: WorldObject
    current: WorldObject


class ObjectUpdatedEvent(Event):
    type: str = "object.updated"
    object_id: str
    previous: WorldObject | None = None
    current: WorldObject


class SurfaceUpdatedEvent(Event):
    type: str = "surface.updated"
    surface_id: str
    current: object
