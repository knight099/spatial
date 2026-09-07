"""Bounded temporal state for the world model (spec §2.5).

`SpatialWorld` answers *what exists now*. Verification (spec §7.2) asks *what
changed* — whether a region was empty, then occupied, and whether the hand left
before the judgement. This module is that second answer: a bounded, queryable ring
of transitions.

It is working memory, not production history. The durable, sealed artefact is the
production record and its evidence (spec §7.4); this buffer is what a verifier reads
to reach a verdict, and it is allowed to forget.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from core.events.models import Event, ObjectMovedEvent, ObjectUpdatedEvent

if TYPE_CHECKING:
    from core.world.world import SpatialWorld

# Ten minutes, or 4096 transitions, whichever comes first. Verification never looks further
# back than the current step; a procedure that needs more is asking for production history.
# The figure is stated here because `core.verify.temporal` reads both bounds to tell "nothing
# happened" from "the start of the step has been forgotten" — see `max_events` and `max_age_s`.
TIMELINE_MAX_EVENTS = 4096
TIMELINE_MAX_AGE_S = 600.0


class EventKind(StrEnum):
    object_appeared = "object_appeared"
    object_moved = "object_moved"
    object_lost = "object_lost"
    region_occupied = "region_occupied"
    region_released = "region_released"
    region_unknown = "region_unknown"
    hand_entered = "hand_entered"
    hand_left = "hand_left"
    step_started = "step_started"
    step_verdict = "step_verdict"
    skill_executed = "skill_executed"


class Presence(StrEnum):
    """Spec §7.3's three states, at the world level."""

    present = "present"
    absent = "absent"
    unknown = "unknown"


class NonMonotonicEvent(ValueError):
    """An event was appended out of order.

    A verifier's state machine reasons about ordering, so an unordered buffer is
    worse than no buffer: it produces confident, wrong answers.
    """


class TimelineEvent(BaseModel):
    """One transition.

    `detail` is numbers only. A verifier reads this buffer, and spec §7.2 forbids a
    verdict that rests on text — so there is deliberately nowhere here to put an OCR
    string, a model explanation or an operator note. Those belong in evidence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EventKind
    at_s: float
    object_id: str | None = None
    region_id: str | None = None
    step_id: str | None = None
    detail: tuple[tuple[str, float], ...] = ()


_PRESENCE_BY_KIND = {
    EventKind.object_appeared: Presence.present,
    EventKind.object_moved: Presence.present,
    EventKind.object_lost: Presence.absent,
}


class Timeline:
    """A bounded ring of transitions, queryable by time, object, region and kind."""

    def __init__(
        self,
        *,
        max_events: int = TIMELINE_MAX_EVENTS,
        max_age_s: float = TIMELINE_MAX_AGE_S,
    ) -> None:
        if max_events < 1:
            raise ValueError("max_events must be at least 1")
        if max_age_s <= 0.0:
            raise ValueError("max_age_s must be positive")
        self._events: deque[TimelineEvent] = deque(maxlen=max_events)
        self._max_events = max_events
        self._max_age_s = max_age_s

    @property
    def max_events(self) -> int:
        """The capacity bound, readable so a reader can tell forgetting from quiet.

        A buffer at capacity whose oldest event is *after* the moment a caller asked about
        has dropped something; the same buffer below capacity simply had nothing to record.
        Without both numbers a reader cannot distinguish those, and judging a partial
        history is how a temporal verdict starts lying.
        """
        return self._max_events

    @property
    def max_age_s(self) -> float:
        """The age bound, readable for the same reason as `max_events`."""
        return self._max_age_s

    def append(self, event: TimelineEvent) -> None:
        if self._events and event.at_s < self._events[-1].at_s:
            raise NonMonotonicEvent(
                f"{event.kind} at {event.at_s} predates the last event at "
                f"{self._events[-1].at_s}; the timeline must stay ordered"
            )
        self._events.append(event)
        self._prune(event.at_s)

    def _prune(self, now_s: float) -> None:
        cutoff = now_s - self._max_age_s
        while self._events and self._events[0].at_s < cutoff:
            self._events.popleft()

    def window(self, start_s: float, end_s: float) -> tuple[TimelineEvent, ...]:
        return tuple(item for item in self._events if start_s <= item.at_s <= end_s)

    def since(self, t_s: float) -> tuple[TimelineEvent, ...]:
        return tuple(item for item in self._events if item.at_s >= t_s)

    def _filtered(
        self, since_s: float | None, predicate: Callable[[TimelineEvent], bool]
    ) -> tuple[TimelineEvent, ...]:
        items = tuple(self._events) if since_s is None else self.since(since_s)
        return tuple(item for item in items if predicate(item))

    def for_object(self, object_id: str, *, since_s: float | None = None) -> tuple[TimelineEvent, ...]:
        return self._filtered(since_s, lambda item: item.object_id == object_id)

    def for_region(self, region_id: str, *, since_s: float | None = None) -> tuple[TimelineEvent, ...]:
        return self._filtered(since_s, lambda item: item.region_id == region_id)

    def of_kind(self, kind: EventKind, *, since_s: float | None = None) -> tuple[TimelineEvent, ...]:
        return self._filtered(since_s, lambda item: item.kind is kind)

    def last(
        self,
        kind: EventKind,
        *,
        object_id: str | None = None,
        region_id: str | None = None,
    ) -> TimelineEvent | None:
        for item in reversed(self._events):
            if item.kind is not kind:
                continue
            if object_id is not None and item.object_id != object_id:
                continue
            if region_id is not None and item.region_id != region_id:
                continue
            return item
        return None

    def presence_of(self, object_id: str) -> Presence:
        """`unknown` when nothing in the window mentions the object.

        An object whose history has aged out is not absent — we merely stopped
        knowing. Collapsing that to `absent` is how a missing-part FAIL gets
        manufactured out of a forgotten buffer.
        """
        for item in reversed(self._events):
            if item.object_id != object_id:
                continue
            presence = _PRESENCE_BY_KIND.get(item.kind)
            if presence is not None:
                return presence
        return Presence.unknown

    @property
    def oldest_at_s(self) -> float | None:
        return self._events[0].at_s if self._events else None

    @property
    def newest_at_s(self) -> float | None:
        return self._events[-1].at_s if self._events else None

    def __len__(self) -> int:
        return len(self._events)


def record_world_event(timeline: Timeline, event: Event, at_s: float) -> TimelineEvent | None:
    """Adapt an existing world `Event` into a transition.

    Event types with no temporal meaning (`sensor.*`, `projection.*`) return `None`.
    Inventing a kind for them would fill the window with noise and push out the
    transitions a verdict depends on.
    """
    if isinstance(event, ObjectMovedEvent):
        kind = EventKind.object_moved
        object_id: str | None = event.object_id
    elif isinstance(event, ObjectUpdatedEvent):
        kind = EventKind.object_appeared if event.previous is None else EventKind.object_moved
        object_id = event.object_id
    elif event.type == "object.removed":
        kind = EventKind.object_lost
        object_id = str(event.payload.get("object_id", "")) or None
    else:
        return None

    entry = TimelineEvent(kind=kind, at_s=at_s, object_id=object_id)
    timeline.append(entry)
    return entry


def attach_timeline(
    world: SpatialWorld,
    timeline: Timeline,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Install the timeline as the world's event sink.

    The clock is monotonic, not wall clock: verification compares intervals, and an
    NTP correction mid-procedure would otherwise reorder the buffer and trip
    `NonMonotonicEvent` on a perfectly healthy desk.
    """
    def sink(event: Event) -> None:
        record_world_event(timeline, event, clock())

    world.timeline = timeline
    world.events.set_event_sink(sink)
