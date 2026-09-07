import time

import pytest

from core.events.models import Event, EventType, ObjectMovedEvent, ObjectUpdatedEvent
from core.world.models import WorldObject
from core.world.timeline import (
    TIMELINE_MAX_EVENTS,
    EventKind,
    NonMonotonicEvent,
    Presence,
    Timeline,
    TimelineEvent,
    attach_timeline,
    record_world_event,
)
from core.world.world import SpatialWorld


def _event(
    kind: EventKind,
    at_s: float,
    *,
    object_id: str | None = None,
    region_id: str | None = None,
    step_id: str | None = None,
    detail: tuple[tuple[str, float], ...] = (),
) -> TimelineEvent:
    return TimelineEvent(
        kind=kind,
        at_s=at_s,
        object_id=object_id,
        region_id=region_id,
        step_id=step_id,
        detail=detail,
    )


def test_the_temporal_question_verification_needs_can_be_answered() -> None:
    """Spec §7.2: was the region empty, then occupied, and did the hand leave?

    This is the test the whole task exists for. If it passes, Stage 5.5 Task 10 has
    the substrate it needs; if it fails, no amount of per-frame checking recovers it.
    """
    timeline = Timeline()
    timeline.append(_event(EventKind.region_released, 100.0, region_id="R4"))
    timeline.append(_event(EventKind.hand_entered, 103.0, region_id="R4"))
    timeline.append(_event(EventKind.region_occupied, 108.0, region_id="R4"))
    timeline.append(_event(EventKind.hand_left, 112.0, region_id="R4"))
    # A neighbouring region's traffic must not leak into R4's story.
    timeline.append(_event(EventKind.region_occupied, 113.0, region_id="R7"))

    history = timeline.for_region("R4", since_s=99.0)
    kinds = [item.kind for item in history]
    assert kinds == [
        EventKind.region_released,
        EventKind.hand_entered,
        EventKind.region_occupied,
        EventKind.hand_left,
    ]
    occupied = timeline.last(EventKind.region_occupied, region_id="R4")
    hand_left = timeline.last(EventKind.hand_left, region_id="R4")
    assert occupied is not None and hand_left is not None
    assert hand_left.at_s > occupied.at_s
    assert occupied.at_s == 108.0


def test_events_are_pruned_by_count() -> None:
    timeline = Timeline(max_events=8, max_age_s=1e9)
    for index in range(20):
        timeline.append(_event(EventKind.object_moved, float(index), object_id="o1"))
    assert len(timeline) == 8
    assert timeline.oldest_at_s == 12.0
    assert timeline.newest_at_s == 19.0


def test_events_are_pruned_by_age() -> None:
    timeline = Timeline(max_events=1000, max_age_s=10.0)
    timeline.append(_event(EventKind.object_appeared, 0.0, object_id="o1"))
    timeline.append(_event(EventKind.object_moved, 5.0, object_id="o1"))
    timeline.append(_event(EventKind.object_moved, 20.0, object_id="o1"))
    assert len(timeline) == 1
    assert timeline.oldest_at_s == 20.0


def test_a_backwards_timestamp_is_refused() -> None:
    timeline = Timeline()
    timeline.append(_event(EventKind.object_appeared, 10.0, object_id="o1"))
    with pytest.raises(NonMonotonicEvent):
        timeline.append(_event(EventKind.object_moved, 9.0, object_id="o1"))
    # The refusal must not have stored the event either.
    assert len(timeline) == 1


def test_an_object_with_no_history_is_unknown_not_absent() -> None:
    """The distinction spec §7.3 turns on. Reporting `absent` for an object we
    simply have no record of is how a missing-part FAIL gets manufactured."""
    timeline = Timeline()
    assert timeline.presence_of("never-seen") is Presence.unknown


def test_presence_follows_the_last_transition() -> None:
    timeline = Timeline()
    timeline.append(_event(EventKind.object_appeared, 1.0, object_id="o1"))
    assert timeline.presence_of("o1") is Presence.present
    timeline.append(_event(EventKind.object_lost, 2.0, object_id="o1"))
    assert timeline.presence_of("o1") is Presence.absent


def test_an_object_pruned_out_of_the_window_becomes_unknown_again() -> None:
    timeline = Timeline(max_events=2, max_age_s=1e9)
    timeline.append(_event(EventKind.object_appeared, 1.0, object_id="o1"))
    timeline.append(_event(EventKind.object_moved, 2.0, object_id="o2"))
    timeline.append(_event(EventKind.object_moved, 3.0, object_id="o2"))
    assert timeline.presence_of("o1") is Presence.unknown
    # o2 is still in the window, so this is forgetting rather than a broken query.
    assert timeline.presence_of("o2") is Presence.present


def test_detail_carries_numbers_only() -> None:
    """A verifier reads this buffer. Spec §7.2 forbids a verdict resting on text,
    so there is nowhere here to smuggle an OCR string or a model explanation."""
    with pytest.raises(ValueError):
        TimelineEvent(
            kind=EventKind.object_moved,
            at_s=1.0,
            object_id="o1",
            # A runtime type guard is the thing under test.
            detail=(("note", "looks fine to me"),),  # type: ignore[arg-type]
        )
    # Numbers are accepted, so the rejection above is about the value's type and not
    # about `detail` being unusable.
    accepted = TimelineEvent(
        kind=EventKind.object_moved, at_s=1.0, object_id="o1", detail=(("dx_mm", 4.0),)
    )
    assert accepted.detail == (("dx_mm", 4.0),)


def test_an_unexpected_field_is_refused() -> None:
    """`extra="forbid"`: a caller that invents `note=` gets an error, not a silent drop."""
    with pytest.raises(ValueError):
        # A runtime type guard is the thing under test.
        TimelineEvent(kind=EventKind.object_moved, at_s=1.0, note="looks fine")  # type: ignore[call-arg]


def test_timeline_exposes_no_way_to_drop_the_window() -> None:
    forbidden = ("clear", "delete", "remove", "purge", "truncate", "reset")
    names = [name for name in dir(Timeline) if not name.startswith("_")]
    assert [name for name in names if any(word in name for word in forbidden)] == []
    # And the list of public names is non-empty, so the assertion above is reading a
    # real API rather than an empty class.
    assert len(names) > 8


def test_stored_events_cannot_be_mutated() -> None:
    timeline = Timeline()
    event = _event(EventKind.object_appeared, 1.0, object_id="o1")
    timeline.append(event)
    with pytest.raises(ValueError):
        # A runtime type guard is the thing under test.
        timeline.since(0.0)[0].at_s = 99.0  # type: ignore[misc]
    assert timeline.since(0.0)[0].at_s == 1.0


def test_world_events_are_adapted_into_the_timeline() -> None:
    timeline = Timeline()
    obj = WorldObject(id="BRK-118", label="bracket", confidence=0.9)
    appeared = ObjectUpdatedEvent(object_id="BRK-118", current=obj)
    moved = ObjectMovedEvent(object_id="BRK-118", previous=obj, current=obj)

    first = record_world_event(timeline, appeared, 1.0)
    second = record_world_event(timeline, moved, 2.0)
    assert first is not None and first.kind is EventKind.object_appeared
    assert second is not None and second.kind is EventKind.object_moved
    assert len(timeline) == 2
    assert timeline.for_object("BRK-118") == (first, second)


def test_a_removed_object_is_recorded_as_lost() -> None:
    """`object.removed` carries its id in the payload, and losing it is the transition
    a missing-part check reads. Mapping it to `object_moved` would report the object as
    still present."""
    timeline = Timeline()
    entry = record_world_event(
        timeline,
        Event(type=EventType.object_removed, payload={"object_id": "BRK-118"}),
        3.0,
    )
    assert entry is not None and entry.kind is EventKind.object_lost
    assert entry.object_id == "BRK-118"
    assert timeline.presence_of("BRK-118") is Presence.absent


def test_events_with_no_temporal_meaning_are_dropped_not_renamed() -> None:
    timeline = Timeline()
    result = record_world_event(timeline, Event(type=EventType.sensor_connected), 1.0)
    assert result is None
    assert len(timeline) == 0


def test_a_world_publishes_into_its_timeline() -> None:
    world = SpatialWorld()
    timeline = Timeline()
    ticks = iter([1.0, 2.0, 3.0, 4.0, 5.0])
    attach_timeline(world, timeline, clock=lambda: next(ticks))
    world.objects.upsert(WorldObject(id="BRK-118", label="bracket", confidence=0.9))
    world.events.publish_nowait(
        ObjectUpdatedEvent(object_id="BRK-118", current=WorldObject(id="BRK-118", label="bracket", confidence=0.9))
    )
    assert timeline.presence_of("BRK-118") is Presence.present
    assert len(timeline) == 1


def test_the_world_no_longer_holds_an_unbounded_history() -> None:
    """`core/history`'s stores were the sink for every world event and grew without
    limit. Their removal is the point of this task, not a side effect."""
    world = SpatialWorld()
    assert not hasattr(world, "history")
    assert isinstance(world.timeline, Timeline)
    with pytest.raises(ModuleNotFoundError):
        __import__("core.history.stores")


def test_a_world_starts_with_a_bounded_timeline_from_settings() -> None:
    """The ceiling is configuration, not a constant buried in the constructor."""
    from core.config import settings

    world = SpatialWorld()
    # Milliseconds apart, so it is the count ceiling being tested and not the age one.
    for index in range(settings.world_timeline_max_events + 10):
        world.timeline.append(_event(EventKind.object_moved, index * 0.001, object_id="o1"))
    assert len(world.timeline) == settings.world_timeline_max_events


def test_appending_is_cheap_enough_for_the_fast_loop() -> None:
    """Spec §3.4's budgets must hold with the timeline in the loop."""
    timeline = Timeline()
    start = time.perf_counter()
    for index in range(10_000):
        timeline.append(_event(EventKind.object_moved, index * 0.001, object_id="o1"))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 100.0, f"10k appends took {elapsed_ms:.1f} ms"
    # And the appends happened: a timeline that silently refused them would be fast.
    # Ten seconds of events, so only the count ceiling prunes.
    assert len(timeline) == TIMELINE_MAX_EVENTS
