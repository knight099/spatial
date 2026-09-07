"""Stage 12 Task 4a — each observer finds its own case and not a neighbour's.

The failure mode being guarded against is an observer that fires on everything: it looks exactly
like an observer that works, right up until the desk is talking every cycle. So every observer
gets two states — one that should fire and a **near-miss that should not** — with exact counts
both ways. A near-miss that produced zero because the observer produced zero for everything is
caught by the firing case sitting next to it in the same test.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.proactive.models import SuggestionBasis, SuggestionBuilder
from core.proactive.notice import (
    RECENT_S,
    ObservedCell,
    ObservedLink,
    ObservedPart,
    ObservedProcedure,
    ObservedVerdict,
    bounds_of,
    notice_confirmed_links,
    notice_lost_objects,
    notice_occupied_cells,
    notice_procedure_position,
    notice_unlocalised_parts,
    notice_unresolved_verdicts,
)
from core.surface.scene import RectMM
from core.world.timeline import EventKind, TimelineEvent

NOTICE_SOURCE = Path(__file__).resolve().parent.parent / "core" / "proactive" / "notice.py"

A_RECT = RectMM(x_mm=100.0, y_mm=120.0, w_mm=40.0, h_mm=30.0)


def event(kind: EventKind, *, at_s: float, object_id: str) -> TimelineEvent:
    return TimelineEvent(kind=kind, at_s=at_s, object_id=object_id)


def test_the_timeline_observer_fires_on_a_loss_and_not_on_a_pick_up() -> None:
    """An object lifted and put down again is the common case, and it must be silent."""
    builder = SuggestionBuilder()
    gone = notice_lost_objects(
        [event(EventKind.object_lost, at_s=95.0, object_id="bolt-1")],
        builder=builder,
        now_s=100.0,
    )
    assert len(gone) == 1
    assert gone[0].basis is SuggestionBasis.timeline_event
    assert gone[0].basis_detail == "bolt-1"

    # The near-miss: lost then seen again.
    returned = notice_lost_objects(
        [
            event(EventKind.object_lost, at_s=95.0, object_id="bolt-2"),
            event(EventKind.object_appeared, at_s=96.0, object_id="bolt-2"),
        ],
        builder=builder,
        now_s=100.0,
    )
    assert len(returned) == 0
    # And a loss older than the window is not news either.
    stale = notice_lost_objects(
        [event(EventKind.object_lost, at_s=100.0 - RECENT_S - 1.0, object_id="bolt-3")],
        builder=builder,
        now_s=100.0,
    )
    assert len(stale) == 0
    # Neither near-miss went through the builder as an unsubstantiated build: they were filtered
    # before it, so the builder's refusal counter stays where the firing case left it.
    assert builder.made == 1
    assert builder.unsubstantiated == 0


def test_the_occupancy_observer_fires_on_occupied_and_not_on_unknown() -> None:
    """`Occupancy.unknown` survives all the way out here, which is the whole reason it exists."""
    builder = SuggestionBuilder()
    occupied = notice_occupied_cells(
        [ObservedCell(id="cell-3-4", bounds=A_RECT, occupied=True, unknown=False)],
        builder=builder,
        now_s=1.0,
    )
    assert len(occupied) == 1
    assert occupied[0].basis is SuggestionBasis.occupancy_change

    for near_miss in (
        ObservedCell(id="cell-9-9", bounds=A_RECT, occupied=False, unknown=False),
        ObservedCell(id="cell-9-9", bounds=A_RECT, occupied=True, unknown=True),
        ObservedCell(id="cell-9-9", bounds=A_RECT, occupied=False, unknown=True),
    ):
        assert len(notice_occupied_cells([near_miss], builder=builder, now_s=1.0)) == 0
    assert builder.made == 1


def test_the_verdict_observer_fires_on_unresolved_and_not_on_resolved() -> None:
    builder = SuggestionBuilder()
    waiting = notice_unresolved_verdicts(
        [ObservedVerdict(step_id="step.02", bounds=A_RECT, unresolved=True)],
        builder=builder,
        now_s=1.0,
    )
    assert len(waiting) == 1
    assert waiting[0].basis_detail == "step.02"
    assert (
        len(
            notice_unresolved_verdicts(
                [ObservedVerdict(step_id="step.03", bounds=A_RECT, unresolved=False)],
                builder=builder,
                now_s=1.0,
            )
        )
        == 0
    )
    assert builder.made == 1


def test_the_link_observer_fires_only_on_a_confirmed_link() -> None:
    """The near-miss is the only link this repository can produce: a coincidence claim."""
    builder = SuggestionBuilder()
    confirmed = notice_confirmed_links(
        [ObservedLink(id="link-1", bounds=A_RECT, confirmed=True)], builder=builder, now_s=1.0
    )
    assert len(confirmed) == 1
    assert confirmed[0].basis is SuggestionBasis.confirmed_link
    assert (
        len(
            notice_confirmed_links(
                [ObservedLink(id="link-2", bounds=A_RECT, confirmed=False)],
                builder=builder,
                now_s=1.0,
            )
        )
        == 0
    )
    assert builder.made == 1


def test_the_procedure_observer_fires_only_when_the_desk_is_waiting() -> None:
    builder = SuggestionBuilder()
    waiting = notice_procedure_position(
        ObservedProcedure(step_id="step.04", ordinal=4, total=9, awaiting_operator=True),
        builder=builder,
        now_s=1.0,
    )
    assert len(waiting) == 1
    assert waiting[0].basis_detail == "step.04"
    # Mid-step, and no procedure at all: both silent.
    assert (
        len(
            notice_procedure_position(
                ObservedProcedure(step_id="step.05", ordinal=5, total=9, awaiting_operator=False),
                builder=builder,
                now_s=1.0,
            )
        )
        == 0
    )
    assert len(notice_procedure_position(None, builder=builder, now_s=1.0)) == 0
    assert builder.made == 1


def test_the_part_observer_needs_both_an_absence_and_a_reason() -> None:
    """"Something is wrong somewhere" is the shape that trains people to stop reading."""
    builder = SuggestionBuilder()
    missing = notice_unlocalised_parts(
        [
            ObservedPart(
                id="part:M6-bolt",
                bounds=None,
                localised=False,
                unlocalised_reason="no_marker_sighting",
            )
        ],
        builder=builder,
        now_s=1.0,
    )
    assert len(missing) == 1
    assert missing[0].basis is SuggestionBasis.unlocalised_part

    for near_miss in (
        ObservedPart(id="part:washer", bounds=A_RECT, localised=True, unlocalised_reason=None),
        ObservedPart(id="part:washer", bounds=None, localised=False, unlocalised_reason=None),
        ObservedPart(
            id="part:washer",
            bounds=A_RECT,
            localised=True,
            unlocalised_reason="no_marker_sighting",
        ),
    ):
        assert len(notice_unlocalised_parts([near_miss], builder=builder, now_s=1.0)) == 0
    assert builder.made == 1


def test_no_observer_fires_on_another_observers_state() -> None:
    """Each observer against the empty version of every other's input: exactly zero, six times."""
    builder = SuggestionBuilder()
    assert len(notice_lost_objects([], builder=builder, now_s=1.0)) == 0
    assert len(notice_occupied_cells([], builder=builder, now_s=1.0)) == 0
    assert len(notice_unresolved_verdicts([], builder=builder, now_s=1.0)) == 0
    assert len(notice_confirmed_links([], builder=builder, now_s=1.0)) == 0
    assert len(notice_procedure_position(None, builder=builder, now_s=1.0)) == 0
    assert len(notice_unlocalised_parts([], builder=builder, now_s=1.0)) == 0
    assert builder.made == 0
    # There is one observer per basis, and the count is pinned: a basis with no observer is a
    # basis nothing can ever cite, and an observer with no basis cannot exist.
    assert len(SuggestionBasis) == 6


def test_bounds_of_points_at_the_source_rectangle_and_admits_when_it_cannot() -> None:
    """The rectangle by value, from the observed thing — not a rectangle invented here."""
    builder = SuggestionBuilder()
    cell = ObservedCell(id="cell-3-4", bounds=A_RECT, occupied=True, unknown=False)
    (occupancy,) = notice_occupied_cells([cell], builder=builder, now_s=1.0)
    assert bounds_of(occupancy, cells=[cell]) == A_RECT

    part_rect = RectMM(x_mm=10.0, y_mm=20.0, w_mm=15.0, h_mm=15.0)
    part = ObservedPart(
        id="part:M6-bolt", bounds=part_rect, localised=False, unlocalised_reason="occluded"
    )
    (unlocalised,) = notice_unlocalised_parts([part], builder=builder, now_s=1.0)
    assert bounds_of(unlocalised, parts=[part]) == part_rect
    # The two rectangles differ, so the assertion above is about the source and not about a
    # constant this module happens to share with the observers.
    assert A_RECT != part_rect

    # A lost object has no current rectangle, by definition, and that is `None` rather than a
    # rectangle at the desk origin.
    (lost,) = notice_lost_objects(
        [event(EventKind.object_lost, at_s=1.0, object_id="bolt-1")], builder=builder, now_s=1.0
    )
    assert bounds_of(lost) is None
    # And so does a part the detector never placed.
    unplaced = ObservedPart(
        id="part:shim", bounds=None, localised=False, unlocalised_reason="occluded"
    )
    (nowhere,) = notice_unlocalised_parts([unplaced], builder=builder, now_s=1.0)
    assert bounds_of(nowhere, parts=[unplaced]) is None


def test_an_observer_reads_and_never_writes() -> None:
    """`ast` over `notice.py`: nothing here mutates anything it read."""
    tree = ast.parse(NOTICE_SOURCE.read_text(encoding="utf-8"))
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    for writer in (
        "append",
        "mutate",
        "set_scene",
        "put",
        "record",
        "save",
        "write",
        "add",
        "update",
        "execute",
        "show",
        "hide",
    ):
        assert writer not in called, writer
    # Paired positive over the same walk: the observers do call something, so the set was not
    # empty because the parse found nothing.
    assert "build" in called
    # And nothing is assigned to at module scope beyond the constant and the view classes: an
    # observer holding state between cycles would remember a suggestion it had already made and
    # never make it again, which is the budget's job and not the observer's.
    module_assignments = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert module_assignments == {"RECENT_S", "__all__"}, sorted(module_assignments)
