"""Stage 9 Task 4 — event-driven reasoning, and the counter that makes it falsifiable.

The dangerous test in this file is the one nobody writes: a detector that has been broken so
badly it never fires passes every "did it trigger" assertion that only looks at the empty case.
So `test_suppression_is_counted_and_published` asserts the suppressions by *exact count*, and
every trigger assertion below is paired with the sub-threshold case that must produce nothing.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.agent.context import (
    DropReport,
    LabelSource,
    MemoryView,
    OperatorView,
    ProcedureView,
    ScreenView,
    SpatialContext,
    ThingView,
    WorkspaceView,
    assemble,
)
from core.agent.triggers import (
    DRIFT_THRESHOLD,
    MOVE_THRESHOLD_MM,
    PRESENCE_CONFIDENCE,
    ChangeDetector,
    Trigger,
    TriggerKind,
    spoken_trigger,
)
from core.do.untrusted import UntrustedSource, UntrustedText
from core.surface.scene import RectMM
from core.world.understanding import PerceivedThing, SceneUnderstanding
from core.world.world import SpatialWorld

MODULE = Path("core/agent/triggers.py")


def _thing(
    thing_id: str,
    *,
    x_mm: float = 100.0,
    y_mm: float = 100.0,
    confidence: float = 0.9,
    label: str = "bracket",
) -> ThingView:
    return ThingView(
        id=thing_id,
        label=label,
        label_source=LabelSource.object_tracker,
        confidence=confidence,
        position_mm=(x_mm, y_mm),
        size_mm=(30.0, 15.0),
        source_name="world_model",
        visibility="visible",
    )


def _context(
    *,
    version: int = 1,
    things: tuple[ThingView, ...] = (),
    present: bool = False,
    hand_count: int = 0,
    unknown: tuple[str, ...] = (),
    drift: float = 0.0,
    needs_recalibration: bool = False,
    ordinal: int | None = None,
    instruction: str | None = None,
    screen: ScreenView | None = None,
) -> SpatialContext:
    procedure = (
        None
        if ordinal is None
        else ProcedureView(
            digest="digest-abc",
            step_id=f"step-{ordinal}",
            step_ordinal=ordinal,
            step_title="Fit the bracket",
            step_instruction=instruction,
        )
    )
    return SpatialContext(
        context_version=version,
        observed_at_s=10.0,
        operator=OperatorView(present=present, pose_available=present, hand_count=hand_count),
        workspace=WorkspaceView(
            desk_id="desk-1",
            unknown_regions=unknown,
            drift_score=drift,
            needs_recalibration=needs_recalibration,
        ),
        things=things,
        screen=screen,
        procedure=procedure,
        memory=MemoryView(),
        dropped=DropReport(),
    )


def test_a_trigger_is_a_measured_change_with_a_stated_threshold() -> None:
    before = _context(version=1, things=(_thing("obj-1", x_mm=100.0),))
    nudged = _context(version=2, things=(_thing("obj-1", x_mm=101.0),))
    moved = _context(version=2, things=(_thing("obj-1", x_mm=109.0),))

    quiet = ChangeDetector()
    assert quiet.detect(before, nudged) == ()
    # Measured, and counted as measured: a 1 mm move was seen and deliberately not acted on.
    assert quiet.suppressed[TriggerKind.thing_moved] == 1
    assert quiet.suppressed_total == 1
    assert quiet.suppressed_cycles == 1

    loud = ChangeDetector()
    triggers = loud.detect(before, moved)
    assert len(triggers) == 1
    trigger = triggers[0]
    assert trigger.kind is TriggerKind.thing_moved
    assert trigger.subject == "obj-1"
    assert trigger.units == "mm"
    assert trigger.threshold == MOVE_THRESHOLD_MM == 5.0
    assert trigger.measured == pytest.approx(9.0)
    # Bounded both sides: the threshold itself and the distance nobody travelled.
    assert MOVE_THRESHOLD_MM < trigger.measured < 10.0
    assert trigger.context_version == 2
    assert loud.suppressed_total == 0
    assert loud.suppressed_cycles == 0


def test_suppression_is_counted_and_published() -> None:
    """Twenty quiet cycles are twenty decisions not to think, and they are on the record."""
    still = _context(version=4, things=(_thing("obj-1"),), present=True, hand_count=2)
    detector = ChangeDetector()

    for _ in range(20):
        assert detector.detect(still, still) == ()

    assert detector.cycles == 20
    assert detector.suppressed_cycles == 20
    # An untouched desk is not a desk full of sub-threshold movement: nothing was measured to
    # have changed at all, so no per-kind count moved either.
    assert detector.suppressed_total == 0
    assert detector.suppressed == {}

    # Paired positive over the same detector: a real change still fires, and the twenty
    # suppressions stay exactly twenty afterwards.
    changed = _context(version=5, things=(_thing("obj-1", x_mm=140.0),), present=True, hand_count=2)
    fired = detector.detect(still, changed)
    assert len(fired) == 1
    assert fired[0].kind is TriggerKind.thing_moved
    assert detector.cycles == 21
    assert detector.suppressed_cycles == 20


def _understanding(confidence: float, *, extra: bool = False) -> SceneUnderstanding:
    clamp = PerceivedThing(
        label=UntrustedText(value="clamp", source=UntrustedSource.vision_model),
        bounds_mm=RectMM(x_mm=10.0, y_mm=20.0, w_mm=40.0, h_mm=25.0),
        confidence=confidence,
        provider="yolo",
        observed_at_s=12.0,
        reliable_fraction=0.72,
    )
    things = [clamp]
    if extra:
        things.append(
            PerceivedThing(
                label=UntrustedText(value="spanner", source=UntrustedSource.vision_model),
                bounds_mm=RectMM(x_mm=200.0, y_mm=60.0, w_mm=30.0, h_mm=20.0),
                confidence=0.8,
                provider="yolo",
                # The same instant, so the stable sort keeps the clamp at index 0 and this
                # thing really is a new id rather than a renumbering of an old one.
                observed_at_s=12.0,
                reliable_fraction=0.7,
            )
        )
    return SceneUnderstanding(
        things=tuple(things), provider="yolo", observed_at_s=12.0, latency_ms=40.0
    )


def _advised(confidence: float, *, extra: bool = False, version: int) -> SpatialContext:
    world = SpatialWorld()
    world.understanding = _understanding(confidence, extra=extra)
    context = assemble(world=world, now_s=12.0, version=version)
    return context


def test_a_new_opinion_about_an_unchanged_desk_is_not_a_trigger() -> None:
    """The advisor's confidence wobbles every two seconds. That is not an event."""
    first = _advised(0.55, version=7)
    second = _advised(0.91, version=7)
    assert [thing.id for thing in first.things] == [thing.id for thing in second.things]
    assert first.things[0].confidence == pytest.approx(0.55)
    assert second.things[0].confidence == pytest.approx(0.91)
    assert first.things[0].position_mm == second.things[0].position_mm

    detector = ChangeDetector()
    assert detector.detect(first, second) == ()
    assert detector.suppressed_cycles == 1

    # Paired positive: a genuinely new thing in the same answer does wake the desk.
    third = _advised(0.55, extra=True, version=8)
    assert len(third.things) == 2
    triggers = detector.detect(first, third)
    assert len(triggers) == 1
    assert triggers[0].kind is TriggerKind.thing_appeared
    assert triggers[0].subject == third.things[1].id
    assert PRESENCE_CONFIDENCE < triggers[0].measured <= 1.0
    assert detector.suppressed_cycles == 1


def test_stale_answers_are_dropped() -> None:
    """An answer about version 7 is not an answer about the desk that is now at version 8."""
    context = _context(version=7, things=(_thing("obj-1"),))
    detector = ChangeDetector()
    triggers = detector.detect(_context(version=6), context)
    assert len(triggers) == 1
    trigger = triggers[0]
    assert trigger.context_version == 7

    # Current: acted on, and nothing dropped.
    assert detector.accept(trigger, context_version=7) is True
    assert detector.dropped == 0
    # Moved on: dropped, and counted exactly.
    assert detector.accept(trigger, context_version=8) is False
    assert detector.dropped == 1
    assert detector.accept(trigger, context_version=9) is False
    assert detector.dropped == 2
    # And a version that came back round is still not this trigger's version.
    assert detector.accept(trigger, context_version=7) is True
    assert detector.dropped == 2


def test_the_desk_s_own_state_changes_are_triggers_too() -> None:
    """Every other kind `detect` can emit, each paired with the case that must not fire."""
    detector = ChangeDetector()

    empty = _context(version=1)
    arrived = _context(version=2, present=True, hand_count=2)
    fired = detector.detect(empty, arrived)
    assert [t.kind for t in fired] == [TriggerKind.operator_arrived]
    assert fired[0].measured == 1.0
    left = detector.detect(arrived, _context(version=3))
    assert [t.kind for t in left] == [TriggerKind.operator_left]
    assert left[0].measured == 0.0
    # Unchanged presence is not a trigger, however many hands come and go.
    assert detector.detect(arrived, _context(version=4, present=True, hand_count=1)) == ()

    # A region the camera lost while a hand was over it.
    clear = _context(version=5, present=True, hand_count=1)
    hidden = _context(version=6, present=True, hand_count=1, unknown=("cell-3",))
    entered = detector.detect(clear, hidden)
    assert [t.kind for t in entered] == [TriggerKind.hand_entered_region]
    assert entered[0].subject == "cell-3"
    assert entered[0].measured == 1.0
    assert [t.kind for t in detector.detect(hidden, clear)] == [TriggerKind.hand_left_region]
    # No hand: the same region going unknown is a lighting change, and it is counted as one.
    handless_before = _context(version=7)
    handless_after = _context(version=8, unknown=("cell-3",))
    assert detector.detect(handless_before, handless_after) == ()
    assert detector.suppressed[TriggerKind.hand_entered_region] == 1

    # Drift crossing the threshold, and drift that grew without crossing it.
    drifting = detector.detect(_context(version=9, drift=0.2), _context(version=10, drift=0.9))
    assert [t.kind for t in drifting] == [TriggerKind.desk_unusable]
    assert DRIFT_THRESHOLD <= drifting[0].measured <= 1.0
    assert detector.detect(_context(version=11, drift=0.1), _context(version=12, drift=0.2)) == ()
    assert detector.suppressed[TriggerKind.desk_unusable] == 1

    # A step going forward, and the same step going back.
    forward = detector.detect(_context(version=13, ordinal=1), _context(version=14, ordinal=2))
    assert [t.kind for t in forward] == [TriggerKind.procedure_advanced]
    assert forward[0].measured == 1.0
    assert forward[0].units == "steps"
    assert detector.detect(_context(version=15, ordinal=2), _context(version=16, ordinal=1)) == ()
    assert detector.suppressed[TriggerKind.procedure_advanced] == 1

    # A thing the current step names going missing is two triggers, not one.
    holding = _context(
        version=17,
        things=(_thing("obj-1", label="bracket"),),
        ordinal=1,
        instruction="Place the bracket in the jig.",
    )
    gone = _context(version=18, ordinal=1, instruction="Place the bracket in the jig.")
    kinds = [t.kind for t in detector.detect(holding, gone)]
    assert kinds == [TriggerKind.thing_lost, TriggerKind.needed_tool_missing]
    # A thing the step does not name is a loss and nothing more.
    other = _context(
        version=19,
        things=(_thing("obj-2", label="mug"),),
        ordinal=1,
        instruction="Place the bracket in the jig.",
    )
    assert [t.kind for t in detector.detect(other, gone)] == [TriggerKind.thing_lost]
    # And a thing the desk was barely sure of is not an event in either direction.
    unsure_before = _context(version=20, things=(_thing("obj-3", confidence=0.1),))
    assert detector.detect(unsure_before, _context(version=21)) == ()
    assert detector.detect(_context(version=22), unsure_before) == ()
    assert detector.suppressed[TriggerKind.thing_lost] == 1
    assert detector.suppressed[TriggerKind.thing_appeared] == 1


def test_nothing_emits_the_stage_10_trigger_or_a_spoken_one() -> None:
    """`active_window_changed` is named so the counts have a row for it, and stays unemitted."""
    detector = ChangeDetector()
    quiet = ScreenView(app_name="editor", window_title="a.py", observed_at_s=1.0, source_name="stub")
    loud = ScreenView(app_name="browser", window_title="b", observed_at_s=2.0, source_name="stub")
    assert detector.detect(_context(version=1, screen=quiet), _context(version=2, screen=loud)) == ()
    assert detector.detect(_context(version=1), _context(version=2, screen=loud)) == ()

    # Not even one of the two kinds `detect` may never produce appears anywhere in its output
    # for a desk that changed in every other way at once.
    busy = detector.detect(
        _context(version=3, screen=quiet),
        _context(
            version=4,
            things=(_thing("obj-9"),),
            present=True,
            hand_count=2,
            unknown=("cell-1",),
            drift=0.9,
            ordinal=2,
            screen=loud,
        ),
    )
    kinds = {trigger.kind for trigger in busy}
    assert TriggerKind.active_window_changed not in kinds
    assert TriggerKind.operator_asked not in kinds
    # Paired positive: that desk really did produce the other kinds, so the absence above is
    # an absence and not an empty tuple.
    assert kinds == {
        TriggerKind.thing_appeared,
        TriggerKind.operator_arrived,
        TriggerKind.hand_entered_region,
        TriggerKind.desk_unusable,
    }

    # And the one thing a context diff cannot see: somebody speaking. Built here, never there.
    spoken = spoken_trigger(_context(version=4))
    assert spoken.kind is TriggerKind.operator_asked
    assert spoken.context_version == 4
    assert spoken.measured == spoken.threshold == 1.0

    # Every member is a row the runtime can publish, including the two nothing emits.
    assert len(TriggerKind) == 12
    assert TriggerKind.active_window_changed.value == "active_window_changed"

    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "active_window_changed" not in attributes
    assert "thing_moved" in attributes


def test_nothing_here_reads_a_clock_or_a_camera() -> None:
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    modules: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
            names.update(alias.name for alias in node.names)

    roots = {module.split(".")[0] for module in modules}
    for forbidden in ("providers", "ai", "apps", "devices", "transport", "cv2", "numpy"):
        assert forbidden not in roots, sorted(modules)
    for clock in ("time", "datetime", "asyncio"):
        assert clock not in roots, sorted(modules)
    assert "core.surface" not in modules
    assert not any(module.startswith("core.surface") for module in modules)

    # Paired positive over the same walk: it does read what it claims to compare.
    assert "core.agent.context" in modules
    assert {"SpatialContext", "ThingView"} <= names

    functions = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "detect" in functions
    assert [argument.arg for argument in functions["detect"].args.args] == [
        "self",
        "previous",
        "current",
    ]
    # No `async def` anywhere: a detector that could await could be slow, and this one runs
    # inside the perception cycle.
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)]

    # A trigger holds numbers and names. There is nowhere in it to put a frame, so a trigger
    # can never become a second copy of the picture it was raised about.
    assert set(Trigger.model_fields) == {
        "kind",
        "subject",
        "threshold",
        "measured",
        "units",
        "context_version",
    }
    for name, field in Trigger.model_fields.items():
        rendered = str(field.annotation)
        assert "ndarray" not in rendered, name
        assert "bytes" not in rendered, name
    assert Trigger.model_config["frozen"] is True
    assert Trigger.model_config["extra"] == "forbid"
