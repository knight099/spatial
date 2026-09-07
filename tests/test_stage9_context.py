"""Stage 9 Task 1 — what the model is actually shown.

Every test here is written against a desk that really held something. A `SpatialContext`
assembled from an empty world is exactly the shape of an initialiser, so a test satisfied by
one would assert nothing: `things=()`, `unknown_regions=()` and `dropped.things == 0` are all
true of a context that was never populated. So each assertion below has a populated case, and
the numeric ones are bounded from both sides.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.agent.context import (
    MAX_MEMORIES_IN_CONTEXT,
    MAX_SERIALISED_BYTES,
    MAX_THINGS_IN_CONTEXT,
    ContextVersioner,
    LabelSource,
    MemoryView,
    ProcedureView,
    ScreenView,
    SpatialContext,
    ThingView,
    assemble,
    state_fingerprint,
)
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.do.untrusted import UntrustedSource, UntrustedText
from core.guidance.models import (
    ExpectedObservation,
    Part,
    Procedure,
    ProcedureStep,
)
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.surface.scene import RectMM
from core.world.bodies import BodyState
from core.world.models import WorldObject
from core.world.understanding import PerceivedThing, SceneUnderstanding
from core.world.world import SpatialWorld

CONTEXT_MODULE = Path("core/agent/context.py")


class _Desk:
    """The `DeskSource` seam: Desk Sense's own state, exactly as the service exposes it."""

    def __init__(self, state: DeskSenseState | None) -> None:
        self.state = state


class _Guidance:
    """The `GuidanceSource` seam. `GuidanceController` satisfies it structurally."""

    def __init__(self, digest: str | None, step: ProcedureStep | None) -> None:
        self.procedure_digest = digest
        self.current_step = step


class _Verdicts:
    """The `VerdictSource` seam: strings the service produced, never an `Outcome`."""

    def __init__(self, pairs: tuple[tuple[str, str], ...]) -> None:
        self._pairs = pairs

    def step_verdicts(self) -> tuple[tuple[str, str], ...]:
        return self._pairs


class _Memory:
    """The `MemoryLike` seam. Task 2's `MemoryRecord` satisfies it structurally."""

    def __init__(self, record_id: str, text: str, authored_by: str, written_at_s: float) -> None:
        self.id = record_id
        self.text = text
        self.authored_by = authored_by
        self.written_at_s = written_at_s


def _accuracy(p95_mm: float = 2.0) -> CalibrationAccuracy:
    return CalibrationAccuracy(rms_mm=1.0, p95_mm=p95_mm, inlier_count=30, sample_count=35)


def _desk_state(
    *,
    regions: tuple[SurfaceRegion, ...],
    scale_source: ScaleSource = ScaleSource.assumed,
) -> DeskSenseState:
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=_accuracy(),
        scale_source=scale_source,
        regions=regions,
        drift_score=0.25,
    )


def _region(name: str, occupancy: Occupancy) -> SurfaceRegion:
    return SurfaceRegion(id=name, bounds_m=(0.0, 0.0, 0.1, 0.1), occupancy=occupancy, legibility=0.8)


def _object(object_id: str, label: str) -> WorldObject:
    return WorldObject(
        id=object_id,
        label=label,
        confidence=0.9,
        position_2d=(120.0, 80.0),
        dimensions_2d=(30.0, 15.0),
    )


def _perceived(label: str, *, observed_at_s: float, confidence: float = 0.6) -> PerceivedThing:
    return PerceivedThing(
        label=UntrustedText(value=label, source=UntrustedSource.vision_model),
        bounds_mm=RectMM(x_mm=10.0, y_mm=20.0, w_mm=40.0, h_mm=25.0),
        confidence=confidence,
        provider="yolo",
        observed_at_s=observed_at_s,
        reliable_fraction=0.72,
    )


def _step() -> ProcedureStep:
    return ProcedureStep(
        id="step-1",
        ordinal=1,
        title="Fit the bracket",
        instruction="Place the bracket in the jig.",
        parts=("bracket",),
        expected_observation=ExpectedObservation(kind="part_present", part_id="bracket"),
    )


def _procedure() -> Procedure:
    return Procedure(
        id="proc-1",
        revision="a",
        title="Bracket build",
        product="widget",
        steps=(_step(),),
        parts=(
            Part(
                id="bracket",
                number="B-1",
                name="Bracket",
                outline_mm=((0.0, 0.0), (30.0, 0.0), (30.0, 15.0), (0.0, 15.0)),
                nominal_size_mm=(30.0, 15.0),
            ),
        ),
    )


def _hand(hand_id: str) -> HandState:
    points = {joint: (0.5, 0.5) for joint in REQUIRED_HAND_JOINTS}
    return HandState(id=hand_id, landmarks_2d=points, confidence=0.9)


def _populated_world() -> SpatialWorld:
    world = SpatialWorld()
    world.objects.upsert(_object("obj-1", "screwdriver"))
    world.objects.upsert(_object("obj-2", "bracket"))
    world.understanding = SceneUnderstanding(
        things=(_perceived("clamp", observed_at_s=12.0),),
        provider="yolo",
        observed_at_s=12.0,
        latency_ms=40.0,
    )
    world.update_hands([_hand("hand-1")])
    world.update_body(BodyState(hand_ids=("hand-1",), confidence=0.8))
    return world


def _full_context() -> SpatialContext:
    world = _populated_world()
    return assemble(
        world=world,
        desk_sense=_Desk(
            _desk_state(
                regions=(
                    _region("cell-0", Occupancy.free),
                    _region("cell-1", Occupancy.occupied),
                    _region("cell-2", Occupancy.unknown),
                )
            )
        ),
        guidance=_Guidance("digest-abc", _step()),
        verification=_Verdicts((("step-1", "UNCERTAIN"),)),
        memory=(_Memory("mem-1", "the jig lives at the back left", "summariser", 9.0),),
        now_s=100.0,
    )


def test_every_field_traces_to_an_owner() -> None:
    context = _full_context()

    # Each model field is populated from an argument, not invented here.
    assert set(SpatialContext.model_fields) == {
        "context_version",
        "observed_at_s",
        "operator",
        "workspace",
        "things",
        "screen",
        # Stage 11's block: what the desk believes connects the two. Populated from a `links`
        # argument the same way every other field is, and empty on a desk that reads no screen.
        "links",
        "procedure",
        "memory",
        "dropped",
    }

    assert context.observed_at_s == 100.0
    assert context.workspace.desk_id == "desk-1"
    assert context.workspace.calibration_id == "cal-1"
    assert len(context.things) == 3
    assert {thing.id for thing in context.things} == {"obj-1", "obj-2", "perceived-yolo-0"}
    assert context.workspace.occupied_regions == ("cell-1",)
    assert context.procedure is not None
    assert context.procedure.step_id == "step-1"
    assert context.procedure.step_title == "Fit the bracket"
    assert context.procedure.verdict_for("step-1") == "UNCERTAIN"
    assert len(context.memory.entries) == 1
    assert context.operator.present is True
    assert context.operator.hand_count == 1
    assert context.operator.attributed_hand_count == 1
    # The paired negative: nothing was dropped, so nothing is claimed to have been.
    assert context.dropped.anything is False
    assert context.dropped.reason is None

    # And the same assembler over a bare world reports absence rather than a default desk.
    empty = assemble(world=SpatialWorld(), now_s=1.0)
    assert empty.workspace.desk_id is None
    assert empty.procedure is None
    assert empty.things == ()
    assert empty.operator.present is False


def test_a_guess_and_a_measurement_are_distinguishable() -> None:
    context = _full_context()
    tracked = [thing for thing in context.things if thing.label_source is LabelSource.object_tracker]
    guessed = [thing for thing in context.things if thing.label_source is LabelSource.vision_model]

    assert len(tracked) == 2
    assert len(guessed) == 1
    assert tracked[0].label_source != guessed[0].label_source
    assert tracked[0].label_source == "object_tracker"
    assert guessed[0].label_source == "vision_model"

    # A model's label arrives fenced, and a tracked label does not need to be.
    assert guessed[0].label.startswith('<untrusted source="vision_model">')
    assert "clamp" in guessed[0].label
    assert "<untrusted" not in tracked[0].label

    # Only the model's opinion carries a measured coverage; a tracked object claims none
    # rather than claiming 1.0.
    assert guessed[0].reliable_fraction == 0.72
    assert tracked[0].reliable_fraction is None

    # The simulated calibration is assumed, and says so.
    assert context.workspace.calibration_measured is False
    assert context.workspace.accuracy_p95_mm == 2.0

    measured = assemble(
        world=_populated_world(),
        desk_sense=_Desk(
            _desk_state(
                regions=(_region("cell-0", Occupancy.free),),
                scale_source=ScaleSource.charuco,
            )
        ),
        now_s=100.0,
    )
    assert measured.workspace.calibration_measured is True


def test_unknown_is_never_folded_into_clear() -> None:
    regions = (
        _region("free-0", Occupancy.free),
        _region("free-1", Occupancy.free),
        _region("busy-0", Occupancy.occupied),
        _region("dark-0", Occupancy.unknown),
        _region("dark-1", Occupancy.unknown),
    )
    context = assemble(
        world=SpatialWorld(),
        desk_sense=_Desk(_desk_state(regions=regions)),
        now_s=5.0,
    )
    assert context.workspace.unknown_regions == ("dark-0", "dark-1")
    assert context.workspace.clear_regions == ("free-0", "free-1")
    assert context.workspace.occupied_regions == ("busy-0",)
    for name in context.workspace.unknown_regions:
        assert name not in context.workspace.clear_regions
        assert name not in context.workspace.occupied_regions

    # Now force the cap below the region count: unknown is the list that survives whole.
    truncated = assemble(
        world=SpatialWorld(),
        desk_sense=_Desk(_desk_state(regions=regions)),
        now_s=5.0,
        max_regions=2,
    )
    assert truncated.workspace.unknown_regions == ("dark-0", "dark-1")
    assert truncated.workspace.clear_regions == ()
    assert truncated.workspace.occupied_regions == ()
    assert truncated.dropped.regions == 3
    assert truncated.dropped.reason is not None


def test_the_serialised_context_is_capped_and_says_what_it_dropped() -> None:
    world = SpatialWorld()
    for index in range(500):
        world.objects.upsert(_object(f"obj-{index:03d}", f"thing {index}"))
    context = assemble(world=world, now_s=7.0)

    assert len(context.things) == MAX_THINGS_IN_CONTEXT
    assert context.dropped.things == 500 - MAX_THINGS_IN_CONTEXT
    payload = context.model_dump_json()
    assert 0 < len(payload) < MAX_SERIALISED_BYTES

    # A guess is dropped before a measurement, and the oldest guess goes first.
    mixed = SpatialWorld()
    for index in range(MAX_THINGS_IN_CONTEXT - 1):
        mixed.objects.upsert(_object(f"obj-{index:03d}", "tracked"))
    mixed.understanding = SceneUnderstanding(
        things=(
            _perceived("old", observed_at_s=1.0),
            _perceived("new", observed_at_s=99.0),
        ),
        provider="yolo",
        observed_at_s=99.0,
        latency_ms=10.0,
    )
    capped = assemble(world=mixed, now_s=100.0)
    assert len(capped.things) == MAX_THINGS_IN_CONTEXT
    assert capped.dropped.things == 1
    survivors = [thing.label for thing in capped.things if thing.label_source is LabelSource.vision_model]
    assert len(survivors) == 1
    assert "new" in survivors[0]

    # And the byte ceiling itself bites: a long memory is dropped rather than serialised.
    long_memory = tuple(
        _Memory(f"mem-{index}", "x" * 400, "model", float(index))
        for index in range(MAX_MEMORIES_IN_CONTEXT)
    )
    squeezed = assemble(
        world=SpatialWorld(),
        memory=long_memory,
        now_s=3.0,
        max_bytes=1_200,
    )
    assert squeezed.dropped.memories > 0
    assert len(squeezed.memory.entries) < MAX_MEMORIES_IN_CONTEXT
    assert 0 < len(squeezed.model_dump_json()) < 1_200


def test_assembly_does_no_io_and_reads_no_clock() -> None:
    tree = ast.parse(CONTEXT_MODULE.read_text(encoding="utf-8"))
    forbidden = {"time", "asyncio", "requests", "httpx", "datetime", "random", "socket", "pathlib"}
    imported: set[str] = set()
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called.add(node.func.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called.add(node.func.attr)
    assert not forbidden & imported, sorted(forbidden & imported)
    assert "open" not in called
    assert "monotonic" not in called
    assert "now" not in called

    # Paired positive over the same walk: the class and the function really are here, so a
    # mistyped path cannot satisfy this test.
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "SpatialContext" in classes
    assert "assemble" in functions
    assert not {node.name for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)}
    assembler = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "assemble")
    assert "now_s" in {arg.arg for arg in assembler.args.kwonlyargs}


def test_the_version_moves_only_when_the_state_moves() -> None:
    world = _populated_world()
    versioner = ContextVersioner()

    first = versioner.next(assemble(world=world, now_s=1.0))
    # The clock moved; the desk did not.
    second = versioner.next(assemble(world=world, now_s=2.0))
    assert first.context_version == 0
    assert second.context_version == 0
    assert state_fingerprint(first) == state_fingerprint(second)

    world.objects.upsert(_object("obj-3", "clamp"))
    third = versioner.next(assemble(world=world, now_s=3.0))
    assert third.context_version == 1
    assert state_fingerprint(third) != state_fingerprint(second)

    # Exactly one, not one per changed field.
    world.objects.upsert(_object("obj-4", "spanner"))
    world.objects.upsert(_object("obj-5", "file"))
    fourth = versioner.next(assemble(world=world, now_s=4.0))
    assert fourth.context_version == 2
    assert versioner.version == 2


def test_there_is_nowhere_to_write_an_outcome() -> None:
    banned = {"pass", "fail", "ok", "verdict", "outcome", "passed", "failed"}
    for model in (SpatialContext, ThingView, ProcedureView, ScreenView, MemoryView):
        for name, field in model.model_fields.items():
            assert name.lower() not in banned, f"{model.__name__}.{name}"
            annotation = str(field.annotation)
            assert "Outcome" not in annotation, f"{model.__name__}.{name}"
            assert "Verdict" not in annotation, f"{model.__name__}.{name}"

    # `verdicts` holds whatever the service said, as strings, and cannot be written to.
    context = _full_context()
    assert context.procedure is not None
    assert context.procedure.verdicts == (("step-1", "UNCERTAIN"),)
    assert isinstance(context.procedure.verdicts, tuple)
    assert context.procedure.verdict_for("step-2") is None

    # The whole procedure came from the guidance seam, digest included — the paired positive
    # that this view is populated rather than empty.
    assert context.procedure.digest == "digest-abc"
    assert _procedure().steps[0].id == context.procedure.step_id
