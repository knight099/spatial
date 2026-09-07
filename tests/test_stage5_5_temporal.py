"""Stage 5.5 Task 10: a verdict about a sequence, not about a frame.

The test this task exists for is `test_a_part_that_appears_and_disappears_inside_the_step_fails`.
Every verifier before this one reads one normalized frame, and a frame-at-a-time verifier
passes that history: the fastener really was there in the frame it was photographed in. Only
the world timeline (spec §2.5) can say it left again.

The rest of the module is the honesty around that: a hand in the region refuses, a hand that
left 200 ms ago refuses, a step whose beginning has been forgotten refuses and *says so*
rather than judging what survived, and the window the verdict rested on is stored as evidence
so an auditor reads the sequence rather than the conclusion.

The builders come from `test_stage5_5_base` — one desk, one calibration in which a camera
pixel is a desk millimetre — so nothing here re-describes a bench.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.desk_sense.models import CalibrationAccuracy, DeskSenseState, ScaleSource
from core.guidance.loader import ProcedureInvalid, load_procedure
from core.guidance.models import ExpectedObservation
from core.verify.base import VerificationContext
from core.verify.evidence import EvidenceStore, canonical_window_bytes
from core.verify.models import MachineDecider, Outcome, UncertainReason
from core.verify.registry import PENDING_KINDS, VERIFIERS, verifier_for
from core.verify.temporal import (
    TEMPORAL_SETTLE_S,
    TemporalPhase,
    TemporalVerifier,
    TransitionNotAuthored,
    TransitionSpec,
    presence_history,
    region_id_for,
    transition_from,
    window_incomplete,
)
from core.world.timeline import EventKind, Presence, Timeline, TimelineEvent
from tests.test_stage5_5_base import (
    NOW_S,
    P95_MM,
    REGION,
    RecordingEvidence,
    calibration,
    catalogue,
    context,
    frame,
)

SOURCE = Path(__file__).resolve().parents[1] / "core" / "verify" / "temporal.py"

#: The whole desk is one Desk Sense region in the shared builders, so this is the id every
#: event below carries and the id `region_id_for` must resolve `REGION` to.
REGION_ID = "whole-desk"
STEP_STARTED_AT_S = 90.0

INSTALLED = ExpectedObservation(
    kind="state_transition",
    region_mm=REGION,
    from_state=Presence.absent,
    to_state=Presence.present,
    require_hand_withdrawn=True,
)
UNGUARDED = INSTALLED.model_copy(update={"require_hand_withdrawn": False})
PROMPTLY = INSTALLED.model_copy(update={"within_s": 2.0})


def event(kind: EventKind, at_s: float, *, region_id: str = REGION_ID) -> TimelineEvent:
    return TimelineEvent(kind=kind, at_s=at_s, region_id=region_id)


def timeline_of(*events: TimelineEvent, max_events: int = 64) -> Timeline:
    line = Timeline(max_events=max_events)
    for item in events:
        line.append(item)
    return line


# The canonical spec §7.2 sequence: the region was empty, the operator reached in, the part is
# there, and the hand is out of the way again.
INSTALLATION = (
    event(EventKind.region_released, 91.0),
    event(EventKind.hand_entered, 92.0),
    event(EventKind.region_occupied, 93.0),
    event(EventKind.hand_left, 94.0),
)
# The failure mode this task exists for: held in place, photographed, taken away again.
HELD_FOR_THE_CAMERA = (
    event(EventKind.region_released, 91.0),
    event(EventKind.hand_entered, 92.0),
    event(EventKind.region_occupied, 93.0),
    event(EventKind.region_released, 94.0),
    event(EventKind.hand_left, 95.0),
)


def judge(
    *events: TimelineEvent,
    expected: ExpectedObservation = INSTALLED,
    step_started_at_s: float = STEP_STARTED_AT_S,
    max_events: int = 64,
    evidence: RecordingEvidence | None = None,
) -> tuple[Outcome, UncertainReason | None]:
    """One temporal verdict, reduced to what it said."""
    verdict = TemporalVerifier().verify(
        expected,
        context(
            timeline=timeline_of(*events, max_events=max_events),
            step_started_at_s=step_started_at_s,
            evidence=evidence,
        ),
    )
    assert isinstance(verdict.decider, MachineDecider)
    assert verdict.decider.verifier == "temporal"
    return (verdict.outcome, verdict.reason)


# --- the four states ----------------------------------------------------------


def test_absent_then_present_with_the_hand_withdrawn_passes() -> None:
    """Spec §7.2's own sequence, and the only history here that may pass."""
    assert judge(*INSTALLATION) == (Outcome.PASS, None)


def test_a_part_that_appears_and_disappears_inside_the_step_fails() -> None:
    """The fastener held in place for the camera and then removed.

    A frame-at-a-time verifier passes this history: at 93.0 s the part really is in the
    region. Only the sequence says it left, which is the whole reason this verifier exists.
    """
    assert judge(*HELD_FOR_THE_CAMERA) == (Outcome.FAIL, None)
    # And the frame verifiers' own answer, for contrast: the last thing this region was seen
    # to be is empty, so nothing about the final state distinguishes the two histories from
    # each other — `INSTALLATION` minus its last two events ends absent too.
    assert judge(*HELD_FOR_THE_CAMERA[:2]) == (Outcome.UNCERTAIN, UncertainReason.occluded)


def test_a_hand_in_the_region_now_is_uncertain_not_a_pass() -> None:
    """Reached the state, then a hand went back in: we cannot see the region now."""
    assert judge(
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 92.0),
        event(EventKind.hand_entered, 93.0),
    ) == (Outcome.UNCERTAIN, UncertainReason.occluded)


def test_a_removal_already_seen_is_not_buried_by_putting_a_hand_back() -> None:
    """A contradiction outranks an occlusion, and the ordering has to decide something.

    The part was fitted, the desk saw it come off again, and *then* a hand went back over the
    region. Both flags are set at the end of the walk, so `_phase`'s ordering is the whole
    verdict: contradiction first is a `FAIL`, occlusion first is an `UNCERTAIN` an operator
    could produce on demand by keeping a hand over the part.
    """
    events = (
        *HELD_FOR_THE_CAMERA,
        event(EventKind.hand_entered, 96.0),
    )
    assert judge(*events) == (Outcome.FAIL, None)
    # Both conditions really are live in that history, proved from the outside: drop the
    # removal and the trailing hand refuses; drop the hand and the removal fails.
    assert judge(
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 93.0),
        event(EventKind.hand_entered, 96.0),
    ) == (Outcome.UNCERTAIN, UncertainReason.occluded)
    assert judge(*HELD_FOR_THE_CAMERA) == (Outcome.FAIL, None)


def test_a_hand_that_left_200_ms_ago_is_uncertain() -> None:
    """Inside `TEMPORAL_SETTLE_S`: the fingers are still in the frame being judged."""
    left_at_s = NOW_S - 0.2
    assert left_at_s > NOW_S - TEMPORAL_SETTLE_S
    assert judge(
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 92.0),
        event(EventKind.hand_left, left_at_s),
    ) == (Outcome.UNCERTAIN, UncertainReason.occluded)


def test_a_step_that_does_not_require_withdrawal_does_not_wait_out_the_settle() -> None:
    """The authored flag decides a real difference, or it decides nothing.

    Same history as the test above, and the only change is
    `require_hand_withdrawn=False` — so the settle window is the authored requirement rather
    than a rule this verifier applies to every step.
    """
    events = (
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 92.0),
        event(EventKind.hand_left, NOW_S - 0.2),
    )
    assert judge(*events, expected=UNGUARDED) == (Outcome.PASS, None)
    assert judge(*events) == (Outcome.UNCERTAIN, UncertainReason.occluded)


def test_a_hand_that_left_two_seconds_ago_can_pass() -> None:
    left_at_s = NOW_S - 2.0
    assert left_at_s < NOW_S - TEMPORAL_SETTLE_S
    assert judge(
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 92.0),
        event(EventKind.hand_left, left_at_s),
    ) == (Outcome.PASS, None)


def test_no_transition_yet_is_uncertain_not_a_fail() -> None:
    """The operator is mid-task. A `FAIL` here would block a correct procedure."""
    assert judge(event(EventKind.region_released, 91.0)) == (
        Outcome.UNCERTAIN,
        UncertainReason.not_yet_observed,
    )
    # Nothing at all recorded for this region is the same answer, and not a `FAIL` either.
    assert judge() == (Outcome.UNCERTAIN, UncertainReason.not_yet_observed)


def test_a_part_already_there_when_the_step_began_is_not_a_pass() -> None:
    """`from_state` has to be *seen*; a region that was occupied all along transitioned
    nowhere, and passing it would credit the operator with work the desk never watched."""
    assert judge(event(EventKind.region_occupied, 91.0)) == (
        Outcome.UNCERTAIN,
        UncertainReason.not_yet_observed,
    )


def test_losing_sight_of_the_region_is_not_the_part_leaving_it() -> None:
    """`region_unknown` is Desk Sense's occlusion event, and it must not read as absent.

    Collapsing it to `absent` would turn every operator who leaned over a finished step into
    a `FAIL` — the exact collapse `Occupancy.unknown` exists to prevent.
    """
    assert judge(
        event(EventKind.region_released, 91.0),
        event(EventKind.region_occupied, 92.0),
        event(EventKind.region_unknown, 93.0),
        event(EventKind.region_occupied, 94.0),
    ) == (Outcome.PASS, None)


def test_a_deadline_that_elapsed_fails_and_one_that_was_met_passes() -> None:
    """`within_s`, bounded on both sides of the authored two seconds."""
    late = (event(EventKind.region_released, 91.0), event(EventKind.region_occupied, 95.0))
    prompt = (event(EventKind.region_released, 91.0), event(EventKind.region_occupied, 92.0))
    assert judge(*late, expected=PROMPTLY) == (Outcome.FAIL, None)
    assert judge(*prompt, expected=PROMPTLY) == (Outcome.PASS, None)
    # Without the authored deadline the slow one is a pass, so the `FAIL` above is the
    # deadline and not something else about the history.
    assert judge(*late, expected=UNGUARDED) == (Outcome.PASS, None)


# --- refusing rather than judging ---------------------------------------------


def test_a_pruned_window_returns_uncertain_naming_the_pruning() -> None:
    """A buffer that has forgotten the start of the step must not judge what is left.

    Capacity is what makes it detectable: three events into a two-event ring leaves an oldest
    event that postdates the step, in a buffer that is full — which is forgetting, not quiet.
    """
    outcome, reason = judge(
        event(EventKind.region_occupied, 91.0),
        event(EventKind.region_released, 92.0),
        event(EventKind.region_occupied, 93.0),
        max_events=2,
    )
    assert (outcome, reason) == (Outcome.UNCERTAIN, UncertainReason.ambiguous_observation)
    # The same three events in a buffer that could hold them are judged, so the refusal above
    # is the pruning and not the sequence.
    assert judge(
        event(EventKind.region_occupied, 91.0),
        event(EventKind.region_released, 92.0),
        event(EventKind.region_occupied, 93.0),
        expected=UNGUARDED,
    ) == (Outcome.PASS, None)


def test_a_step_older_than_the_buffers_age_bound_is_refused() -> None:
    """The other way to lose the beginning of a step, and the reason `0.0` fails closed."""
    line = timeline_of(event(EventKind.region_released, 91.0))
    assert window_incomplete(line, NOW_S - line.max_age_s - 1.0, NOW_S) is True
    assert window_incomplete(line, NOW_S - line.max_age_s + 1.0, NOW_S) is False
    # A step that began longer ago than the buffer can hold: whatever it still contains, the
    # beginning is gone. The same history judged from a step start inside the bound passes,
    # so this is the age bound and nothing else about the sequence.
    assert judge(*INSTALLATION, step_started_at_s=NOW_S - line.max_age_s - 1.0) == (
        Outcome.UNCERTAIN,
        UncertainReason.ambiguous_observation,
    )
    assert judge(*INSTALLATION, step_started_at_s=NOW_S - line.max_age_s + 1.0) == (
        Outcome.PASS,
        None,
    )


def test_a_desk_with_no_timeline_is_uncertain_not_a_pass() -> None:
    verdict = TemporalVerifier().verify(INSTALLED, context(timeline=None))
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.sensor_unavailable


def test_a_region_no_desk_region_contains_is_refused_rather_than_invented() -> None:
    """A rectangle over unmapped desk has no `SurfaceRegion.id`, and one must not be guessed:
    a made-up id matches nothing in the buffer for the rest of the procedure."""
    unmapped = VerificationContext(
        frame=frame(),
        reference=frame(),
        desk_state=DeskSenseState(
            desk_id="desk-1",
            calibration_id="cal-1",
            accuracy=CalibrationAccuracy(
                rms_mm=P95_MM / 2.0, p95_mm=P95_MM, inlier_count=40, sample_count=48
            ),
            scale_source=ScaleSource.charuco,
            regions=(),
        ),
        calibration=calibration(),
        detections=(),
        catalogue=catalogue(),
        evidence=RecordingEvidence(),
        now_s=NOW_S,
        timeline=timeline_of(*INSTALLATION),
        step_started_at_s=STEP_STARTED_AT_S,
    )
    verdict = TemporalVerifier().verify(INSTALLED, unmapped)
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.region_unknown
    assert region_id_for(unmapped.desk_state, REGION) is None


def test_the_tolerance_versus_accuracy_invariant_still_applies() -> None:
    """A tight positional tolerance short-circuits in the base class, before any history.

    The empty `windows` list is the proof: the timeline was never read, so this is the
    short-circuit rather than a temporal verdict that happened to agree with it.
    """
    evidence = RecordingEvidence()
    tight = INSTALLED.model_copy(update={"tolerance_mm": P95_MM})
    assert judge(*INSTALLATION, expected=tight, evidence=evidence) == (
        Outcome.UNCERTAIN,
        UncertainReason.insufficient_calibration_accuracy,
    )
    assert evidence.windows == []
    # Same history, a tolerance the desk can resolve, and it is judged after all.
    loose = INSTALLED.model_copy(update={"tolerance_mm": P95_MM * 2.0})
    generous = RecordingEvidence()
    assert judge(*INSTALLATION, expected=loose, evidence=generous) == (Outcome.PASS, None)
    assert len(generous.windows) == 1


# --- what the author must state -----------------------------------------------


def test_a_step_missing_its_authored_transition_is_refused() -> None:
    """Both halves: the loader refuses the document, and `transition_from` refuses the object.

    Nothing is inferred from the timeline. A verifier that picks the transition it should have
    seen out of the history it is judging will always find one.
    """
    document = {
        "id": "no-transition",
        "revision": "A",
        "title": "Missing the transition",
        "product": "Test valve",
        "parts": [],
        "steps": [
            {
                "id": "s1",
                "ordinal": 1,
                "title": "Insert",
                "instruction": "Insert the stem.",
                "expected_observation": {"kind": "state_transition", "from_state": "absent"},
            }
        ],
    }
    with pytest.raises(ProcedureInvalid, match="from_state and to_state"):
        load_procedure(document)

    # The model refuses it too, so `TransitionNotAuthored` is unreachable from any authored
    # document — it exists for the caller who builds an observation in code, which is exactly
    # the caller a validator cannot stop.
    with pytest.raises(ValidationError, match="from_state and to_state"):
        ExpectedObservation(kind="state_transition")
    with pytest.raises(TransitionNotAuthored, match="guesses"):
        transition_from(ExpectedObservation.model_construct(kind="state_transition"))
    with pytest.raises(TransitionNotAuthored):
        transition_from(ExpectedObservation(kind="part_present", part_id="stem"))

    spec = transition_from(PROMPTLY)
    assert spec == TransitionSpec(
        from_state=Presence.absent,
        to_state=Presence.present,
        require_hand_withdrawn=True,
        within_s=2.0,
    )


# --- evidence, and what a verifier may not touch ------------------------------


def test_the_timeline_window_is_stored_as_evidence() -> None:
    """The verdict names the window, and the window holds exactly the events it walked."""
    store = EvidenceStore()
    line = timeline_of(
        *INSTALLATION[:3],
        # A different region's event, in the same buffer, to prove the window is filtered.
        event(EventKind.region_occupied, 93.5, region_id="somewhere-else"),
        INSTALLATION[3],
    )
    verdict = TemporalVerifier().verify(
        INSTALLED,
        context(evidence=store, timeline=line, step_started_at_s=STEP_STARTED_AT_S),
    )
    assert verdict.outcome is Outcome.PASS
    assert verdict.evidence_hash is not None
    payload = store.load(verdict.evidence_hash)
    assert payload == canonical_window_bytes(INSTALLATION)
    decoded = json.loads(payload.decode("utf-8"))
    assert [entry["kind"] for entry in decoded] == [
        "region_released",
        "hand_entered",
        "region_occupied",
        "hand_left",
    ]
    assert [entry["at_s"] for entry in decoded] == [91.0, 92.0, 93.0, 94.0]
    assert {entry["region_id"] for entry in decoded} == {REGION_ID}

    ref = store.store_window(INSTALLATION, NOW_S)
    assert ref.hash == verdict.evidence_hash
    assert ref.kind == "timeline_window"
    assert ref.event_count == 4
    assert ref.width is None and ref.height is None
    assert 100 < ref.bytes_len < 1000
    # Order is content: the same events in the other order are different evidence.
    assert store.store_window(tuple(reversed(INSTALLATION)), NOW_S).hash != ref.hash


def test_the_verdict_carries_how_many_times_the_region_changed() -> None:
    """The number that separates "installed once" from "installed, then removed"."""
    once = TemporalVerifier().verify(
        INSTALLED,
        context(timeline=timeline_of(*INSTALLATION), step_started_at_s=STEP_STARTED_AT_S),
    )
    removed = TemporalVerifier().verify(
        INSTALLED,
        context(
            timeline=timeline_of(*HELD_FOR_THE_CAMERA), step_started_at_s=STEP_STARTED_AT_S
        ),
    )
    assert once.measurement is not None and removed.measurement is not None
    assert once.measurement.value == 2.0
    assert removed.measurement.value == 3.0
    assert once.measurement.unit == "state"
    # No tolerance was stated, and a temporal verdict is not a measurement against one.
    assert once.measurement.within_tolerance is None


def test_presence_history_is_the_sequence_the_state_machine_walked() -> None:
    line = timeline_of(*HELD_FOR_THE_CAMERA)
    assert presence_history(line, REGION_ID, STEP_STARTED_AT_S) == (
        (91.0, Presence.absent),
        (93.0, Presence.present),
        (94.0, Presence.absent),
    )
    # Hand events are not presence, and another region's events are not this region's.
    assert presence_history(line, "somewhere-else", STEP_STARTED_AT_S) == ()
    assert presence_history(line, REGION_ID, 93.5) == ((94.0, Presence.absent),)


def test_the_verifier_cannot_append_to_the_timeline() -> None:
    """A verifier that can write the history it judges can manufacture its own evidence."""
    source = SOURCE.read_text(encoding="utf-8")
    assert ".append(" not in source
    assert "timeline.append" not in source
    # And the method really exists, so the assertion above is about restraint rather than
    # about a name nothing has.
    assert callable(Timeline.append)

    line = timeline_of(*INSTALLATION)
    before = len(line)
    assert before == 4
    TemporalVerifier().verify(
        INSTALLED, context(timeline=line, step_started_at_s=STEP_STARTED_AT_S)
    )
    assert len(line) == before


def test_no_verdict_reads_timeline_detail_as_text() -> None:
    """`TimelineEvent.detail` is numbers only, and this verifier reads none of it.

    `detail` is where an OCR string or a model's explanation would have to go if a temporal
    verdict were ever to rest on text (spec §7.2 forbids it), so the state machine reads the
    kind, the time and the region id — and nothing else.
    """
    source = SOURCE.read_text(encoding="utf-8")
    assert "detail" not in source
    assert "object_id" not in source

    detailed = Timeline()
    for item in INSTALLATION:
        detailed.append(item.model_copy(update={"detail": (("area_mm2", 900.0),)}))
    verdict = TemporalVerifier().verify(
        INSTALLED, context(timeline=detailed, step_started_at_s=STEP_STARTED_AT_S)
    )
    assert verdict.outcome is Outcome.PASS
    with pytest.raises(ValidationError):
        TimelineEvent(
            kind=EventKind.region_occupied,
            at_s=1.0,
            detail=(("note", "looks installed"),),  # type: ignore[arg-type]
        )


# --- the registry -------------------------------------------------------------


def test_the_registry_is_still_exhaustive_and_nothing_is_pending() -> None:
    """The Stage 5.5 → 6A gate: every authorable kind is judged by something deterministic."""
    verifier = verifier_for("state_transition")
    assert isinstance(verifier, TemporalVerifier)
    assert VERIFIERS["state_transition"].kind == "state_transition"
    assert PENDING_KINDS == frozenset()
    assert verifier.requires_region is True
    assert not vars(verifier)
    assert [phase.value for phase in TemporalPhase] == [
        "absent",
        "hand_present",
        "settled_present",
        "contradicted",
    ]
