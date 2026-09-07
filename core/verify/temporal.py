"""A verdict about a sequence, not about a frame (spec §7.2's fifth bullet, spec §2.5).

Every verifier before this one judges a single normalized frame. Some of the checks this
product is sold on are not statements about a frame at all: a fastener held in place while a
hand covers the region, and gone when the hand lifts, was never installed — and it looks
correct in every frame it appears in. That is what this module exists to catch.

Four decisions, each one a test in `tests/test_stage5_5_temporal.py`:

- **The transition is authored, never inferred.** `transition_from` reads `from_state`,
  `to_state`, `require_hand_withdrawn` and `within_s` off the `ExpectedObservation` and raises
  `TransitionNotAuthored` when the two states are absent. A verifier that picks the transition
  it should have seen out of the history it is judging will always find one.
- **A partial history is refused, not judged.** The buffer is bounded and allowed to forget
  (`TIMELINE_MAX_EVENTS`, `TIMELINE_MAX_AGE_S`). When the start of the step is no longer in
  it, the verdict is `UNCERTAIN(ambiguous_observation)`. Forgetting is told from quiet by
  reading both bounds: a buffer at capacity whose oldest event postdates the step start has
  dropped something; the same buffer below capacity simply had nothing to record.
- **A contradiction outranks an occlusion.** A part seen present and then seen absent, both
  while the region was readable, is a `FAIL` even if a hand is in the region now — otherwise
  keeping a hand over the part would be a way to bury a removal the desk had already seen.
  (On this desk `Verifier.verify` refuses an occluded region before `_observe` runs at all,
  because Desk Sense freezes those cells to `Occupancy.unknown`; the ordering here is what
  decides the case where it does not.)
- **The evidence is the window, not a crop.** `_observe` returns the hash of the canonical
  JSON of the transitions it walked, so what an auditor is handed is the reasoning. A snapshot
  is precisely what cannot substantiate a temporal verdict.

Nothing here writes to the timeline. The buffer is filled by perception, touch and the audited
gateway (CLAUDE.md); a verifier that can write the history it judges can manufacture its own
evidence. `tests/test_stage5_5_temporal.py` asserts the absence by reading this file, so the
name of the method that would do it does not appear below either.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from core.desk_sense.models import DeskSenseState
from core.guidance.models import ExpectedObservation
from core.surface.scene import RectMM
from core.surface.units import bounds_m_from_rect
from core.verify.base import VerificationContext, Verifier
from core.verify.models import Measurement, ObservationResult, Outcome, UncertainReason
from core.world.timeline import EventKind, Presence, Timeline, TimelineEvent

# How long after the hand left a region must be quiet before a temporal check will judge it.
# Below this the operator's fingers are still inside the frame the camera is about to be asked
# about, and Desk Sense's occupancy for those cells is one observation out of date.
TEMPORAL_SETTLE_S = 0.4

#: The three region events Desk Sense writes, as presence. `region_unknown` is this desk's
#: occlusion event: the service freezes cells a hand covers to `Occupancy.unknown` rather than
#: emitting `hand_entered`, so both are handled and neither is collapsed to `absent`.
_PRESENCE_BY_KIND = {
    EventKind.region_occupied: Presence.present,
    EventKind.region_released: Presence.absent,
    EventKind.region_unknown: Presence.unknown,
}


class TransitionNotAuthored(ValueError):
    """The step did not say which transition to look for.

    Unreachable from a loaded procedure — `ExpectedObservation` already refuses a
    `state_transition` with no `from_state` or `to_state` — and kept for the caller who
    builds one in code, who is exactly the caller who needs to be stopped.
    """


class TemporalPhase(StrEnum):
    """Where the walk of the window ended up. Reported through the outcome, not stored."""

    absent = "absent"
    hand_present = "hand_present"
    settled_present = "settled_present"
    contradicted = "contradicted"


@dataclass(frozen=True)
class TransitionSpec:
    """What the step author asked to be shown, and nothing derived from the history."""

    from_state: Presence
    to_state: Presence
    require_hand_withdrawn: bool = False
    within_s: float | None = None


def transition_from(expected: ExpectedObservation) -> TransitionSpec:
    """The authored transition, or a refusal to invent one."""
    if expected.from_state is None or expected.to_state is None:
        raise TransitionNotAuthored(
            "a state_transition step must author both from_state and to_state; "
            "a verifier that guesses which transition it should have seen will find one"
        )
    return TransitionSpec(
        from_state=expected.from_state,
        to_state=expected.to_state,
        require_hand_withdrawn=expected.require_hand_withdrawn,
        within_s=expected.within_s,
    )


def presence_history(
    timeline: Timeline, region_id: str, since_s: float
) -> tuple[tuple[float, Presence], ...]:
    """The region's presence, in order, as the buffer recorded it.

    Stored alongside the verdict so an auditor sees the sequence the state machine walked
    rather than only where it ended.
    """
    return tuple(
        (event.at_s, _PRESENCE_BY_KIND[event.kind])
        for event in timeline.for_region(region_id, since_s=since_s)
        if event.kind in _PRESENCE_BY_KIND
    )


@dataclass(frozen=True)
class _Walk:
    """What one pass over the window established. Nothing here is a verdict."""

    presence: Presence
    reached_at_s: float | None
    contradicted: bool
    occluded_now: bool
    withdrawn_at_s: float | None


def _walk(events: tuple[TimelineEvent, ...], spec: TransitionSpec) -> _Walk:
    presence = Presence.unknown
    saw_from = False
    reached: float | None = None
    contradicted = False
    occluded = False
    withdrawn: float | None = None

    for event in events:
        if event.kind is EventKind.hand_entered:
            occluded = True
            continue
        if event.kind is EventKind.hand_left:
            occluded = False
            withdrawn = event.at_s
            continue
        observed = _PRESENCE_BY_KIND.get(event.kind)
        if observed is None:
            continue
        if observed is Presence.unknown:
            # Losing sight of the region is not the part leaving it.
            occluded = True
            presence = Presence.unknown
            continue
        if occluded:
            occluded = False
            withdrawn = event.at_s
        presence = observed
        if reached is None and presence is spec.from_state:
            saw_from = True
        elif reached is None and saw_from and presence is spec.to_state:
            reached = event.at_s
        elif reached is not None and presence is not spec.to_state:
            contradicted = True

    return _Walk(
        presence=presence,
        reached_at_s=reached,
        contradicted=contradicted,
        occluded_now=occluded,
        withdrawn_at_s=withdrawn,
    )


def _settled(walk: _Walk, spec: TransitionSpec, now_s: float) -> bool:
    """Whether the region has been quiet long enough to be judged.

    Only asked when the author said the hand must be withdrawn. A step that does not care
    still refuses while the hand is actually there — that is `occluded_now`, above — but it
    does not wait out the settle window, so the authored flag decides a real difference.
    """
    if not spec.require_hand_withdrawn:
        return True
    if walk.withdrawn_at_s is None:
        return True
    return now_s - walk.withdrawn_at_s >= TEMPORAL_SETTLE_S


def _phase(walk: _Walk, spec: TransitionSpec, now_s: float) -> TemporalPhase:
    if walk.contradicted:
        return TemporalPhase.contradicted
    if walk.occluded_now:
        return TemporalPhase.hand_present
    if walk.reached_at_s is None:
        return TemporalPhase.absent
    if not _settled(walk, spec, now_s):
        return TemporalPhase.hand_present
    return TemporalPhase.settled_present


def region_id_for(state: DeskSenseState, region_mm: RectMM) -> str | None:
    """The Desk Sense region containing the rectangle's centre, or `None`.

    `ExpectedObservation` carries a rectangle and the timeline carries `SurfaceRegion.id`, so
    one of the two has to be resolved to the other. It happens here, once, and a rectangle
    over no known region is `UNCERTAIN(region_unknown)` rather than a made-up id that would
    quietly match nothing in the buffer for the rest of the procedure.
    """
    x_m, y_m, w_m, h_m = bounds_m_from_rect(region_mm)
    centre_m = (x_m + w_m / 2.0, y_m + h_m / 2.0)
    for region in state.regions:
        if region.contains(centre_m):
            return region.id
    return None


def window_incomplete(timeline: Timeline, step_started_at_s: float, now_s: float) -> bool:
    """Whether the start of the step has been forgotten.

    Two bounds, two ways to lose it. A step longer than `max_age_s` has aged out of the
    buffer whatever else happened; a buffer *at capacity* whose oldest surviving event
    postdates the step start has evicted whatever came before it. Below capacity, an empty
    early window means nothing happened — which is a real answer and not a gap.
    """
    if now_s - step_started_at_s > timeline.max_age_s:
        return True
    oldest = timeline.oldest_at_s
    return (
        oldest is not None
        and oldest > step_started_at_s
        and len(timeline) >= timeline.max_events
    )


class TemporalVerifier(Verifier):
    """`state_transition`, judged over the world timeline."""

    name = "temporal"
    version = "1.0"
    kind = "state_transition"

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        spec = transition_from(expected)
        timeline = context.timeline
        if timeline is None:
            return _refused(UncertainReason.sensor_unavailable, None)
        if region_mm is None:
            return _refused(UncertainReason.ambiguous_observation, None)
        region_id = region_id_for(context.desk_state, region_mm)
        if region_id is None:
            return _refused(UncertainReason.region_unknown, None)

        since_s = context.step_started_at_s
        events = timeline.for_region(region_id, since_s=since_s)
        evidence_hash = context.evidence.record_timeline_window(events, context.now_s)
        if window_incomplete(timeline, since_s, context.now_s):
            return _refused(UncertainReason.ambiguous_observation, evidence_hash)

        # How many times the region's presence changed during the step, carried on the verdict
        # because it is the number that separates "installed once" from "installed, then
        # removed" — the two histories this verifier exists to tell apart.
        changes = Measurement(value=float(len(presence_history(timeline, region_id, since_s))), unit="state")
        walk = _walk(events, spec)
        phase = _phase(walk, spec, context.now_s)
        if phase is TemporalPhase.contradicted:
            return ObservationResult(
                outcome=Outcome.FAIL, measurement=changes, evidence_hash=evidence_hash
            )
        if phase is TemporalPhase.hand_present:
            return _refused(UncertainReason.occluded, evidence_hash, changes)
        if phase is TemporalPhase.absent:
            return _refused(UncertainReason.not_yet_observed, evidence_hash, changes)
        reached_at_s = walk.reached_at_s
        if (
            spec.within_s is not None
            and reached_at_s is not None
            and reached_at_s - since_s > spec.within_s
        ):
            return ObservationResult(
                outcome=Outcome.FAIL, measurement=changes, evidence_hash=evidence_hash
            )
        return ObservationResult(
            outcome=Outcome.PASS, measurement=changes, evidence_hash=evidence_hash
        )


def _refused(
    reason: UncertainReason,
    evidence_hash: str | None,
    measurement: Measurement | None = None,
) -> ObservationResult:
    return ObservationResult(
        outcome=Outcome.UNCERTAIN,
        reason=reason,
        measurement=measurement,
        evidence_hash=evidence_hash,
    )


__all__ = [
    "TEMPORAL_SETTLE_S",
    "TemporalPhase",
    "TemporalVerifier",
    "TransitionNotAuthored",
    "TransitionSpec",
    "presence_history",
    "region_id_for",
    "transition_from",
    "window_incomplete",
]
