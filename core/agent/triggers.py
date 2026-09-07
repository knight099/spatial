"""What wakes expensive reasoning, and what it costs to have decided not to.

Spec §18.6 asks for event-driven reasoning: a model is not asked to think once per perception
cycle, it is asked when something on the desk actually changed. The whole idea is only worth
anything if it is falsifiable, and there is exactly one way to make it so — **count what was
suppressed**. A detector that never fires and a desk that never changes read identically from
the outside, so `ChangeDetector.suppressed_cycles` is published by the runtime beside the
triggers, and `tests/test_stage9_triggers.py` asserts twenty unchanged cycles produce twenty
suppressions rather than nothing at all.

Three properties, each of them a test:

**A trigger is a measured change against a stated threshold.** Every `Trigger` carries the
threshold it crossed, the value that crossed it and the unit both are in. A trigger that said
only "a thing moved" would be an opinion; one that says "9.0 mm against a 5.0 mm threshold" is
a measurement somebody can disagree with.

**A new opinion about an unchanged desk is not a change.** The vision advisor answers every
couple of seconds and its confidences wobble. Only geometry, presence and the desk's own state
are compared here — never a confidence, never a label's wording. Otherwise the desk would wake
a model twice a second for as long as the advisor was running, which is exactly the cost this
module exists to avoid.

**A stale answer is dropped.** A trigger is raised at a `context_version`, and by the time a
model has answered the desk may have moved on. `ChangeDetector.accept` is how the runtime asks
whether an answer is still about the desk in front of it, and `dropped` counts the ones that
were not.

It is pure: no clock, no camera, no socket, no `await`. `detect` takes two `SpatialContext`s and
returns a tuple. Nothing here decides what to *do* about a trigger — waking a model is
`apps/spatial_server/agent_runtime.py`'s job, and acting is a `SkillRequest` the gateway may
still refuse.

On the two kinds nothing derives: `TriggerKind.active_window_changed` is Stage 10's, and
`detect` never constructs it even when two contexts carry different `ScreenView`s, because this
desk has no screen reader and a trigger nobody can substantiate is worse than an absent one.
`operator_asked` is not a difference between two pictures of a desk — it is somebody speaking —
so it is built by `spoken_trigger` at the moment an utterance arrives, and `detect` never
produces it either.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from math import hypot

from pydantic import BaseModel, ConfigDict, Field

from core.agent.context import SpatialContext, ThingView

#: How far a thing must move before the desk calls it a move. Below this it is detector noise
#: and a hand resting against a part; a desk that woke a model for 2 mm would never be quiet.
MOVE_THRESHOLD_MM = 5.0

#: How sure the desk must be that a thing arrived or left. An advisor's 0.2 box flickering in
#: and out of a frame is not an event on a bench.
PRESENCE_CONFIDENCE = 0.3

#: A body is either seen or not, so the crossing is stated as one: 0.0 or 1.0 against 0.5.
BODY_THRESHOLD = 0.5

#: A region going unknown is only a hand entering it when there is a hand to enter it with.
HAND_THRESHOLD = 1.0

#: Drift the desk cannot be worked on through. `needs_recalibration` turning true crosses this
#: unconditionally, because the service that set it looked at more than this one number.
DRIFT_THRESHOLD = 0.5

#: One step at a time: a step ordinal moving forward at all is the event.
ORDINAL_THRESHOLD = 1.0


class TriggerKind(StrEnum):
    """The changes worth waking a model for, enumerated. Nothing else is one."""

    thing_appeared = "thing_appeared"
    thing_moved = "thing_moved"
    thing_lost = "thing_lost"
    hand_entered_region = "hand_entered_region"
    hand_left_region = "hand_left_region"
    operator_arrived = "operator_arrived"
    operator_left = "operator_left"
    #: A thing the current step's instruction names went missing. Derived from a loss, so it
    #: never fires for a tool nobody asked for.
    needed_tool_missing = "needed_tool_missing"
    desk_unusable = "desk_unusable"
    procedure_advanced = "procedure_advanced"
    #: Somebody spoke. Built by `spoken_trigger`, never by `detect` — an utterance is not a
    #: difference between two pictures of a desk.
    operator_asked = "operator_asked"
    #: Stage 10's. Named so that the runtime's published counts have a row for it before
    #: anything can emit it, and asserted unemitted by the suite.
    active_window_changed = "active_window_changed"


class Trigger(BaseModel):
    """One measured change: what crossed what, in which unit, at which context version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TriggerKind
    #: What changed — a thing id, a region id, `"operator"`, `"desk"` or `"procedure"`.
    subject: str = Field(min_length=1)
    #: The threshold this change crossed, authored as a constant above rather than chosen here.
    threshold: float = Field(ge=0.0)
    #: What was actually measured. Never inferred from the threshold.
    measured: float = Field(ge=0.0)
    #: `mm`, `confidence`, `hands`, `drift`, `steps`, `present`. Stated so a number cannot be
    #: compared with a number in another unit.
    units: str = Field(min_length=1)
    #: The version of the desk this was raised about. See `ChangeDetector.accept`.
    context_version: int = Field(ge=0)


def spoken_trigger(context: SpatialContext) -> Trigger:
    """The `operator_asked` trigger, raised at the context the desk was in when they spoke.

    Separate from `detect` because it is not a difference: the utterance itself is the event,
    and it is measured as one — one thing said, against a threshold of one.
    """
    return Trigger(
        kind=TriggerKind.operator_asked,
        subject="operator",
        threshold=1.0,
        measured=1.0,
        units="utterances",
        context_version=context.context_version,
    )


def _positions(things: Sequence[ThingView]) -> dict[str, tuple[float, float]]:
    return {thing.id: thing.position_mm for thing in things if thing.position_mm is not None}


def _by_id(things: Sequence[ThingView]) -> dict[str, ThingView]:
    return {thing.id: thing for thing in things}


def _names_in(instruction: str | None, label: str) -> bool:
    if not instruction or not label.strip():
        return False
    return label.strip().lower() in instruction.lower()


class ChangeDetector:
    """Compares two assembled contexts and says what changed. Holds counters, nothing else.

    The counters are the point: `suppressed_cycles` is how many comparisons decided nothing had
    happened, `suppressed` breaks the sub-threshold changes down by the kind they did not
    become, and `dropped` counts answers that arrived about a desk that had moved on.
    """

    def __init__(self) -> None:
        self._suppressed: Counter[TriggerKind] = Counter()
        self._suppressed_cycles = 0
        self._cycles = 0
        self._dropped = 0

    @property
    def suppressed(self) -> Mapping[TriggerKind, int]:
        """Per-kind counts of changes that were measured and fell short of their threshold."""
        return dict(self._suppressed)

    @property
    def suppressed_total(self) -> int:
        return sum(self._suppressed.values())

    @property
    def suppressed_cycles(self) -> int:
        """Comparisons that produced no trigger at all. The falsifiability of §18.6."""
        return self._suppressed_cycles

    @property
    def cycles(self) -> int:
        return self._cycles

    @property
    def dropped(self) -> int:
        """Answers refused because the desk had moved on since the trigger was raised."""
        return self._dropped

    def accept(self, trigger: Trigger, *, context_version: int) -> bool:
        """Whether an answer to `trigger` is still about the desk in front of us."""
        if trigger.context_version == context_version:
            return True
        self._dropped += 1
        return False

    def detect(self, previous: SpatialContext, current: SpatialContext) -> tuple[Trigger, ...]:
        """Everything measurably different between two pictures of one desk."""
        self._cycles += 1
        version = current.context_version
        found: list[Trigger] = []
        found.extend(self._things(previous, current, version))
        found.extend(self._operator(previous, current, version))
        found.extend(self._regions(previous, current, version))
        found.extend(self._desk(previous, current, version))
        found.extend(self._procedure(previous, current, version))
        if not found:
            self._suppressed_cycles += 1
        return tuple(found)

    def _things(
        self, previous: SpatialContext, current: SpatialContext, version: int
    ) -> Iterable[Trigger]:
        before = _by_id(previous.things)
        after = _by_id(current.things)
        instruction = None if current.procedure is None else current.procedure.step_instruction

        for thing_id, thing in after.items():
            if thing_id in before:
                continue
            if thing.confidence < PRESENCE_CONFIDENCE:
                self._suppressed[TriggerKind.thing_appeared] += 1
                continue
            yield Trigger(
                kind=TriggerKind.thing_appeared,
                subject=thing_id,
                threshold=PRESENCE_CONFIDENCE,
                measured=thing.confidence,
                units="confidence",
                context_version=version,
            )

        for thing_id, thing in before.items():
            if thing_id in after:
                continue
            if thing.confidence < PRESENCE_CONFIDENCE:
                self._suppressed[TriggerKind.thing_lost] += 1
                continue
            yield Trigger(
                kind=TriggerKind.thing_lost,
                subject=thing_id,
                threshold=PRESENCE_CONFIDENCE,
                measured=thing.confidence,
                units="confidence",
                context_version=version,
            )
            if _names_in(instruction, thing.label):
                # The step being worked on names this thing, so its absence is not merely a
                # loss — it is a loss of something the operator is about to need.
                yield Trigger(
                    kind=TriggerKind.needed_tool_missing,
                    subject=thing_id,
                    threshold=PRESENCE_CONFIDENCE,
                    measured=thing.confidence,
                    units="confidence",
                    context_version=version,
                )

        was = _positions(previous.things)
        now = _positions(current.things)
        for thing_id, position in now.items():
            origin = was.get(thing_id)
            if origin is None:
                continue
            distance = hypot(position[0] - origin[0], position[1] - origin[1])
            if distance <= 0.0:
                # Not a change at all. Counting this as a suppression would make an
                # untouched desk look like a desk full of movement nobody acted on.
                continue
            if distance < MOVE_THRESHOLD_MM:
                self._suppressed[TriggerKind.thing_moved] += 1
                continue
            yield Trigger(
                kind=TriggerKind.thing_moved,
                subject=thing_id,
                threshold=MOVE_THRESHOLD_MM,
                measured=distance,
                units="mm",
                context_version=version,
            )

    def _operator(
        self, previous: SpatialContext, current: SpatialContext, version: int
    ) -> Iterable[Trigger]:
        if previous.operator.present == current.operator.present:
            return
        kind = (
            TriggerKind.operator_arrived
            if current.operator.present
            else TriggerKind.operator_left
        )
        yield Trigger(
            kind=kind,
            subject="operator",
            threshold=BODY_THRESHOLD,
            measured=1.0 if current.operator.present else 0.0,
            units="present",
            context_version=version,
        )

    def _regions(
        self, previous: SpatialContext, current: SpatialContext, version: int
    ) -> Iterable[Trigger]:
        """A hand over a region is why Desk Sense froze it to `unknown`. See `core/desk_sense/`.

        The context does not carry a hand's position — a `HandState` is not in it — so what is
        compared is the desk's own answer to "can I see there", and the hand count is what says
        a hand is the reason. Without one, a region going unknown is a lighting change and this
        counts the suppression rather than inventing a hand.
        """
        before = set(previous.workspace.unknown_regions)
        after = set(current.workspace.unknown_regions)
        for region in sorted(after - before):
            if current.operator.hand_count < HAND_THRESHOLD:
                self._suppressed[TriggerKind.hand_entered_region] += 1
                continue
            yield Trigger(
                kind=TriggerKind.hand_entered_region,
                subject=region,
                threshold=HAND_THRESHOLD,
                measured=float(current.operator.hand_count),
                units="hands",
                context_version=version,
            )
        for region in sorted(before - after):
            if previous.operator.hand_count < HAND_THRESHOLD:
                self._suppressed[TriggerKind.hand_left_region] += 1
                continue
            yield Trigger(
                kind=TriggerKind.hand_left_region,
                subject=region,
                threshold=HAND_THRESHOLD,
                measured=float(previous.operator.hand_count),
                units="hands",
                context_version=version,
            )

    def _desk(
        self, previous: SpatialContext, current: SpatialContext, version: int
    ) -> Iterable[Trigger]:
        before = previous.workspace
        after = current.workspace
        newly_flagged = after.needs_recalibration and not before.needs_recalibration
        crossed = after.drift_score >= DRIFT_THRESHOLD > before.drift_score
        if newly_flagged or crossed:
            yield Trigger(
                kind=TriggerKind.desk_unusable,
                subject=after.desk_id or "desk",
                threshold=DRIFT_THRESHOLD,
                measured=after.drift_score,
                units="drift",
                context_version=version,
            )
        elif after.drift_score > before.drift_score:
            self._suppressed[TriggerKind.desk_unusable] += 1

    def _procedure(
        self, previous: SpatialContext, current: SpatialContext, version: int
    ) -> Iterable[Trigger]:
        before = None if previous.procedure is None else previous.procedure.step_ordinal
        after = None if current.procedure is None else current.procedure.step_ordinal
        if before is None or after is None or before == after:
            return
        if after < before:
            # Going back is a change, and it is not an advance. Naming it one would let a
            # `sop.go_back` wake the same reasoning that finishing a step does.
            self._suppressed[TriggerKind.procedure_advanced] += 1
            return
        yield Trigger(
            kind=TriggerKind.procedure_advanced,
            subject="procedure",
            threshold=ORDINAL_THRESHOLD,
            measured=float(after - before),
            units="steps",
            context_version=version,
        )


__all__ = [
    "BODY_THRESHOLD",
    "DRIFT_THRESHOLD",
    "HAND_THRESHOLD",
    "MOVE_THRESHOLD_MM",
    "ORDINAL_THRESHOLD",
    "PRESENCE_CONFIDENCE",
    "ChangeDetector",
    "Trigger",
    "TriggerKind",
    "spoken_trigger",
]
