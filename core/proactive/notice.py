"""Noticing, from what the desk already knows.

Six observers, one per `SuggestionBasis`, and **no new sensor and no new detector**. If an
observer wants one, it is the wrong observer: the whole point of putting this stage last is that
the desk already holds everything it could reasonably notice. The timeline records transitions,
Desk Sense records which patches of desk are free, verification records verdicts, Stage 11 records
links, guidance records where the procedure is, and the marker detector records which parts it
could not find. An observer reads one of those and says whether there is a sentence in it.

Every observer takes **views** rather than the owning services — plain frozen models carrying an
id, a rectangle and one discriminating field. `core/agent/context.py` set this precedent for the
same two reasons, and both apply harder here. The first is the edition boundary: this package is
not in the industrial artefact, and importing `core.verify` or `core.fusion` from it would drag
the arrow the wrong way. The second is the Stage 5.5 → 6A gate: a package that cannot *name* an
`Outcome` cannot produce one, so which outcomes deserve a sentence is decided at the runtime seam
beside `core.verify` and arrives here as `unresolved: bool`. That is not squeamishness about a
type — it is why `tests/test_stage12_architecture.py` can assert the words are absent.

Every observer reads and never writes. No `append`, no `mutate`, no `set_scene`, no store write
anywhere in this module, asserted by `ast` — an observer that wrote to the timeline it reads would
be noticing its own noticing, and a verifier judges that same timeline.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from core.proactive.models import (
    Suggestion,
    SuggestionBasis,
    SuggestionBuilder,
)
from core.surface.scene import RectMM
from core.world.timeline import EventKind, TimelineEvent

#: How far back an observer looks. Thirty seconds, and deliberately far shorter than the
#: `Timeline`'s own age bound: a suggestion about something that happened four minutes ago is a
#: suggestion about something the operator has already dealt with.
RECENT_S = 30.0


class ObservedCell(BaseModel):
    """A patch of desk, as Desk Sense sees it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    bounds: RectMM
    occupied: bool
    #: `Occupancy.unknown` arriving as a field of its own rather than collapsing into `occupied`.
    #: "We cannot see there" is an observation about the camera, and the desk does not interrupt
    #: somebody over one.
    unknown: bool


class ObservedVerdict(BaseModel):
    """A verdict the record already holds, reduced to the one thing this package may know.

    There is no outcome here, and that absence is the Stage 5.5 → 6A gate arriving at the last
    package in the platform. Whether an outcome is worth a sentence is decided next to
    `core.verify`, by a caller that may name one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    bounds: RectMM | None = None
    #: Whether a person still has to do something about it.
    unresolved: bool


class ObservedLink(BaseModel):
    """A Stage 11 link, reduced to its id, its confidence and whether a person confirmed it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    bounds: RectMM | None = None
    confirmed: bool


class ObservedProcedure(BaseModel):
    """Where the loaded procedure is, read from the host and never held here."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    ordinal: int
    total: int
    #: Whether the desk is waiting on the operator rather than on itself.
    awaiting_operator: bool


class ObservedPart(BaseModel):
    """A part of the current step, and whether the marker detector found it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    bounds: RectMM | None = None
    localised: bool
    #: The `UnlocalisedReason`'s *value*, carried as a plain id-shaped string. An absence without a
    #: reason is not noticed at all: "we do not know where it is and we do not know why" is not
    #: something to interrupt anybody with.
    unlocalised_reason: str | None = None


def notice_lost_objects(
    events: Sequence[TimelineEvent],
    *,
    builder: SuggestionBuilder,
    now_s: float,
    within_s: float = RECENT_S,
) -> tuple[Suggestion, ...]:
    """Something left the desk recently and has not come back.

    The near-miss this must not fire on is the common case: an object lifted and put down again
    produces `object_lost` then `object_appeared`, and interrupting somebody every time they pick
    a part up would end the experiment on the first shift.
    """
    recent = [event for event in events if event.at_s >= now_s - within_s]
    returned = {
        event.object_id
        for event in recent
        if event.kind in {EventKind.object_appeared, EventKind.object_moved}
    }
    lost = {
        event.object_id: event
        for event in recent
        if event.kind is EventKind.object_lost and event.object_id not in returned
    }
    observed = {identifier for identifier in lost if identifier is not None}
    return tuple(
        suggestion
        for identifier in sorted(observed)
        if (
            suggestion := builder.build(
                basis=SuggestionBasis.timeline_event,
                basis_detail=identifier,
                observed=observed,
                now_s=now_s,
            )
        )
        is not None
    )


def notice_occupied_cells(
    cells: Sequence[ObservedCell],
    *,
    builder: SuggestionBuilder,
    now_s: float,
) -> tuple[Suggestion, ...]:
    """A patch of desk the panel wanted is now covered.

    `unknown` is not `occupied`, and the near-miss test is exactly that pair: a cell the camera
    cannot see is not a cell with something on it, and `Occupancy.unknown` exists so that
    distinction survives all the way out here.
    """
    covered = {cell.id for cell in cells if cell.occupied and not cell.unknown}
    return tuple(
        suggestion
        for identifier in sorted(covered)
        if (
            suggestion := builder.build(
                basis=SuggestionBasis.occupancy_change,
                basis_detail=identifier,
                observed=covered,
                now_s=now_s,
            )
        )
        is not None
    )


def notice_unresolved_verdicts(
    verdicts: Sequence[ObservedVerdict],
    *,
    builder: SuggestionBuilder,
    now_s: float,
) -> tuple[Suggestion, ...]:
    """A step's verdict still needs a person. The near-miss is one that does not."""
    waiting = {verdict.step_id for verdict in verdicts if verdict.unresolved}
    return tuple(
        suggestion
        for identifier in sorted(waiting)
        if (
            suggestion := builder.build(
                basis=SuggestionBasis.recorded_verdict,
                basis_detail=identifier,
                observed=waiting,
                now_s=now_s,
            )
        )
        is not None
    )


def notice_confirmed_links(
    links: Sequence[ObservedLink],
    *,
    builder: SuggestionBuilder,
    now_s: float,
) -> tuple[Suggestion, ...]:
    """Only a link a person confirmed.

    The near-miss is the only kind of link this repository can actually produce: a
    `temporal_coincidence` claim at 0.3 confidence. Interrupting somebody over a 0.3 guess about
    two things being the same thing is how an assistant loses a bench, so the gate is the
    operator's own confirmation and not a threshold — `BASIS_CEILING` bands are non-overlapping
    precisely so this can be a question about *why* rather than about a number.
    """
    confirmed = {link.id for link in links if link.confirmed}
    return tuple(
        suggestion
        for identifier in sorted(confirmed)
        if (
            suggestion := builder.build(
                basis=SuggestionBasis.confirmed_link,
                basis_detail=identifier,
                observed=confirmed,
                now_s=now_s,
            )
        )
        is not None
    )


def notice_procedure_position(
    procedure: ObservedProcedure | None,
    *,
    builder: SuggestionBuilder,
    now_s: float,
) -> tuple[Suggestion, ...]:
    """The desk is waiting on the operator, not on itself.

    The near-miss is a step in progress: the desk having reached step four of nine is not news,
    and a suggestion on every ordinal change would be a suggestion at every step.
    """
    if procedure is None or not procedure.awaiting_operator:
        return ()
    suggestion = builder.build(
        basis=SuggestionBasis.procedure_position,
        basis_detail=procedure.step_id,
        observed={procedure.step_id},
        now_s=now_s,
    )
    return () if suggestion is None else (suggestion,)


def notice_unlocalised_parts(
    parts: Sequence[ObservedPart],
    *,
    builder: SuggestionBuilder,
    now_s: float,
) -> tuple[Suggestion, ...]:
    """A part of this step that the detector could not find, *and* knows why it could not.

    Two near-misses, and both matter. A localised part is not news. And a part unlocalised with no
    reason attached is the desk saying "something is wrong somewhere" — which is the shape of
    suggestion that trains an operator to stop reading them.
    """
    missing = {
        part.id
        for part in parts
        if not part.localised and part.unlocalised_reason is not None
    }
    return tuple(
        suggestion
        for identifier in sorted(missing)
        if (
            suggestion := builder.build(
                basis=SuggestionBasis.unlocalised_part,
                basis_detail=identifier,
                observed=missing,
                now_s=now_s,
            )
        )
        is not None
    )


def bounds_of(
    suggestion: Suggestion,
    *,
    cells: Sequence[ObservedCell] = (),
    verdicts: Sequence[ObservedVerdict] = (),
    links: Sequence[ObservedLink] = (),
    parts: Sequence[ObservedPart] = (),
) -> RectMM | None:
    """The rectangle a suggestion's presentation should point at, if there is one.

    `None` is a real answer and not a failure: a lost object has no current rectangle by
    definition, and neither does a procedure ordinal. `present.py` says the line anyway and marks
    the absence with a reason, because a desk that only speaks about things it can point at is
    silent about exactly the things that went missing.
    """
    detail = suggestion.basis_detail
    if suggestion.basis is SuggestionBasis.occupancy_change:
        return next((cell.bounds for cell in cells if cell.id == detail), None)
    if suggestion.basis is SuggestionBasis.recorded_verdict:
        return next((verdict.bounds for verdict in verdicts if verdict.step_id == detail), None)
    if suggestion.basis is SuggestionBasis.confirmed_link:
        return next((link.bounds for link in links if link.id == detail), None)
    if suggestion.basis is SuggestionBasis.unlocalised_part:
        return next((part.bounds for part in parts if part.id == detail), None)
    return None


__all__ = [
    "RECENT_S",
    "ObservedCell",
    "ObservedLink",
    "ObservedPart",
    "ObservedProcedure",
    "ObservedVerdict",
    "bounds_of",
    "notice_confirmed_links",
    "notice_lost_objects",
    "notice_occupied_cells",
    "notice_procedure_position",
    "notice_unlocalised_parts",
    "notice_unresolved_verdicts",
]
