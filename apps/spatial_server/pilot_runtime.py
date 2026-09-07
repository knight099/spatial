"""The one place a `PilotEvent` is written, and the one place a person becomes a pseudonym.

Stage 6A built the pilot's model, summary and sink and wired none of it: every number in
`PilotSummary` was computed from events a test constructed. This module is what makes the
numbers measurements — `core.verify.service.PilotSink` over `ServerContext.pilot_metrics`.

Five decisions are worth stating.

**It is the salt's only holder at the edge.** `core/verify/` hands over a principal id, because
it has no salt and must not have one; `pseudonym_for` is called here and nothing else in
`apps/` calls it. A telemetry file therefore cannot contain a name unless this module writes
one, which is a single place to check.

**Nothing is written unless the customer asked.** `pilot_sink(context)` is `None` unless
`pilot_telemetry_enabled` **and** `pilot_telemetry_salt` are both set, which is
`ServerContext.pilot_metrics`' own rule — this module adds no second condition and no default
salt.

**A pilot never influences a verdict.** Every method returns `None`, is called after the record
and the audit line are written, and takes no note: the only free text in verification is an
operator's, and it stays in the record.

**An operator resolution reports no outcome.** `summarise` counts every `PASS` it is given as a
machine pass, so `note_resolution` emits `uncertain_resolved` with the outcome left unset. What
they resolved *to* is in the production record, which is where a signature belongs.

**A suggestion is counted, never quoted.** `note_suggestion_made` and `note_suggestion_suppressed`
take a basis, an identifier and a rule — three enumerated-or-id strings that reach `PilotEvent.detail`
— and there is no parameter on either that could hold the sentence the desk said. All four suggestion
kinds now have a caller: `note_suggestion_accepted` and `note_suggestion_declined` are written by
`apps/spatial_server/proactive_accept.py`, which is the one thing in this repository that calls
`core.proactive.accept`, reached from a spoken turn. An acceptance is counted only once it has been
*spent* — a held one that lapsed is not an action — and a decline carries which of the three nos it
was, never the words.

**A dwell and a phrase are counted, never described.** `note_dwell_activated`,
`note_dwell_abandoned`, `note_fast_phrase_hit` and `note_fast_phrase_missed` take no target id, no
element id and no utterance — the four kinds Stage 6A declared and nothing emitted. Their callers
are `dwell_metrics.DwellMetrics` and `core.listen.router.PhraseSink` / `core.listen.repair`, each a
Protocol satisfied structurally, so neither package names a telemetry file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from core.config import settings
from core.telemetry.pilot import (
    UNATTRIBUTED,
    MetricsSink,
    PilotEvent,
    PilotEventKind,
    pseudonym_for,
)
from core.verify.defects import DefectSeverity, Disposition
from core.verify.models import Outcome, UncertainReason

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext


class PilotMetrics:
    """`core.verify.service.PilotSink` over a `MetricsSink`. Structural, not inherited."""

    def __init__(self, sink: MetricsSink, *, station_id: str, salt: bytes) -> None:
        self._sink = sink
        self._station_id = station_id
        # `pseudonym_for` refuses a short salt, so an under-16-byte salt fails here rather than
        # producing guessable pseudonyms for a whole pilot.
        self._salt = salt

    def _who(self, principal_id: str) -> str:
        """A pseudonym, or `UNATTRIBUTED` for something the station did on its own."""
        return UNATTRIBUTED if not principal_id else pseudonym_for(principal_id, self._salt)

    def _append(
        self,
        kind: PilotEventKind,
        principal_id: str,
        at_s: float,
        *,
        step_id: str | None = None,
        outcome: Outcome | None = None,
        uncertain_reason: UncertainReason | None = None,
        defect_severity: DefectSeverity | None = None,
        defect_disposition: Disposition | None = None,
        duration_ms: float | None = None,
        detail: Mapping[str, float | int | str] | None = None,
    ) -> None:
        """Every field spelled out, so this module cannot pass one `PilotEvent` forbids."""
        self._sink.append(
            PilotEvent(
                kind=kind,
                station_id=self._station_id,
                operator_pseudonym=self._who(principal_id),
                at_s=at_s,
                step_id=step_id,
                outcome=outcome,
                uncertain_reason=uncertain_reason,
                defect_severity=defect_severity,
                defect_disposition=defect_disposition,
                duration_ms=duration_ms,
                detail={} if detail is None else detail,
            )
        )

    def note_unit_started(self, principal_id: str, at_s: float) -> None:
        self._append(PilotEventKind.unit_started, principal_id, at_s)

    def note_unit_sealed(self, principal_id: str, at_s: float) -> None:
        self._append(PilotEventKind.unit_sealed, principal_id, at_s)

    def note_verdict(
        self,
        step_id: str,
        outcome: Outcome,
        reason: UncertainReason | None,
        principal_id: str,
        at_s: float,
    ) -> None:
        self._append(
            PilotEventKind.verdict_recorded,
            principal_id,
            at_s,
            step_id=step_id,
            outcome=outcome,
            uncertain_reason=reason,
        )

    def note_resolution(self, step_id: str, principal_id: str, at_s: float) -> None:
        self._append(PilotEventKind.uncertain_resolved, principal_id, at_s, step_id=step_id)

    def note_defect_raised(
        self, step_id: str, severity: DefectSeverity, principal_id: str, at_s: float
    ) -> None:
        self._append(
            PilotEventKind.defect_raised,
            principal_id,
            at_s,
            step_id=step_id,
            defect_severity=severity,
        )

    def note_defect_disposed(
        self, step_id: str, disposition: Disposition, principal_id: str, at_s: float
    ) -> None:
        self._append(
            PilotEventKind.defect_disposed,
            principal_id,
            at_s,
            step_id=step_id,
            defect_disposition=disposition,
        )

    def note_step_completed(self, step_id: str, duration_ms: float, at_s: float) -> None:
        """Time per step — spec §13.1's third number, and the station's own observation.

        Unattributed: a step boundary is noticed by the perception loop rather than performed
        by a signed-in person, and inventing a pseudonym for it would inflate whoever happened
        to be logged in.
        """
        self._append(
            PilotEventKind.step_completed,
            "",
            at_s,
            step_id=step_id,
            duration_ms=duration_ms,
        )

    def note_advance_blocked(self, step_id: str, at_s: float) -> None:
        """The desk holding the procedure. Also unattributed, for the same reason."""
        self._append(PilotEventKind.advance_blocked, "", at_s, step_id=step_id)

    def note_login(self, principal_id: str, at_s: float) -> None:
        """Somebody signed in at the bench — the one attributed event outside verification.

        Spec §13.1 asks how many people used the desk, which is a count of pseudonyms rather
        than of events, so this is the kind that makes `PilotSummary.logins` divisible by the
        operators behind it. A *failed* attempt is not a login and is not counted here: it is
        already in the audit log, where a repeated one is a security question rather than a
        pilot number.
        """
        self._append(PilotEventKind.session_login, principal_id, at_s)

    def note_surface_dropped(self, at_s: float) -> None:
        """The projector surface went away. Spec §13.1's uptime, and the desk's own event."""
        self._append(PilotEventKind.surface_disconnected, "", at_s)

    def note_surface_restored(self, at_s: float) -> None:
        """A surface came back after one had ended — not the first one of the shift.

        Counted apart from the drop rather than derived from it: a drop nobody came back from
        is the interesting one, and a pilot that reported only reconnections would hide it.
        """
        self._append(PilotEventKind.surface_reconnected, "", at_s)

    def note_safe_mode_entered(self, at_s: float) -> None:
        """This desk went read-only. `core.editions.licence.SafeModeSink`, structurally.

        No reason: that is free text naming a path, a licence id or a customer, and it is
        already in the audit log. Entries only — a count of departures without their durations
        would make a desk that recovered instantly read the same as one that recovered at the
        end of the shift.
        """
        self._append(PilotEventKind.safe_mode_entered, "", at_s)

    def note_suggestion_made(self, basis: str, subject_id: str, at_s: float) -> None:
        """The desk said something nobody asked for. Unattributed, and text-free.

        `basis` and `subject_id` are the two things a pilot can act on: which observer fired, and
        which cell or object it fired about. **The suggestion's own sentence is not passed**, and
        there is no parameter here that could carry it — that is the no-new-field rule doing its
        job, because a telemetry file that could hold an utterance holds what somebody was told
        about their own work.

        Both arrive as plain `str`s rather than as a `SuggestionBasis`: `core.proactive` is excluded
        from the industrial artefact and this module ships in every edition, so it may not name that
        enum even in an annotation.
        """
        self._append(
            PilotEventKind.suggestion_made,
            "",
            at_s,
            detail={"basis": basis, "subject_id": subject_id},
        )

    def note_suggestion_suppressed(self, basis: str, rule: str, at_s: float) -> None:
        """Something the desk decided not to say, with the rule that refused it.

        Counted so that "the desk is quiet" is falsifiable: an absence of `suggestion_made` lines is
        equally consistent with a working interruption budget and with an observer that never fired,
        and only this kind tells the two apart. `rule` is an enumerated name — a
        `SuppressionReason`'s value or the runtime's own `outstanding_full` — never a sentence.
        """
        self._append(
            PilotEventKind.suggestion_suppressed,
            "",
            at_s,
            detail={"basis": basis, "rule": rule},
        )

    def note_suggestion_accepted(self, basis: str, subject_id: str, at_s: float) -> None:
        """Somebody said "go ahead" and the desk acted on it. The numerator of §21 item 5.

        Written only once the acceptance has been *spent* — after the hold window, after the
        gateway was asked — so a suggestion an operator accepted and then let lapse is not counted
        as one the desk acted on. Unattributed like every other suggestion line: which observer
        earns its keep is the pilot's question, and who agreed with it is not.
        """
        self._append(
            PilotEventKind.suggestion_accepted,
            "",
            at_s,
            detail={"basis": basis, "subject_id": subject_id},
        )

    def note_suggestion_declined(self, basis: str, reason: str, at_s: float) -> None:
        """Somebody said no, and which no it was.

        `reason` is a `DeclineReason`'s value, arriving as a plain `str` for the same reason
        `basis` does. The three are kept apart rather than added up because they say different
        things about the same observer: "not now" is a timing complaint, and "never again" is a
        station telling us the observer should not have been written.
        """
        self._append(
            PilotEventKind.suggestion_declined,
            "",
            at_s,
            detail={"basis": basis, "reason": reason},
        )

    def note_dwell_activated(self, at_s: float) -> None:
        """A dwell ring filled and selected something. Unattributed, and text-free.

        No target id: an element id on a projected panel is composed by whoever owns the
        workspace and can carry a document's name, so this kind carries the fact and nothing
        else. Counted against `dwell_abandoned` rather than on its own — the interesting number
        is the ratio, because a desk that fires often and a desk that is fought with both
        produce activations.
        """
        self._append(PilotEventKind.dwell_activated, "", at_s)

    def note_dwell_abandoned(self, progress: float, at_s: float) -> None:
        """A charge that never fired, with the fraction of the wait it got through.

        `progress` is `core.interaction.dwell.DwellState.progress` as last observed — a measured
        fraction between zero and one, and the one number that says whether the dwell duration is
        slightly long or entirely wrong. Not `duration_ms`: the caller does not hold the dwell
        duration, and multiplying by the setting would report milliseconds nobody measured.
        """
        self._append(
            PilotEventKind.dwell_abandoned, "", at_s, detail={"progress": round(progress, 3)}
        )

    def note_fast_phrase_hit(self, at_s: float) -> None:
        """The phrase table answered, so no model was needed. `core.listen.router.PhraseSink`.

        The utterance is not passed and there is no parameter here that could hold it: what
        somebody said to their desk is not a pilot number, and the phrase table's own name for
        the match would identify the utterance just as well.
        """
        self._append(PilotEventKind.fast_phrase_hit, "", at_s)

    def note_fast_phrase_missed(self, at_s: float) -> None:
        """Nothing in the table matched, so the turn cost a model call.

        Counted apart from the hit for the reason the dwell pair is: spec §13.1 asks what
        fraction of spoken turns the desk answered on its own, and that is a ratio.
        """
        self._append(PilotEventKind.fast_phrase_missed, "", at_s)

    def note_recalibration(self, at_s: float) -> None:
        """One calibration *attempt*, which is what "triggered" means.

        A failed attempt cost the shift the same minutes a successful one did, and `PilotEvent`
        has no field for an outcome here — so counting attempts is the number this kind can
        honestly carry. Unattributed: neither calibration route carries a session.
        """
        self._append(PilotEventKind.recalibration_triggered, "", at_s)


def pilot_sink(context: ServerContext) -> PilotMetrics | None:
    """The sink, or `None` on the desk every test in this repository runs as.

    Built per call rather than cached: it holds three immutable values and no handle, and
    `ServerContext` is at its size limit.
    """
    metrics = context.pilot_metrics
    salt = settings.pilot_telemetry_salt
    if metrics is None or salt is None:
        return None
    return PilotMetrics(
        metrics,
        station_id=settings.verify_station_id,
        salt=salt.get_secret_value().encode("utf-8"),
    )


__all__ = ["PilotMetrics", "pilot_sink"]
