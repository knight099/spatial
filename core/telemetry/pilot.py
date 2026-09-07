"""What the pilot measures, and what it is structurally unable to take with it.

Spec §13.1: the pilot's success is measured by the people using it — automatic-verification
rate, operator-resolution rate, time per unit, defects caught, uptime including recalibration.
Those are numbers, and this module is the only place they are collected.

**Nothing here can carry a recording or a name.** Not "does not by default" — cannot: every
field is a scalar or an enum, `detail` accepts `float | int | str` and nothing else, and the only
identifier is a `pseudonym_for` digest whose salt lives with the customer rather than in this
repository. `tests/test_stage6a_telemetry.py` reads the annotations to assert it, because a
telemetry file that turned out to contain a frame of somebody's hands is not a bug you can fix
after it has been exported.

Two counts are deliberately kept apart. A machine `PASS` and an operator resolution both let a
unit continue, and a summary that added them would report a station as more automatic than it
is — which is the one number the pilot exists to establish. `PilotSummary` counts them
separately and never derives one from the other.

Telemetry is off unless the customer turns it on (`Settings.pilot_telemetry_enabled`), and the
sink appends: there is no `delete`, `prune` or rewrite path here, for the same reason
`EvidenceStore` has none.

The one store in this repository that *does* declare `delete` is `core.agent.memory.MemoryBackend`,
because a memory is about a person rather than about a unit. Those two rules must never meet in one
file, which is §21 item 6; `tests/test_retention_boundary.py` holds the four assertions that say
they cannot, and `core/agent/memory.py`'s docstring states the answer.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from core.telemetry.latency import LatencyRecorder
from core.verify.defects import DefectSeverity, Disposition
from core.verify.models import Outcome, UncertainReason

#: A pseudonym is twelve hex characters of an HMAC. Long enough not to collide across a pilot's
#: handful of operators, short enough to be obviously not a name.
PSEUDONYM_CHARS = 12
PSEUDONYM_PATTERN = re.compile(rf"^[0-9a-f]{{{PSEUDONYM_CHARS}}}$")

#: The salt is the customer's, and a short one would make the pseudonyms guessable from a list
#: of employee ids — which is the whole point of having one.
MIN_SALT_BYTES = 16

#: The pseudonym recorded for an event nobody was signed in for. A station's own actions are not
#: a person's, and inventing a pseudonym for them would inflate one operator's numbers.
UNATTRIBUTED = "0" * PSEUDONYM_CHARS


class PilotEventKind(StrEnum):
    """Every event a pilot records. Each one is a number the report needs, not a log line."""

    unit_started = "unit_started"
    #: A unit that was *finished*: one sealed record. Counted apart from `unit_started`, and a
    #: kind of its own rather than a flag on the start, because the sink appends — the line
    #: saying a unit began is written before anyone knows whether it will be sealed, and a
    #: stream cannot go back and amend it.
    unit_sealed = "unit_sealed"
    step_completed = "step_completed"
    verdict_recorded = "verdict_recorded"
    uncertain_resolved = "uncertain_resolved"
    advance_blocked = "advance_blocked"
    recalibration_triggered = "recalibration_triggered"
    surface_disconnected = "surface_disconnected"
    surface_reconnected = "surface_reconnected"
    safe_mode_entered = "safe_mode_entered"
    session_login = "session_login"
    dwell_activated = "dwell_activated"
    dwell_abandoned = "dwell_abandoned"
    fast_phrase_hit = "fast_phrase_hit"
    fast_phrase_missed = "fast_phrase_missed"
    defect_raised = "defect_raised"
    defect_disposed = "defect_disposed"
    #: The four kinds that would answer §21 item 5 — what a proactive suggestion costs an operator.
    #: They are counted rather than described: the suggestion's basis fits `detail` as an enumerated
    #: value and the id of the thing observed, and **its text never leaves the desk**. That is the
    #: no-new-field rule doing its job rather than an omission; a telemetry file that could hold an
    #: utterance is a telemetry file that holds what somebody was told about their own work.
    #:
    #: The number worth reading is not `suggestion_made` — it is `suggestion_accepted` over
    #: `suggestion_made`. A desk that suggested four hundred times and was taken up twice was worse
    #: than silence, and only the ratio says so.
    suggestion_made = "suggestion_made"
    suggestion_accepted = "suggestion_accepted"
    suggestion_declined = "suggestion_declined"
    #: Something the desk decided *not* to say, with the rule that refused it in `detail`. Counted
    #: so that "the desk is quiet" is falsifiable: an absence of `suggestion_made` lines is equally
    #: consistent with a working budget and with an observer that never fired.
    suggestion_suppressed = "suggestion_suppressed"



class PilotEvent(BaseModel):
    """One measured thing. Scalars and enums only — see the module docstring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: PilotEventKind
    station_id: str
    operator_pseudonym: str
    at_s: float
    step_id: str | None = None
    outcome: Outcome | None = None
    #: Present exactly when `outcome` is `UNCERTAIN`. The summary breaks the rate down by this,
    #: and "12 % uncertain" with no reason is a number nobody can act on.
    uncertain_reason: UncertainReason | None = None
    defect_severity: DefectSeverity | None = None
    defect_disposition: Disposition | None = None
    duration_ms: float | None = None
    detail: Mapping[str, float | int | str] = {}

    @model_validator(mode="after")
    def _coherent(self) -> PilotEvent:
        if not PSEUDONYM_PATTERN.match(self.operator_pseudonym):
            raise ValueError(
                f"{self.operator_pseudonym!r} is not a pseudonym: use `pseudonym_for` or "
                "`UNATTRIBUTED`. A telemetry file must not be able to hold a name."
            )
        if (self.outcome is Outcome.UNCERTAIN) != (self.uncertain_reason is not None):
            raise ValueError(
                "an UNCERTAIN outcome carries a reason and nothing else does: "
                f"{self.outcome} with {self.uncertain_reason}"
            )
        if self.duration_ms is not None and self.duration_ms < 0.0:
            raise ValueError(f"a duration of {self.duration_ms} ms was not measured")
        return self


class PilotSummary(BaseModel):
    """The report's numbers. Rates are 0.0 over an empty pilot, never an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: int
    units_started: int
    units_completed: int
    steps_completed: int
    median_step_s: float
    p95_step_s: float
    outcomes: Mapping[Outcome, int]
    machine_pass: int
    operator_resolved: int
    machine_pass_rate: float
    operator_resolution_rate: float
    uncertain_by_reason: Mapping[UncertainReason, int]
    recalibrations: int
    advances_blocked: int
    safe_mode_entries: int
    surface_disconnects: int
    surface_reconnects: int
    dwell_activation_rate: float
    fast_phrase_hit_rate: float
    defects_by_severity: Mapping[DefectSeverity, int]
    defects_by_disposition: Mapping[Disposition, int]
    logins: int


def pseudonym_for(principal_id: str, salt: bytes) -> str:
    """A stable, per-pilot pseudonym for one person. Not reversible, not portable.

    Same salt, same person, same value — so a pilot can say "operator 4f2a took twice as long on
    step 7". A different salt gives a different value, so two sites' exports cannot be joined to
    follow somebody between them.
    """
    if len(salt) < MIN_SALT_BYTES:
        raise ValueError(
            f"a telemetry salt must be at least {MIN_SALT_BYTES} bytes; a short one makes every "
            "pseudonym guessable from a staff list"
        )
    if not principal_id:
        raise ValueError("there is no pseudonym for nobody; use UNATTRIBUTED")
    digest = hmac.new(salt, principal_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest[:PSEUDONYM_CHARS]


def _rate(hits: int, total: int) -> float:
    """A rate over nothing is 0.0. An empty pilot has no rates, not a division error."""
    return 0.0 if total == 0 else hits / total


def summarise(events: Sequence[PilotEvent]) -> PilotSummary:
    """Every number the pilot report needs, from the events alone. Pure."""
    kinds: dict[PilotEventKind, int] = {kind: 0 for kind in PilotEventKind}
    outcomes: dict[Outcome, int] = {outcome: 0 for outcome in Outcome}
    # Every reason is a key even at zero: a breakdown that omitted the reasons that did not
    # happen would read as though they were never possible.
    reasons: dict[UncertainReason, int] = {reason: 0 for reason in UncertainReason}
    severities: dict[DefectSeverity, int] = {item: 0 for item in DefectSeverity}
    dispositions: dict[Disposition, int] = {item: 0 for item in Disposition}
    durations = LatencyRecorder()  # the one percentile in this codebase

    for event in events:
        kinds[event.kind] += 1
        if event.outcome is not None:
            outcomes[event.outcome] += 1
        if event.uncertain_reason is not None:
            reasons[event.uncertain_reason] += 1
        if event.defect_severity is not None:
            severities[event.defect_severity] += 1
        if event.defect_disposition is not None:
            dispositions[event.defect_disposition] += 1
        if event.kind is PilotEventKind.step_completed and event.duration_ms is not None:
            durations.record("step", event.duration_ms)

    steps = durations.samples("step")
    # A machine `PASS` and an operator resolution are counted apart and neither is derived from
    # the other: how often the desk deferred to a person is the pilot's central question.
    machine_pass = outcomes[Outcome.PASS]
    operator_resolved = kinds[PilotEventKind.uncertain_resolved]
    judged = machine_pass + outcomes[Outcome.FAIL] + outcomes[Outcome.UNCERTAIN]
    dwell_attempts = kinds[PilotEventKind.dwell_activated] + kinds[PilotEventKind.dwell_abandoned]
    phrases = kinds[PilotEventKind.fast_phrase_hit] + kinds[PilotEventKind.fast_phrase_missed]
    return PilotSummary(
        events=len(events),
        units_started=kinds[PilotEventKind.unit_started],
        # Started and finished are two counts over two kinds. A unit carried off the bench
        # unfinished stays in the first and never enters the second.
        units_completed=kinds[PilotEventKind.unit_sealed],
        steps_completed=kinds[PilotEventKind.step_completed],
        median_step_s=(durations.percentile("step", 50.0) / 1000.0 if steps else 0.0),
        p95_step_s=(durations.percentile("step", 95.0) / 1000.0 if steps else 0.0),
        outcomes=outcomes,
        machine_pass=machine_pass,
        operator_resolved=operator_resolved,
        machine_pass_rate=_rate(machine_pass, judged),
        operator_resolution_rate=_rate(operator_resolved, judged),
        uncertain_by_reason=reasons,
        recalibrations=kinds[PilotEventKind.recalibration_triggered],
        advances_blocked=kinds[PilotEventKind.advance_blocked],
        safe_mode_entries=kinds[PilotEventKind.safe_mode_entered],
        surface_disconnects=kinds[PilotEventKind.surface_disconnected],
        surface_reconnects=kinds[PilotEventKind.surface_reconnected],
        dwell_activation_rate=_rate(kinds[PilotEventKind.dwell_activated], dwell_attempts),
        fast_phrase_hit_rate=_rate(kinds[PilotEventKind.fast_phrase_hit], phrases),
        defects_by_severity=severities,
        defects_by_disposition=dispositions,
        logins=kinds[PilotEventKind.session_login],
    )


class MetricsSink:
    """Append-only JSONL, one event per line. No delete, no prune, no rewrite.

    Retention is an operations decision made outside `core/`, the same rule `EvidenceStore`
    follows. A pilot that could quietly drop its worst shift would not be a measurement.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def append(self, event: PilotEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def extend(self, events: Iterable[PilotEvent]) -> None:
        for event in events:
            self.append(event)

    def read_all(self) -> list[PilotEvent]:
        if not self._path.exists():
            return []
        return [
            PilotEvent.model_validate_json(line)
            for line in self._path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def summarise(self) -> PilotSummary:
        return summarise(self.read_all())


__all__ = [
    "MIN_SALT_BYTES",
    "PSEUDONYM_CHARS",
    "PSEUDONYM_PATTERN",
    "UNATTRIBUTED",
    "MetricsSink",
    "PilotEvent",
    "PilotEventKind",
    "PilotSummary",
    "pseudonym_for",
    "summarise",
]
