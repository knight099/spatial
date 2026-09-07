"""The one thing that turns an observation into a record entry, and the one path a person
may sign.

Everything below the service is deliberately incapable of the two things that matter here: a
verifier cannot sign as a person (it returns an `ObservationResult`, which has nowhere to put
a decider), and a record cannot be edited (it appends, then seals). This module is where
those two facts are joined, so the interesting decisions are all about authority and order.

- **Only a person's own act mints an `OperatorDecider` verdict.** `resolve` and `withdraw` are
  the only two, and this module is the only place outside `base.py` that constructs a `Verdict`
  at all — Task 11 asserts that by parsing the source. A person resolving a machine judgement
  inherits that judgement's calibration numbers and its evidence hash, because what they are
  signing is *that observation* — not a fresh one they did not make.
- **An operator may resolve an `UNCERTAIN`; only an approver may sign off a step that has ever
  failed.** The rule is asked of the step's whole history, not of the latest verdict, because
  the latest verdict alone is launderable: fail, re-check into an `UNCERTAIN`, resolve it as an
  operator, and a failure has been overturned by someone who may not overturn one. Both paths
  ask `core.do.tokens.capabilities_for`, which is where `GuidanceController` asks the same
  question, so who may approve is decided in exactly one place.
- **A signature cannot be unsigned, and a failure cannot be withdrawn.** `withdraw` is the
  reversal of `verify.check`, and it supersedes rather than deletes — a record has no delete,
  and an audit trail whose undo erases what happened is not one. It refuses a verdict a person
  signed and it refuses a `FAIL`, which would otherwise be the same laundering path by a
  shorter route.
- **There is nothing to resolve about a `PASS`.** A second signature on a passing step is a
  person confirming something they were not asked about, and it would be indistinguishable in
  the record from a resolution that mattered.
- **A missing seal secret is a refusal, not a crash.** `check` works on an uncommissioned
  desk; `seal_unit` refuses and says why — the same shape as the gateway answering `503`
  without `SPATIAL_DO_TOKEN_SECRET`. A hard failure at construction would break every dev run
  on a desk that has not been given a key yet.
- **A `FAIL` prompts a defect; it never creates one.** `check` writes no defect, and nothing
  here derives one from an outcome. A defect per failed check would fill the log with
  re-checks and calibration drift, and the only defect log worth having is the one an operator
  chose to write. Which disposition needs an approver is decided here rather than in
  `defects.py`, beside every other question about authority: `scrap` and `use_as_is` end the
  unit's story, and `rework` and `quarantine` do not.
- **A step nobody could observe gets no entry.** `check` needs a `VerificationContext`, which
  needs a camera frame. Without one there is no calibration id and no p95 error to name, and
  writing `0.0 mm` there would be the exact shape this stage exists to prevent — the value
  you would see if nothing were measured, sitting inside the passing range. So the desk
  refuses to advance and the record keeps a gap, which `seal_unit` then refuses to sign.

Time arrives as `now_s` on every method that changes anything, like everything in `core/do/`.
`check` reads it from the context, so a verdict cannot be stamped at a different moment than
the frame it judged.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Protocol

from core.do.session import Session
from core.do.tokens import EVERY_CAPABILITY, Capability, capabilities_for
from core.do.untrusted import UntrustedSource, UntrustedText
from core.guidance.models import (
    PartId,
    PartState,
    Procedure,
    ProcedureStep,
    StepId,
)
from core.verify.base import VerificationContext
from core.verify.defects import (
    APPROVER_DISPOSITIONS,
    Defect,
    DefectCodeBook,
    DefectNotFound,
    DefectSeverity,
    Disposition,
)
from core.verify.identity import (
    SerialRefused,
    SerialSource,
    UnitIdentity,
    validate_serial,
)
from core.verify.models import OperatorDecider, Outcome, UncertainReason, Verdict
from core.verify.persistence import ProductionRecordStore
from core.verify.record import ProductionRecord, RecordEntry, seal
from core.verify.registry import verifier_for

NO_UNIT = "No unit has been started at this station, so there is nothing to record against."
NO_SEAL_SECRET = (
    "This desk has no record seal secret, so a record cannot be signed. "
    "Set SPATIAL_VERIFY_SEAL_SECRET; there is no default, because a shipped key would sign "
    "every station's records identically."
)
SERIAL_DISAGREES = (
    "The serial given ({serial}) is not the serial identified ({identified}), so it is unclear "
    "which unit this record is for. Rescan rather than recording against either."
)
NO_CODEBOOK = (
    "This station has no defect code book, so a defect cannot be coded. Set "
    "SPATIAL_VERIFY_DEFECT_CODES; there is no default list, because a shipped taxonomy is "
    "somebody else's and a defect counted under the wrong code is worse than one nobody "
    "counted."
)
DEFECT_NEEDS_A_NOTE = "A defect says what was wrong, in words an auditor can read."
DEFECT_NEEDS_AN_APPROVER = (
    "Setting {disposition} on defect {defect_id} decides whether this unit ships as it is, "
    "and that needs an approver."
)
DISPOSITION_DECIDES_NOTHING = (
    "A disposition says what happened to the unit. Setting it back to "
    f"{Disposition.undecided.value} decides nothing."
)
DEFECT_ALREADY_CLOSED = (
    "Defect {defect_id} was closed at {closed_at_s}. A closed defect is not edited; raise "
    "another one against the step if something new is wrong."
)
UNKNOWN_ENTRY = (
    "This record has no entry {entry_id}, so a defect cannot be attached to it."
)
SEAL_BLOCKED_BY_DEFECTS = (
    "This record has a safety defect nobody has dispositioned: {defects}. A unit does not "
    "ship on a safety defect that was closed without saying what happened to it."
)
RECORD_ALREADY_SEALED = (
    "The record for {unit_serial} was sealed at {sealed_at_s}, so it cannot gain anything. If "
    "the unit is back on the bench, start it again: that opens a second record, which is how a "
    "reworked unit is recorded — the first one is not edited."
)
NOTHING_TO_RESOLVE = (
    "Step {step_id} was not left unresolved, so there is nothing for a person to decide."
)
RESOLUTION_NEEDS_AN_OUTCOME = (
    "A resolution says PASS or FAIL. Resolving a step to UNCERTAIN resolves nothing."
)
RESOLUTION_NEEDS_A_NOTE = "A resolution has to say why, in words an auditor can read."
FAIL_NEEDS_AN_APPROVER = (
    "Step {step_id} failed verification, and signing off a step that has failed needs an "
    "approver."
)
NOTHING_TO_WITHDRAW = "Step {step_id} has no check to withdraw."
CANNOT_WITHDRAW_A_SIGNATURE = (
    "Step {step_id} was decided by a person, and a signature cannot be unsigned. "
    "Check the step again instead."
)
CANNOT_WITHDRAW_A_FAIL = (
    "Step {step_id} failed, and a failure is not withdrawn — it is resolved by an approver, or "
    "the work is redone and checked again."
)
WITHDRAWN_NOTE = "The check of step {step_id} was withdrawn; the step counts as unjudged."
STEP_NOT_IN_PROCEDURE = "Step {step_id} is not in the procedure this unit is being built to."
NOT_VERIFIED = "Step {ordinal} has not been verified, so the procedure has not moved."
UNRESOLVED_FAIL = (
    "Step {ordinal} failed verification and nobody has resolved it, so the procedure has "
    "not moved."
)
UNRESOLVED_UNCERTAIN = (
    "Step {ordinal} could not be judged ({reason}) and nobody has resolved it, so the "
    "procedure has not moved."
)


class VerificationRefused(RuntimeError):
    """The desk declined to do something, and the message says what an operator can do.

    A refusal rather than a return value because every caller is either a skill handler, which
    turns this into `SkillResult(ok=False, …)`, or a test. A `None` return would have to be
    checked, and the one place it was not checked would record nothing and look like success.
    """


class NoUnitStarted(VerificationRefused):
    """Something asked to record against a unit, and no unit is being built."""


class ResolutionRefused(VerificationRefused):
    """A person tried to sign something they may not sign, or that needs no signature."""


class SealRefused(VerificationRefused):
    """The record cannot be signed: no key, gaps in it, or an unanswered safety defect."""


class DefectRefused(VerificationRefused):
    """A defect could not be raised, dispositioned or closed, and the message says why."""


class AuditSink(Protocol):
    """Where a decision is written down. `core.do.audit.AuditLog` satisfies this.

    A Protocol rather than `AuditLog` itself so this module holds no `Path` and a test can
    read back what was recorded without a file — the same reason `base.py` takes an
    `EvidenceRecorder` rather than an `EvidenceStore`.
    """

    def append(self, entry: Mapping[str, object]) -> None: ...


class PartStateSink(Protocol):
    """Whoever draws part state. `GuidanceController.set_part_state` satisfies this.

    Verification writes through this rather than importing guidance the other way round: the
    scene the operator is looking at and the state the record holds must not disagree, and
    `core/guidance/` must not depend on `core/verify/` (plan revision item 16).
    """

    def set_part_state(self, part_id: PartId, state: PartState) -> None: ...


class PilotSink(Protocol):
    """Whoever is counting what this station did, when a pilot is running.

    Typed in this package's own vocabulary rather than in `core.telemetry.pilot`'s, and handed a
    *principal id* rather than a pseudonym: turning a person into a pseudonym needs a salt the
    customer holds, and `core/verify/` must hold neither the salt nor a path. The one
    implementation is at the server edge — `apps/spatial_server/pilot_runtime.py`.

    Two things are deliberately absent. **There is no method that takes a note**, so nothing an
    operator typed can reach a telemetry file; and **`note_resolution` carries no outcome**,
    because `summarise` counts every `PASS` it is given as a machine pass — an operator
    resolution that reported the outcome it resolved *to* would inflate the one number the pilot
    exists to establish.

    Every method returns `None`. A sink that could answer could influence a verdict.
    """

    def note_unit_started(self, principal_id: str, at_s: float) -> None: ...

    def note_unit_sealed(self, principal_id: str, at_s: float) -> None: ...

    def note_verdict(
        self,
        step_id: StepId,
        outcome: Outcome,
        reason: UncertainReason | None,
        principal_id: str,
        at_s: float,
    ) -> None: ...

    def note_resolution(self, step_id: StepId, principal_id: str, at_s: float) -> None: ...

    def note_defect_raised(
        self, step_id: StepId, severity: DefectSeverity, principal_id: str, at_s: float
    ) -> None: ...

    def note_defect_disposed(
        self, step_id: StepId, disposition: Disposition, principal_id: str, at_s: float
    ) -> None: ...


class VerificationService:
    """One unit at a time, at one station."""

    def __init__(
        self,
        records: ProductionRecordStore,
        audit: AuditSink | None = None,
        *,
        station_id: str,
        seal_secret: bytes | None = None,
        serial_pattern: re.Pattern[str] | None = None,
        codebook: DefectCodeBook | None = None,
        parts: PartStateSink | None = None,
        pilot: PilotSink | None = None,
    ) -> None:
        if not station_id:
            raise ValueError("a station id is what a record is compared across; it is required")
        self._records = records
        self._audit = audit
        self._station_id = station_id
        self._seal_secret = seal_secret
        self._serial_pattern = serial_pattern
        self._codebook = codebook
        self._parts = parts
        #: `None` unless the customer turned telemetry on. Notified *after* the record and the
        #: audit line, so a pilot that is not running changes nothing about what is recorded.
        self._pilot = pilot
        self._record: ProductionRecord | None = None
        self._procedure: Procedure | None = None

    @property
    def current_record(self) -> ProductionRecord | None:
        """The unit being built, sealed or not. `None` before the first `start_unit`."""
        return self._record

    @property
    def station_id(self) -> str:
        return self._station_id

    @property
    def can_seal(self) -> bool:
        """Whether this desk has been given a key. A route says so rather than failing late."""
        return self._seal_secret is not None

    def start_unit(
        self,
        unit_serial: str,
        procedure: Procedure,
        procedure_digest: str,
        session: Session,
        now_s: float,
        *,
        identity: UnitIdentity | None = None,
    ) -> ProductionRecord:
        """Open a record for one unit built to one exact document.

        The digest is passed rather than recomputed (plan revision item 17): it comes from
        `GuidanceController.procedure_digest`, so the record names the document the desk is
        actually drawing rather than one this method hashed for itself.

        `identity` is how the serial arrived — a confirmed scan from `IdentityResolver`, or a
        spoken one. Without it the serial was *entered*, by whoever is asking, and that is
        what the record says: a keyword rather than an overload (plan revision item 58), so
        there is one code path and the source is never left unstated.

        The serial is validated against `serial_pattern` when the station has one — a scanned
        serial was already checked by the resolver, and an entered one has been checked by
        nobody. A station without a pattern still starts units: a person naming a unit meant
        that unit, whereas a camera reading characters off whatever is lying on the bench is
        the risk `verify_serial_pattern` exists for, and `IdentityResolver` refuses to be
        built without one. The same shape as `check` working on a desk that cannot `seal`.

        An unsealed record already open is *replaced*, not refused. Every append writes
        through to the store, so nothing is lost, and refusing would wedge a station whose
        previous unit was carried away unfinished.
        """
        if self._serial_pattern is None:
            serial = unit_serial.strip()
        else:
            try:
                serial = validate_serial(unit_serial, self._serial_pattern)
            except SerialRefused as refusal:
                raise VerificationRefused(str(refusal)) from refusal
        if not serial:
            raise VerificationRefused("A unit is recorded against a serial, not a blank one.")
        if identity is None:
            identity = UnitIdentity(
                unit_serial=serial, source=SerialSource.entered, at_s=now_s
            )
        elif identity.unit_serial != serial:
            raise VerificationRefused(
                SERIAL_DISAGREES.format(serial=serial, identified=identity.unit_serial)
            )
        previous = self._record
        record = ProductionRecord(
            unit_serial=serial,
            procedure_id=procedure.id,
            procedure_revision=procedure.revision,
            procedure_digest=procedure_digest,
            station_id=self._station_id,
            identity=identity,
            started_at_s=now_s,
        )
        self._record = record
        self._procedure = procedure
        self._records.save(record)
        self._write(
            "verify.start_unit",
            session,
            now_s,
            unit_serial=serial,
            procedure_id=procedure.id,
            procedure_revision=procedure.revision,
            procedure_digest=procedure_digest,
            serial_source=identity.source.value,
            abandoned_record_id=None if previous is None or previous.sealed else previous.id,
        )
        if self._pilot is not None:
            self._pilot.note_unit_started(session.principal.id, now_s)
        return record

    def check(
        self,
        step: ProcedureStep,
        context: VerificationContext,
        session: Session,
        *,
        started_at_s: float | None = None,
    ) -> Verdict:
        """Judge one step and append what was judged.

        `started_at_s` defaults to the moment of the observation: a check is one frame, so it
        starts and finishes at once unless a caller knows when the operator began the step.
        """
        record = self._require_record()
        verifier = verifier_for(step.expected_observation.kind)
        verdict = verifier.verify(step.expected_observation, context)
        entry = RecordEntry(
            step_id=step.id,
            step_ordinal=step.ordinal,
            verdict=verdict,
            started_at_s=context.now_s if started_at_s is None else started_at_s,
            completed_at_s=context.now_s,
            operator_id=session.principal.id,
        )
        self._append(record, entry)
        self._draw_part_state(step, verdict.outcome)
        self._write(
            "verify.check",
            session,
            context.now_s,
            step_id=step.id,
            step_ordinal=step.ordinal,
            kind=step.expected_observation.kind,
            outcome=verdict.outcome.value,
            reason=None if verdict.reason is None else verdict.reason.value,
            evidence_hash=verdict.evidence_hash,
            entry_id=entry.id,
        )
        if self._pilot is not None:
            self._pilot.note_verdict(
                step.id, verdict.outcome, verdict.reason, session.principal.id, context.now_s
            )
        return verdict

    def resolve(
        self,
        step_id: StepId,
        outcome: Outcome,
        note: str,
        session: Session,
        now_s: float,
    ) -> Verdict:
        """A person decides a step the desk would not. The only `OperatorDecider` path."""
        record = self._require_record()
        if outcome is Outcome.UNCERTAIN:
            raise ResolutionRefused(RESOLUTION_NEEDS_AN_OUTCOME)
        if not note.strip():
            raise ResolutionRefused(RESOLUTION_NEEDS_A_NOTE)
        prior = self.latest_verdict(step_id)
        if prior is None or prior.outcome is Outcome.PASS:
            raise ResolutionRefused(NOTHING_TO_RESOLVE.format(step_id=step_id))
        step = self._step(step_id)
        if step is None:
            raise ResolutionRefused(STEP_NOT_IN_PROCEDURE.format(step_id=step_id))
        # The step's whole history, not just the verdict that stands: fail, re-check into an
        # UNCERTAIN, then resolve it, and an operator has overturned a failure by a longer route.
        needs_approver = self._has_ever_failed(step_id) or step.requires_approver
        if needs_approver and not self._may_approve(session):
            raise ResolutionRefused(FAIL_NEEDS_AN_APPROVER.format(step_id=step_id))
        verdict = Verdict(
            outcome=outcome,
            decider=OperatorDecider(
                principal_id=session.principal.id, role=session.principal.role, note=note
            ),
            # Inherited, not re-measured: the person is signing the observation the desk
            # made, so understating the error it rested on would misdescribe what they saw.
            calibration_id=prior.calibration_id,
            calibration_p95_mm=prior.calibration_p95_mm,
            evidence_hash=prior.evidence_hash,
            decided_at_s=now_s,
        )
        entry = RecordEntry(
            step_id=step_id,
            step_ordinal=step.ordinal,
            verdict=verdict,
            started_at_s=prior.decided_at_s,
            completed_at_s=now_s,
            # The resolver is who did this, so `approver_id` stays unset: an entry may not
            # name one person as both, and the decider already carries their role.
            operator_id=session.principal.id,
        )
        self._append(record, entry)
        self._draw_part_state(step, outcome)
        self._write(
            "verify.resolve",
            session,
            now_s,
            step_id=step_id,
            step_ordinal=step.ordinal,
            overturned=prior.outcome.value,
            outcome=outcome.value,
            note=note,
            role=session.principal.role.value,
            evidence_hash=verdict.evidence_hash,
            entry_id=entry.id,
        )
        if self._pilot is not None:
            # The outcome is deliberately not passed: see `PilotSink`.
            self._pilot.note_resolution(step_id, session.principal.id, now_s)
        return verdict

    def withdraw(self, step_id: StepId, session: Session, now_s: float) -> Verdict:
        """Take back a machine check by superseding it. The reversal of `verify.check`.

        The step is unjudged afterwards in the only sense that is true: an `UNCERTAIN` nobody
        has resolved, which `may_advance` holds and `seal_unit` will not sign. Nothing is
        removed, because a record that can forget a check is not evidence of anything.
        """
        record = self._require_record()
        prior = self.latest_verdict(step_id)
        if prior is None:
            raise ResolutionRefused(NOTHING_TO_WITHDRAW.format(step_id=step_id))
        if isinstance(prior.decider, OperatorDecider):
            raise ResolutionRefused(CANNOT_WITHDRAW_A_SIGNATURE.format(step_id=step_id))
        if prior.outcome is Outcome.FAIL:
            raise ResolutionRefused(CANNOT_WITHDRAW_A_FAIL.format(step_id=step_id))
        step = self._step(step_id)
        if step is None:
            raise ResolutionRefused(STEP_NOT_IN_PROCEDURE.format(step_id=step_id))
        verdict = Verdict(
            outcome=Outcome.UNCERTAIN,
            reason=UncertainReason.not_yet_observed,
            decider=OperatorDecider(
                principal_id=session.principal.id,
                role=session.principal.role,
                note=WITHDRAWN_NOTE.format(step_id=step_id),
            ),
            calibration_id=prior.calibration_id,
            calibration_p95_mm=prior.calibration_p95_mm,
            # The withdrawn check's own picture, kept: what was looked at is part of why the
            # operator decided it had been looked at wrongly.
            evidence_hash=prior.evidence_hash,
            decided_at_s=now_s,
        )
        entry = RecordEntry(
            step_id=step_id,
            step_ordinal=step.ordinal,
            verdict=verdict,
            started_at_s=prior.decided_at_s,
            completed_at_s=now_s,
            operator_id=session.principal.id,
        )
        self._append(record, entry)
        self._write(
            "verify.discard_check",
            session,
            now_s,
            step_id=step_id,
            step_ordinal=step.ordinal,
            withdrew=prior.outcome.value,
            entry_id=entry.id,
        )
        return verdict

    def raise_defect(
        self,
        step_id: StepId,
        code: str,
        severity: DefectSeverity,
        note: str,
        session: Session,
        now_s: float,
        *,
        entry_id: str | None = None,
    ) -> Defect:
        """Log what was wrong with the unit, against a code somebody can count.

        Never called by `check`. A `FAIL` *prompts* a defect and does not create one: a defect
        per failed check would fill the log with re-checks, calibration drift and the desk
        being unsure, and a log full of those is one nobody reads. The operator's judgement
        that something is wrong with the *unit* is the whole content of a defect.

        The disposition starts `undecided`, because at the moment a defect is seen nobody has
        decided anything.
        """
        record = self._require_record()
        codebook = self._codebook
        if codebook is None:
            raise DefectRefused(NO_CODEBOOK)
        # Raises `UnknownDefectCode`, which is a `ValueError` and not a refusal: a code that is
        # not in the book is a caller bug or a stale UI, and the message names the book.
        codebook.describe(code)
        if not note.strip():
            raise DefectRefused(DEFECT_NEEDS_A_NOTE)
        if self._step(step_id) is None:
            raise DefectRefused(STEP_NOT_IN_PROCEDURE.format(step_id=step_id))
        if entry_id is not None and not any(
            entry.id == entry_id for entry in record.entries
        ):
            raise DefectRefused(UNKNOWN_ENTRY.format(entry_id=entry_id))
        defect = Defect(
            unit_serial=record.unit_serial,
            step_id=step_id,
            code=code,
            codebook_digest=codebook.digest,
            severity=severity,
            note=UntrustedText(value=note, source=UntrustedSource.operator_note),
            entry_id=entry_id,
            raised_by=OperatorDecider(
                principal_id=session.principal.id, role=session.principal.role, note=note
            ),
            raised_at_s=now_s,
        )
        self._log(record, defect)
        self._write(
            "verify.raise_defect",
            session,
            now_s,
            defect_id=defect.id,
            step_id=step_id,
            code=code,
            codebook_digest=codebook.digest,
            severity=severity.value,
            disposition=defect.disposition.value,
            entry_id=entry_id,
            note=note,
        )
        if self._pilot is not None:
            self._pilot.note_defect_raised(step_id, severity, session.principal.id, now_s)
        return defect

    def set_disposition(
        self,
        defect_id: str,
        disposition: Disposition,
        note: str,
        session: Session,
        now_s: float,
    ) -> Defect:
        """Say what happened to the unit. `scrap` and `use_as_is` need an approver.

        A *closed* defect may still be dispositioned, and has to be: closing needs no approver
        because it is the undo of raising, so an operator can close a safety defect while it is
        still `undecided` — and that refuses the seal exactly as an open one does. If a closed
        defect could not then be dispositioned, the unit could never be sealed by anybody. The
        disposition is a further revision either way, so nothing is edited and the record shows
        the order it happened in.
        """
        record = self._require_record()
        current = self._current_defect(record, defect_id)
        if disposition is Disposition.undecided:
            raise DefectRefused(DISPOSITION_DECIDES_NOTHING)
        if not note.strip():
            raise DefectRefused(DEFECT_NEEDS_A_NOTE)
        if disposition in APPROVER_DISPOSITIONS and not self._may_approve(session):
            raise DefectRefused(
                DEFECT_NEEDS_AN_APPROVER.format(
                    disposition=disposition.value, defect_id=defect_id
                )
            )
        changed = self._revise(current, session, now_s, note, disposition=disposition)
        self._log(record, changed)
        self._write(
            "verify.set_disposition",
            session,
            now_s,
            defect_id=defect_id,
            step_id=current.step_id,
            code=current.code,
            severity=current.severity.value,
            was=current.disposition.value,
            disposition=disposition.value,
            role=session.principal.role.value,
            note=note,
        )
        if self._pilot is not None:
            self._pilot.note_defect_disposed(
                current.step_id, disposition, session.principal.id, now_s
            )
        return changed

    def close_defect(
        self, defect_id: str, note: str, session: Session, now_s: float
    ) -> Defect:
        """Close a defect by superseding it — the reversal of raising one.

        Closing needs no approver, and needs to need none: it is how a mistakenly raised
        defect is undone, and `DoGateway.undo` runs the reversal as the same session. It buys
        nothing either, because a *safety* defect closed while still `undecided` refuses the
        seal exactly as an open one does.
        """
        record = self._require_record()
        current = self._current_defect(record, defect_id)
        if not current.is_open:
            raise DefectRefused(
                DEFECT_ALREADY_CLOSED.format(
                    defect_id=defect_id, closed_at_s=current.closed_at_s
                )
            )
        if not note.strip():
            raise DefectRefused(DEFECT_NEEDS_A_NOTE)
        closed = self._revise(current, session, now_s, note, closed_at_s=now_s)
        self._log(record, closed)
        self._write(
            "verify.close_defect",
            session,
            now_s,
            defect_id=defect_id,
            step_id=current.step_id,
            code=current.code,
            severity=current.severity.value,
            disposition=closed.disposition.value,
            note=note,
        )
        return closed

    def defects(self) -> tuple[Defect, ...]:
        """The current revision of every defect on the unit being built."""
        record = self._record
        return () if record is None else record.defect_log.latest()

    def seal_unit(self, session: Session, now_s: float) -> ProductionRecord:
        """Sign the finished record. Refuses a gap, or an unanswered safety defect."""
        record = self._require_record()
        secret = self._seal_secret
        if secret is None:
            raise SealRefused(NO_SEAL_SECRET)
        if record.sealed:
            # `seal` would raise `RecordSealed`, which the gateway does not recognise. Sealing
            # twice is a double-tap on a button, not a crash.
            raise SealRefused(
                RECORD_ALREADY_SEALED.format(
                    unit_serial=record.unit_serial, sealed_at_s=record.sealed_at_s
                )
            )
        blocking = record.defect_log.blocking()
        if blocking:
            raise SealRefused(
                SEAL_BLOCKED_BY_DEFECTS.format(
                    defects=", ".join(
                        f"{defect.id} ({defect.code})" for defect in blocking
                    )
                )
            )
        missing = self._unjudged_steps(record)
        if missing:
            raise SealRefused(
                "This record has no entry for "
                + ", ".join(missing)
                + ". A record with silent gaps in it is what an auditor is looking for, so it "
                "cannot be signed."
            )
        sealed = seal(record, secret, now_s)
        self._record = sealed
        self._records.save(sealed)
        summary = sealed.summary()
        self._write(
            "verify.seal",
            session,
            now_s,
            unit_serial=sealed.unit_serial,
            record_id=sealed.id,
            overall=summary.overall.value,
            entries=summary.total,
            machine_pass=summary.machine_pass,
            operator_resolved=summary.operator_resolved,
            fail=summary.fail,
            uncertain=summary.uncertain,
            defects=len(sealed.defect_log.latest()),
            defects_open=summary.defects_open,
        )
        if self._pilot is not None:
            self._pilot.note_unit_sealed(session.principal.id, now_s)
        return sealed

    def latest_verdict(self, step_id: StepId) -> Verdict | None:
        """The judgement that currently stands for one step, or `None` if there is none."""
        record = self._record
        if record is None:
            return None
        entries = record.entries_for(step_id)
        return None if not entries else entries[-1].verdict

    def may_advance(self, step: ProcedureStep) -> str | None:
        """`AdvanceGate`: a refusal reason for leaving `step`, or `None`.

        `None` when no unit is being built, so a desk that is only *showing* a procedure
        steps as freely as it did before this stage existed. Verification gates the
        procedure when a unit is being recorded, and not otherwise.
        """
        if self._record is None:
            return None
        verdict = self.latest_verdict(step.id)
        if verdict is None:
            return NOT_VERIFIED.format(ordinal=step.ordinal)
        if verdict.outcome is Outcome.FAIL:
            return UNRESOLVED_FAIL.format(ordinal=step.ordinal)
        if verdict.outcome is Outcome.UNCERTAIN:
            reason = "no reason given" if verdict.reason is None else verdict.reason.value
            return UNRESOLVED_UNCERTAIN.format(ordinal=step.ordinal, reason=reason)
        return None

    def _require_record(self) -> ProductionRecord:
        record = self._record
        if record is None:
            raise NoUnitStarted(NO_UNIT)
        return record

    def _append(self, record: ProductionRecord, entry: RecordEntry) -> None:
        """Append, hold, and write through. The store is not a cache of this object."""
        self._require_unsealed(record)
        self._hold(record.append(entry))

    def _log(self, record: ProductionRecord, defect: Defect) -> None:
        """Append a defect revision, hold, and write through — the same shape as `_append`."""
        self._require_unsealed(record)
        self._hold(record.log_defect(defect))

    def _hold(self, grown: ProductionRecord) -> None:
        self._record = grown
        self._records.save(grown)

    @staticmethod
    def _require_unsealed(record: ProductionRecord) -> None:
        """Refuse before the record raises, so a sealed unit is a message and not a crash.

        `ProductionRecord` raises `RecordSealed`, a `RuntimeError`, which is deliberately not
        one of the exceptions `DoGateway` turns into `SkillResult(ok=False, …)`. Asked here, so
        the two places a sealed record is reachable answer the same way.
        """
        if record.sealed:
            raise VerificationRefused(
                RECORD_ALREADY_SEALED.format(
                    unit_serial=record.unit_serial, sealed_at_s=record.sealed_at_s
                )
            )

    def _current_defect(self, record: ProductionRecord, defect_id: str) -> Defect:
        try:
            return record.defect_log.current(defect_id)
        except DefectNotFound as missing:
            raise DefectRefused(
                f"There is no defect {defect_id} on {record.unit_serial}."
            ) from missing

    @staticmethod
    def _revise(
        current: Defect,
        session: Session,
        now_s: float,
        note: str,
        *,
        disposition: Disposition | None = None,
        closed_at_s: float | None = None,
    ) -> Defect:
        """The next revision of one defect. Every other field is carried, never re-derived.

        The code, the severity and the code-book digest come from the revision that stands, so
        a transition cannot quietly recode a defect under a code book that has changed since.
        """
        # Constructed rather than `model_copy`-ed: `model_copy` skips validation, and the
        # revision rules are the reason a transition is a new value at all.
        return Defect(
            id=current.id,
            revision=current.revision + 1,
            unit_serial=current.unit_serial,
            step_id=current.step_id,
            code=current.code,
            codebook_digest=current.codebook_digest,
            severity=current.severity,
            disposition=current.disposition if disposition is None else disposition,
            note=current.note,
            entry_id=current.entry_id,
            evidence=current.evidence,
            raised_by=current.raised_by,
            raised_at_s=current.raised_at_s,
            decided_by=OperatorDecider(
                principal_id=session.principal.id, role=session.principal.role, note=note
            ),
            decided_at_s=now_s,
            closed_at_s=current.closed_at_s if closed_at_s is None else closed_at_s,
        )

    def _unjudged_steps(self, record: ProductionRecord) -> tuple[str, ...]:
        procedure = self._procedure
        if procedure is None:
            return ()
        return tuple(
            step.id for step in procedure.steps if not record.entries_for(step.id)
        )

    def _has_ever_failed(self, step_id: StepId) -> bool:
        """Whether this step failed at any point, however it was judged since."""
        record = self._record
        if record is None:
            return False
        return any(
            entry.verdict.outcome is Outcome.FAIL for entry in record.entries_for(step_id)
        )

    def _step(self, step_id: StepId) -> ProcedureStep | None:
        procedure = self._procedure
        if procedure is None:
            return None
        for step in procedure.steps:
            if step.id == step_id:
                return step
        return None

    def _draw_part_state(self, step: ProcedureStep, outcome: Outcome) -> None:
        """Keep the drawn scene and the record in agreement, or leave both alone.

        An `UNCERTAIN` writes nothing: the part is not verified and it has not failed, and
        overwriting `staged` with either would be a claim nobody made.
        """
        if self._parts is None:
            return
        if outcome is Outcome.PASS:
            state = PartState.verified
        elif outcome is Outcome.FAIL:
            state = PartState.failed
        else:
            return
        for part_id in step.parts:
            self._parts.set_part_state(part_id, state)

    def _may_approve(self, session: Session) -> bool:
        """The shipped grant, asked the one way `GuidanceController` asks it."""
        granted = capabilities_for(session.principal.role, EVERY_CAPABILITY)
        return Capability.sop_approve in granted

    def _write(self, action: str, session: Session, now_s: float, **fields: object) -> None:
        if self._audit is None:
            return
        record = self._record
        self._audit.append(
            {
                "action": action,
                "at_s": now_s,
                "station_id": self._station_id,
                "session_id": session.id,
                "principal_id": session.principal.id,
                "role": session.principal.role.value,
                "record_id": None if record is None else record.id,
                "unit_serial": None if record is None else record.unit_serial,
                **fields,
            }
        )


__all__ = [
    "CANNOT_WITHDRAW_A_FAIL",
    "CANNOT_WITHDRAW_A_SIGNATURE",
    "DEFECT_ALREADY_CLOSED",
    "DEFECT_NEEDS_AN_APPROVER",
    "DEFECT_NEEDS_A_NOTE",
    "DISPOSITION_DECIDES_NOTHING",
    "FAIL_NEEDS_AN_APPROVER",
    "NOTHING_TO_RESOLVE",
    "NOTHING_TO_WITHDRAW",
    "NOT_VERIFIED",
    "NO_CODEBOOK",
    "NO_SEAL_SECRET",
    "NO_UNIT",
    "RECORD_ALREADY_SEALED",
    "RESOLUTION_NEEDS_AN_OUTCOME",
    "RESOLUTION_NEEDS_A_NOTE",
    "SEAL_BLOCKED_BY_DEFECTS",
    "UNKNOWN_ENTRY",
    "UNRESOLVED_FAIL",
    "UNRESOLVED_UNCERTAIN",
    "AuditSink",
    "DefectRefused",
    "NoUnitStarted",
    "PartStateSink",
    "PilotSink",
    "ResolutionRefused",
    "SealRefused",
    "VerificationRefused",
    "VerificationService",
]
