"""The `verify.*` skill group: how a person reaches verification at all.

There are no `POST /api/verify/*` routes. Starting a unit, judging a step, signing a
resolution and sealing a record all act on the host, and nothing acts except through
`DoGateway` — `routes/do.py` is the only route module that acts (CLAUDE.md, and Stage 5 set
the precedent for exactly this shape). So each of those is a skill, with one authorisation
path, one audit line, and a confirmation where the tier asks for one.

The tiers are the design:

- **`verify.check` is `reversible`**, and its reverser is `verify.discard_check` — not
  "unjudge the step". Nothing removes an entry from a record, so the reversal appends a
  *superseding* entry saying an operator withdrew the check. That is the only honest
  reversal: an audit trail whose undo erases what happened is not one.
- **`verify.discard_check` is `info`**, which is the one tier assignment here that needs
  defending, since it writes an entry. Two reasons. It only ever *reduces* what the record
  asserts — the step becomes an unresolved `UNCERTAIN`, which holds the procedure and refuses
  the seal, so running it by accident costs a re-check and can hide nothing. And a
  `consequential` reverser would be worse than none: `DoGateway.undo` pops the journal entry
  before putting the reversal back through `execute`, so a reversal that stopped to ask for a
  confirmation would consume the operator's one undo and leave the check standing.
- **`verify.resolve` is `consequential`.** A person is putting their name against a step the
  desk would not sign, and there is no reversal for having signed something.
- **`verify.seal` is `consequential`** for the same reason, and more finally: a sealed record
  cannot gain an entry, so the confirmation is the last chance to notice a missing step.
- **`verify.start_unit` is `consequential`**, because it replaces the record the station is
  writing to. The record it displaces is already in storage, but which serial the next entry
  lands against is not a thing to get wrong quietly.
- **`verify.raise_defect` is `reversible`**, and its reverser is `verify.close_defect` — a
  mistakenly raised defect is closed, not deleted, for the reason a check is superseded rather
  than erased. `verify.close_defect` is `info` for the same two reasons `verify.discard_check`
  is: it only ever reduces what the record asserts, and a `consequential` reverser would
  consume the operator's one undo at the confirmation prompt and leave the defect standing.
- **`verify.set_disposition` is `consequential`.** Two of the five dispositions decide whether
  the unit ships as it stands or does not ship at all, and the service asks for an approver on
  those; the confirmation is for the other three, where the tier is doing the asking.

Every one of them requires `Capability.verify_record`, which the shipped grant already gives
to `operator`, `service`, `approver` and `admin` (plan revision item 15). No new capability
and no new grant: whether a *failure* may be overturned is asked of `sop_approve` inside the
service, which is where `GuidanceController` asks it too.

The broker is here rather than in `core/do/brokers/` for the reason `GuidanceBroker` is:
it hands over `core.verify` types, and `core/do/` importing `core/verify/` to hold them would
point the dependency the wrong way. `ResourceBroker` is a Protocol, so this satisfies it
structurally without either package importing the other.
"""

from __future__ import annotations

from typing import Protocol

from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal
from core.guidance.models import Procedure, ProcedureStep
from core.verify.base import VerificationContext
from core.verify.defects import DefectSeverity, Disposition, UnknownDefectCode
from core.verify.identity import UnitIdentity
from core.verify.models import Outcome
from core.verify.record import ProductionRecord
from core.verify.registry import UnknownObservationKind
from core.verify.service import VerificationRefused, VerificationService

BROKER_NAME = "verify"

START_SKILL = "verify.start_unit"
CHECK_SKILL = "verify.check"
RESOLVE_SKILL = "verify.resolve"
SEAL_SKILL = "verify.seal"
DISCARD_SKILL = "verify.discard_check"
RAISE_DEFECT_SKILL = "verify.raise_defect"
DISPOSITION_SKILL = "verify.set_disposition"
CLOSE_DEFECT_SKILL = "verify.close_defect"

NO_SERVICE = "This desk does not record verification, so there is nothing to verify against."
NO_PROCEDURE = "No work instruction is on the desk, so there is no unit to start."
NO_STEP = "The desk is not showing a step, so there is nothing to check."
NO_FRAME = (
    "The desk cannot see the bench right now, so this step has not been judged. Nothing was "
    "recorded: a verdict that named no calibration would read like a judgement nobody made."
)
REVERSED_NOTE = "Raised in error and closed by undo."

_SEVERITIES = frozenset(severity.value for severity in DefectSeverity)
#: `undecided` is not offered: it is where a defect starts, not something anyone decides.
_DISPOSITIONS = frozenset(
    disposition.value
    for disposition in Disposition
    if disposition is not Disposition.undecided
)
BAD_SEVERITY = "A defect's severity is one of " + ", ".join(sorted(_SEVERITIES)) + "."
BAD_DISPOSITION = "A disposition is one of " + ", ".join(sorted(_DISPOSITIONS)) + "."
BAD_CODE = "A defect is logged against a code from this station's code book."


class StepObservation(Protocol):
    """What the desk itself contributes: which step is showing, and what it can see.

    Three methods rather than three arguments. A caller that could name the step could record
    a verdict about a step the operator is not standing in front of, and a caller that could
    hand over a frame could record a verdict about a bench nobody looked at. Neither is
    expressible through this port, which is the same argument brokers make about paths.

    `observe` returns `None` when the desk has no usable frame — no camera, no calibration, or
    no clear-desk reference yet. That is a refusal, not an `UNCERTAIN`: a verdict has to name
    the calibration it rested on, and there is none to name.
    """

    def loaded_procedure(self) -> tuple[Procedure, str] | None:
        """The procedure on the desk and its digest, or `None` if there is none."""
        ...

    def current_step(self) -> ProcedureStep | None: ...

    def observe(self) -> VerificationContext | None: ...

    def identified_unit(self) -> UnitIdentity | None:
        """The unit the desk has actually confirmed by scan, or `None`.

        Asked rather than passed for the same reason the step is: an identity in the request
        could claim a unit was scanned when nobody scanned it, and `SerialSource` is exactly
        the field an auditor reads to tell those apart. The handler still compares the serial
        it was given against this one and refuses a disagreement, so a scan of the unit next
        to this one does not get recorded against the serial the operator typed.
        """
        ...


class VerificationBroker:
    """What a skill may reach: one station's verification, and its running procedure.

    The step and the frame come from the desk, not from the caller. That is the whole point
    of the indirection: an argument naming a step would let a caller record a verdict about a
    step the operator is not standing in front of, and an argument carrying a frame would let
    one record a verdict about a bench nobody was looking at.
    """

    def __init__(self, service: VerificationService, desk: StepObservation) -> None:
        self._service = service
        self._desk = desk

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.verify_record})

    def forget(self, session_id: str) -> None:
        """A station builds one unit in front of whoever is standing at it, so nothing is
        minted per session and nothing is dropped when one ends."""

    @property
    def service(self) -> VerificationService:
        return self._service

    @property
    def desk(self) -> StepObservation:
        return self._desk


def _broker(context: SkillContext) -> VerificationBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, VerificationBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an operator
        # can read, and a TypeError would surface as a crash.
        raise LookupError(NO_SERVICE)  # noqa: TRY004
    return broker


def _summary_fields(record: ProductionRecord) -> dict[str, object]:
    summary = record.summary()
    return {
        "record_id": record.id,
        "unit_serial": record.unit_serial,
        "entries": summary.total,
        "machine_pass": summary.machine_pass,
        "operator_resolved": summary.operator_resolved,
        "fail": summary.fail,
        "uncertain": summary.uncertain,
        "overall": summary.overall.value,
    }


def _serial_source(record: ProductionRecord) -> str | None:
    return None if record.identity is None else record.identity.source.value


def start_unit(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Open a record for the unit now on the bench."""
    broker = _broker(context)
    serial = request.arguments.get("unit_serial")
    if not isinstance(serial, str) or not serial.strip():
        return SkillResult(ok=False, summary="A unit is started by naming its serial.")
    loaded = broker.desk.loaded_procedure()
    if loaded is None:
        return SkillResult(ok=False, summary=NO_PROCEDURE)
    procedure, digest = loaded
    identity = broker.desk.identified_unit()
    if identity is not None and identity.unit_serial != serial.strip():
        # The desk scanned a different unit than the one named. Neither is safe to assume, so
        # the identity is dropped and the serial is recorded as entered — which is what it is.
        identity = None
    try:
        record = broker.service.start_unit(
            serial.strip(),
            procedure,
            digest,
            context.session,
            context.now_s,
            identity=identity,
        )
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=(
            f"Recording {record.unit_serial} against {procedure.title} "
            f"revision {procedure.revision}."
        ),
        data={**_summary_fields(record), "serial_source": _serial_source(record)},
    )


def check(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Judge the step the desk is showing, against the bench as it is now."""
    broker = _broker(context)
    step = broker.desk.current_step()
    if step is None:
        return SkillResult(ok=False, summary=NO_STEP)
    observation = broker.desk.observe()
    if observation is None:
        return SkillResult(ok=False, summary=NO_FRAME)
    try:
        verdict = broker.service.check(step, observation, context.session)
    except (VerificationRefused, UnknownObservationKind) as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    reason = None if verdict.reason is None else verdict.reason.value
    said = verdict.outcome.value if reason is None else f"{verdict.outcome.value} ({reason})"
    return SkillResult(
        ok=True,
        summary=f"Step {step.ordinal}, {step.title}: {said}.",
        data={
            "step_id": step.id,
            "step_ordinal": step.ordinal,
            "outcome": verdict.outcome.value,
            "reason": reason,
            "evidence_hash": verdict.evidence_hash,
        },
    )


def discard_check(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Withdraw the last check of a step by superseding it, never by erasing it.

    A record has no delete, so "undo the check" is an entry saying an operator withdrew it.
    The step is then unverified again, which is what the operator asked for, and the record
    still shows that a check was made and taken back.
    """
    broker = _broker(context)
    step_id = request.arguments.get("step_id")
    if not isinstance(step_id, str) or not step_id:
        return SkillResult(ok=False, summary="A check is withdrawn by naming its step.")
    try:
        verdict = broker.service.withdraw(step_id, context.session, context.now_s)
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=f"Withdrew the check of step {step_id}; it counts as unjudged again.",
        data={"step_id": step_id, "outcome": verdict.outcome.value},
    )


def resolve(context: SkillContext, request: SkillRequest) -> SkillResult:
    """A person decides a step the desk would not."""
    broker = _broker(context)
    step_id = request.arguments.get("step_id")
    outcome = request.arguments.get("outcome")
    note = request.arguments.get("note")
    if not isinstance(step_id, str) or not step_id:
        return SkillResult(ok=False, summary="A resolution names the step it resolves.")
    if not isinstance(note, str) or not note.strip():
        return SkillResult(ok=False, summary="A resolution has to say why.")
    if not isinstance(outcome, str) or outcome not in {Outcome.PASS.value, Outcome.FAIL.value}:
        return SkillResult(
            ok=False,
            summary=f"A resolution is {Outcome.PASS.value} or {Outcome.FAIL.value}.",
        )
    try:
        verdict = broker.service.resolve(
            step_id, Outcome(outcome), note, context.session, context.now_s
        )
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=f"Step {step_id} resolved {verdict.outcome.value} by {context.session.principal.id}.",
        data={
            "step_id": step_id,
            "outcome": verdict.outcome.value,
            "principal_id": context.session.principal.id,
        },
    )


def seal(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Sign the finished record for the unit on the bench."""
    broker = _broker(context)
    try:
        record = broker.service.seal_unit(context.session, context.now_s)
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    summary = record.summary()
    return SkillResult(
        ok=True,
        summary=(
            f"Sealed {record.unit_serial}: {summary.overall.value} over "
            f"{summary.total} recorded checks."
        ),
        data=_summary_fields(record),
    )


def raise_defect(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Log what is wrong with the unit, against a code from this station's code book."""
    broker = _broker(context)
    step_id = request.arguments.get("step_id")
    code = request.arguments.get("code")
    severity = request.arguments.get("severity")
    note = request.arguments.get("note")
    if not isinstance(step_id, str) or not step_id:
        return SkillResult(ok=False, summary="A defect names the step it was found on.")
    if not isinstance(code, str) or not code:
        return SkillResult(ok=False, summary=BAD_CODE)
    if not isinstance(note, str) or not note.strip():
        return SkillResult(ok=False, summary="A defect has to say what was wrong.")
    if not isinstance(severity, str) or severity not in _SEVERITIES:
        return SkillResult(ok=False, summary=BAD_SEVERITY)
    try:
        defect = broker.service.raise_defect(
            step_id,
            code,
            DefectSeverity(severity),
            note,
            context.session,
            context.now_s,
        )
    except (VerificationRefused, UnknownDefectCode) as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=(
            f"Logged a {defect.severity.value} defect ({defect.code}) on step {step_id}. "
            f"Nobody has said what happens to the unit yet."
        ),
        data={
            "defect_id": defect.id,
            "step_id": step_id,
            "code": defect.code,
            "severity": defect.severity.value,
            "disposition": defect.disposition.value,
            "codebook_digest": defect.codebook_digest,
        },
    )


def set_disposition(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Say what happened to the unit. `scrap` and `use_as_is` need an approver."""
    broker = _broker(context)
    defect_id = request.arguments.get("defect_id")
    disposition = request.arguments.get("disposition")
    note = request.arguments.get("note")
    if not isinstance(defect_id, str) or not defect_id:
        return SkillResult(ok=False, summary="A disposition names the defect it decides.")
    if not isinstance(note, str) or not note.strip():
        return SkillResult(ok=False, summary="A disposition has to say why.")
    if not isinstance(disposition, str) or disposition not in _DISPOSITIONS:
        return SkillResult(ok=False, summary=BAD_DISPOSITION)
    try:
        defect = broker.service.set_disposition(
            defect_id, Disposition(disposition), note, context.session, context.now_s
        )
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=f"Defect {defect_id} is {defect.disposition.value}, decided by "
        f"{context.session.principal.id}.",
        data={
            "defect_id": defect_id,
            "disposition": defect.disposition.value,
            "revision": defect.revision,
            "principal_id": context.session.principal.id,
        },
    )


def close_defect(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Close a defect by superseding it. Nothing is removed, and nothing is unblocked."""
    broker = _broker(context)
    defect_id = request.arguments.get("defect_id")
    note = request.arguments.get("note")
    if not isinstance(defect_id, str) or not defect_id:
        return SkillResult(ok=False, summary="A defect is closed by naming it.")
    if not isinstance(note, str) or not note.strip():
        return SkillResult(ok=False, summary="Closing a defect has to say why.")
    try:
        defect = broker.service.close_defect(defect_id, note, context.session, context.now_s)
    except VerificationRefused as refusal:
        return SkillResult(ok=False, summary=str(refusal))
    return SkillResult(
        ok=True,
        summary=f"Closed defect {defect_id}; every revision of it stays in the record.",
        data={
            "defect_id": defect_id,
            "disposition": defect.disposition.value,
            "revision": defect.revision,
        },
    )


def _reverse_raise_defect(request: SkillRequest, result: SkillResult) -> Reversal | None:
    """Closing is how a mistakenly raised defect is undone. Scalars only.

    A `safety` defect is still offered, unlike a failed check: closing one changes nothing
    about the seal, because a safety defect closed while `undecided` refuses it exactly as an
    open one does. So the undo cannot be used to make an unanswered safety defect go away.
    """
    defect_id = result.data.get("defect_id")
    if not result.ok or not isinstance(defect_id, str):
        return None
    return Reversal(
        skill=CLOSE_DEFECT_SKILL,
        arguments={"defect_id": defect_id, "note": REVERSED_NOTE},
        label=f"close defect {defect_id}",
    )


def _reverse_check(request: SkillRequest, result: SkillResult) -> Reversal | None:
    """Scalars only, and only when there is something the service would let us withdraw.

    A `FAIL` is deliberately not offered. The journal marks an entry undone *before* running
    its reversal, so offering an undo the service refuses would burn the operator's one undo
    and leave the failure standing anyway.
    """
    step_id = result.data.get("step_id")
    if not result.ok or not isinstance(step_id, str):
        return None
    if result.data.get("outcome") == Outcome.FAIL.value:
        return None
    return Reversal(
        skill=DISCARD_SKILL,
        arguments={"step_id": step_id},
        label=f"withdraw the check of step {step_id}",
    )


def register(registry: SkillRegistry) -> None:
    verify_record = frozenset({Capability.verify_record})
    registry.register(
        SkillSpec(
            name=START_SKILL,
            tier=RiskTier.consequential,
            capabilities=verify_record,
            argument_schema={"unit_serial": str},
            handler=start_unit,
            description="Start recording a production record for the unit on the bench.",
        )
    )
    registry.register(
        SkillSpec(
            name=CHECK_SKILL,
            tier=RiskTier.reversible,
            capabilities=verify_record,
            argument_schema={},
            handler=check,
            description="Judge the step the desk is showing against what is on the bench.",
            reverser=_reverse_check,
        )
    )
    registry.register(
        SkillSpec(
            name=DISCARD_SKILL,
            tier=RiskTier.info,
            capabilities=verify_record,
            argument_schema={"step_id": str},
            handler=discard_check,
            description="Withdraw the last check of a step, recording that it was withdrawn.",
        )
    )
    registry.register(
        SkillSpec(
            name=RESOLVE_SKILL,
            tier=RiskTier.consequential,
            capabilities=verify_record,
            argument_schema={"step_id": str, "outcome": str, "note": str},
            handler=resolve,
            description="Put a person's name against a step the desk could not judge.",
        )
    )
    registry.register(
        SkillSpec(
            name=RAISE_DEFECT_SKILL,
            tier=RiskTier.reversible,
            capabilities=verify_record,
            argument_schema={
                "step_id": str,
                "code": str,
                "severity": str,
                "note": str,
            },
            handler=raise_defect,
            description="Log what is wrong with this unit, against a coded reason.",
            reverser=_reverse_raise_defect,
        )
    )
    registry.register(
        SkillSpec(
            name=CLOSE_DEFECT_SKILL,
            tier=RiskTier.info,
            capabilities=verify_record,
            argument_schema={"defect_id": str, "note": str},
            handler=close_defect,
            description="Close a defect, keeping every revision of it in the record.",
        )
    )
    registry.register(
        SkillSpec(
            name=DISPOSITION_SKILL,
            tier=RiskTier.consequential,
            capabilities=verify_record,
            argument_schema={"defect_id": str, "disposition": str, "note": str},
            handler=set_disposition,
            description="Say what happens to a unit that has a defect.",
        )
    )
    registry.register(
        SkillSpec(
            name=SEAL_SKILL,
            tier=RiskTier.consequential,
            capabilities=verify_record,
            argument_schema={},
            handler=seal,
            description="Sign the finished production record for this unit.",
        )
    )


__all__ = [
    "BAD_CODE",
    "BAD_DISPOSITION",
    "BAD_SEVERITY",
    "BROKER_NAME",
    "CHECK_SKILL",
    "CLOSE_DEFECT_SKILL",
    "DISCARD_SKILL",
    "DISPOSITION_SKILL",
    "NO_FRAME",
    "NO_PROCEDURE",
    "NO_SERVICE",
    "NO_STEP",
    "RAISE_DEFECT_SKILL",
    "RESOLVE_SKILL",
    "REVERSED_NOTE",
    "SEAL_SKILL",
    "START_SKILL",
    "StepObservation",
    "VerificationBroker",
    "check",
    "close_defect",
    "discard_check",
    "raise_defect",
    "register",
    "resolve",
    "seal",
    "set_disposition",
    "start_unit",
]
