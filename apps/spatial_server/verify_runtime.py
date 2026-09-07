"""Verification inside the server: what holds the record, and what the desk contributes.

One `ServerContext` field, `verify`, following `do`, `listen` and `guidance`, and for the
same reason: `context.py` is at its size limit and the composition belongs where the
decisions are.

Six seams are deliberately explicit:

- **The gate is resolved on call, not at construction.** `GuidanceController` needs an
  `AdvanceGate` and `VerificationService` needs the controller as its `PartStateSink`, so one
  of the two has to be built first. `LazyAdvanceGate` holds the context and asks for the
  service when `advance` actually happens, which is the only ordering that lets each hold the
  other without either being half-built.
- **A skill never names the step or hands over a frame.** `DeskStepObservation` answers both
  questions from the desk itself, so `verify.check` has no argument at all. A step id in the
  request would let a caller record a verdict about a step nobody is standing in front of.
- **A record lives as long as the process.** `ProductionRecordStore`'s default backend is
  in-memory, and unlike evidence it stays that way: a record's durable backend is
  `BrokeredRecords` over the *gateway's* `FileBroker`, on a session's authority. `BrokeredRecords` is the durable
  backend and it takes Stage 3's `FileBroker`, which does not exist until the gateway is
  configured — so on this desk a sealed record survives until restart, and that is a stated
  carry-forward item rather than a silent one.
- **The evidence store is the guidance content store's sibling, not its tenant.** Both are
  content-addressed and both are built by `content_runtime`, but under two different
  directories and through two different stores: `ContentStore` validates and re-encodes a
  *customer-authored* image, which would re-decode an evidence crop as colour.
- **Scanning exists only where a serial pattern does.** `verify_serial_pattern` has no
  default, so a station nobody configured gets no `IdentityResolver` and `identified_unit`
  answers `None` — every serial is then `entered`, by whoever asked. A resolver without a
  pattern could not tell this unit's label from the carton's, which is the one way a record
  gets written against the wrong unit. Symbol *steps* still work either way: `observe` scans
  whenever there is a frame, because judging "is this label on this part" needs no idea what a
  serial looks like.
- **Defect codes are the customer's or nobody's.** `verify_defect_codes` is empty by default, so
  a station nobody configured gets no `DefectCodeBook` and `verify.raise_defect` refuses and
  names the setting — the same shape as an absent serial pattern and an absent seal secret. The
  alternative is a shipped taxonomy, and a defect counted under a code that means something else
  to this customer is worse than a defect nobody counted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.spatial_server.content_runtime import evidence_store
from apps.spatial_server.pilot_runtime import pilot_sink
from core.config import settings
from core.do.audit import AuditLog
from core.do.gateway import monotonic_s
from core.guidance.models import Procedure, ProcedureStep
from core.verify.base import VerificationContext
from core.verify.defects import DefectCodeBook
from core.verify.evidence import EvidenceStore
from core.verify.identity import IdentityResolver, UnitIdentity
from core.verify.models import Outcome
from core.verify.persistence import ProductionRecordStore
from core.verify.scan import SymbolScanner
from core.verify.service import VerificationService
from core.verify.skills import VerificationBroker
from core.world.timeline import EventKind, TimelineEvent
from providers.vision.symbols import OpenCVSymbolScanner

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext


@dataclass
class VerifyRuntime:
    """Where the server keeps the unit it is recording."""

    service: VerificationService | None = None
    records: ProductionRecordStore = field(default_factory=ProductionRecordStore)
    #: Crops and timeline windows. In memory unless `content_persistence_enabled` is set —
    #: `content_runtime.evidence_store` is the one place that decides which.
    evidence: EvidenceStore = field(default_factory=evidence_store)
    #: QR only. The other three `SymbolKind`s need the `scan` extra, and asking for one
    #: without it raises rather than reading as "no label on this part".
    scanner: SymbolScanner = field(default_factory=OpenCVSymbolScanner)
    #: `None` until a station is told what its serials look like.
    identity: IdentityResolver | None = None
    #: When the step now showing went up, and which step that is. `note_step_progress` keeps
    #: them, and a temporal verdict is taken over the window since. Zero until a procedure is
    #: loaded, which on a long-running process is a window the buffer cannot hold — so an
    #: unstamped step refuses rather than being judged over whatever survived.
    step_started_at_s: float = 0.0
    step_started_for: str | None = None
    #: The ordinal of the step now showing. Kept so `note_step_progress` can tell going on from
    #: going back: a `step_completed` for a step the operator retreated from would count as
    #: work finished and would land in the pilot's time-per-step distribution twice.
    step_started_ordinal: int = 0


class LazyAdvanceGate:
    """`core.guidance.controller.AdvanceGate`, resolved when the step actually moves.

    Holding the context rather than the service is what breaks the cycle: the controller is
    constructed with this, and this reaches the service — which was constructed with the
    controller — only once someone tries to advance.
    """

    def __init__(self, context: ServerContext) -> None:
        self._context = context

    def may_advance(self, step: ProcedureStep) -> str | None:
        reason = verification_service(self._context).may_advance(step)
        if reason is not None:
            pilot = pilot_sink(self._context)
            if pilot is not None:
                pilot.note_advance_blocked(step.id, monotonic_s())
        return reason


class DeskStepObservation:
    """`core.verify.skills.StepObservation` over this desk.

    Every `None` here is a refusal with a cause: no procedure, no step, or nothing the desk
    can honestly compare against. None of them is an `UNCERTAIN` verdict, because a verdict
    has to name the calibration it rested on and there is none to name.
    """

    def __init__(self, context: ServerContext) -> None:
        self._context = context

    def loaded_procedure(self) -> tuple[Procedure, str] | None:
        from apps.spatial_server.guidance_runtime import guidance_controller

        controller = guidance_controller(self._context)
        procedure = controller.procedure
        digest = controller.procedure_digest
        if procedure is None or digest is None:
            return None
        return procedure, digest

    def current_step(self) -> ProcedureStep | None:
        from apps.spatial_server.guidance_runtime import guidance_controller

        return guidance_controller(self._context).current_step

    def identified_unit(self) -> UnitIdentity | None:
        """The unit this desk has confirmed by scan, or `None`.

        Polled here rather than in the fast loop: a scan is only ever asked for when somebody
        is starting a unit, and `IdentityResolver` needs `SCAN_CONFIRM_READS` frames that
        agree — so on a desk whose camera has produced one frame this is still honestly
        `None`, and the serial the operator gave is recorded as `entered`.
        """
        resolver = identity_resolver(self._context)
        context = self._context
        if resolver is None:
            return None
        calibration = context.latest_planar_calibration
        frame = context.desk_sense.last_frame
        if calibration is None or frame is None:
            return resolver.confirmed
        return resolver.observe(frame, calibration, monotonic_s())

    def observe(self) -> VerificationContext | None:
        """What a verifier may look at, or `None` if this desk cannot supply it.

        Reading `context.desk_sense` opens the camera, so this is only ever reached from a
        `verify.*` skill — never from the fast loop and never from a desk with no procedure.
        """
        from apps.spatial_server.guidance_runtime import guidance_controller, marker_detections

        context = self._context
        controller = guidance_controller(context)
        catalogue = controller.catalogue
        calibration = context.latest_planar_calibration
        desk = context.desk_sense
        frame = desk.last_frame
        state = desk.state
        if catalogue is None or calibration is None or frame is None or state is None:
            return None
        now_s = monotonic_s()
        return VerificationContext(
            frame=frame,
            reference=desk.reference_frame,
            desk_state=state,
            calibration=calibration,
            detections=marker_detections(context),
            catalogue=catalogue,
            evidence=context.verify.evidence,
            # `core.do.gateway.monotonic_s` is the one clock the gateway stamps a decision
            # with, so a verdict and the audit line about it agree on when it happened.
            now_s=now_s,
            symbols=context.verify.scanner.scan(frame, calibration, now_s),
            timeline=context.world.timeline,
            step_started_at_s=context.verify.step_started_at_s,
        )


def note_step_progress(context: ServerContext, now_s: float) -> None:
    """Stamp when the step now showing went up, and record the boundary on the timeline.

    A temporal verdict is only as good as the window it is taken over. Judged from the start of
    the *procedure*, a part correctly fitted for step 2 and correctly removed for step 3 reads
    as a removal; judged from here, each step is asked only about its own history.

    Called from `perception_cycle`, beside the guidance refresh, for the same reason: a step
    boundary happens at the speed of a person, not at camera rate. It costs one attribute read
    until a procedure is loaded. The `step_started` event is for whoever reads the buffer
    afterwards — it carries no region, so it never enters a temporal window itself.
    """
    from apps.spatial_server.guidance_runtime import guidance_controller

    runtime = context.verify
    step = guidance_controller(context).current_step
    step_id = None if step is None else step.id
    if step_id == runtime.step_started_for:
        return
    left = runtime.step_started_for
    left_at_s = runtime.step_started_at_s
    ordinal = 0 if step is None else step.ordinal
    # Read before the stamp is overwritten, and only counted when the procedure moved *on*:
    # a step the operator retreated from was not finished.
    finished = left if left_at_s > 0.0 and ordinal > runtime.step_started_ordinal else None
    runtime.step_started_for = step_id
    runtime.step_started_at_s = now_s
    runtime.step_started_ordinal = ordinal
    if finished is not None:
        pilot = pilot_sink(context)
        if pilot is not None:
            # Time on the step just left, in the unit `PilotEvent` measures durations in.
            pilot.note_step_completed(finished, (now_s - left_at_s) * 1000.0, now_s)
    if step_id is not None:
        context.world.timeline.append(
            TimelineEvent(kind=EventKind.step_started, at_s=now_s, step_id=step_id)
        )


def identity_resolver(context: ServerContext) -> IdentityResolver | None:
    """The resolver, built on first use, or `None` on a station with no serial pattern."""
    runtime = context.verify
    if runtime.identity is None and settings.verify_serial_pattern is not None:
        runtime.identity = IdentityResolver(
            runtime.scanner,
            pattern=re.compile(settings.verify_serial_pattern),
            evidence=runtime.evidence,
        )
    return runtime.identity


def verification_service(context: ServerContext) -> VerificationService:
    """The one service, built on first use.

    The audit sink is a second `AuditLog` over the same path the gateway writes, which is one
    log and not two: the class holds a path and appends a line, so "one place decisions are
    recorded" is a property of the file rather than of the object.
    """
    runtime = context.verify
    if runtime.service is None:
        # Imported here rather than at module scope: `guidance_runtime` imports `do_runtime`,
        # and `do_runtime` imports this module for the broker.
        from apps.spatial_server.guidance_runtime import guidance_controller

        secret = settings.verify_seal_secret
        runtime.service = VerificationService(
            runtime.records,
            AuditLog(settings.do_audit_path),
            station_id=settings.verify_station_id,
            seal_secret=None if secret is None else secret.get_secret_value().encode("utf-8"),
            serial_pattern=(
                None
                if settings.verify_serial_pattern is None
                else re.compile(settings.verify_serial_pattern)
            ),
            codebook=(
                None
                if not settings.verify_defect_codes
                else DefectCodeBook(settings.verify_defect_codes)
            ),
            parts=guidance_controller(context),
            pilot=pilot_sink(context),
        )
    return runtime.service


def judged_steps(context: ServerContext) -> tuple[tuple[str, bool], ...]:
    """Each step the open record has judged, and whether a person still owes it an answer.

    Here rather than in whoever asks, because this module may name an `Outcome` and
    `core/proactive/` may not — `ObservedVerdict` has no outcome field, deliberately, so the
    reduction from three states to "does somebody still have to decide this" belongs beside
    `core.verify`. Both halves of that reduction are needed: a `FAIL` an approver overturned is
    decided, and a step whose last entry is a machine `UNCERTAIN` is not.

    The service is read off the runtime rather than built, so asking cannot be what starts a
    unit's record. No service and no open record are both an empty tuple.
    """
    service = context.verify.service
    record = None if service is None else service.current_record
    if record is None:
        return ()
    judged: list[tuple[str, bool]] = []
    for step_id in dict.fromkeys(entry.step_id for entry in record.entries):
        standing = record.entries_for(step_id)[-1]
        judged.append(
            (
                step_id,
                standing.verdict.outcome is not Outcome.PASS
                and not standing.decided_by_operator,
            )
        )
    return tuple(judged)


def step_signed_off(context: ServerContext, step_id: str) -> bool:
    """Whether a `PASS` stands for this step right now.

    `False` on a desk recording nothing, which is the honest answer to "has this been signed
    off" — not the same statement as "it failed", and nothing here turns it into one.
    """
    service = context.verify.service
    standing = None if service is None else service.latest_verdict(step_id)
    return standing is not None and standing.outcome is Outcome.PASS


def verify_broker(context: ServerContext) -> VerificationBroker:
    """What `build_gateway` puts in the broker table under `verify`."""
    return VerificationBroker(verification_service(context), DeskStepObservation(context))


__all__ = [
    "DeskStepObservation",
    "LazyAdvanceGate",
    "VerifyRuntime",
    "identity_resolver",
    "judged_steps",
    "note_step_progress",
    "step_signed_off",
    "verification_service",
    "verify_broker",
]
