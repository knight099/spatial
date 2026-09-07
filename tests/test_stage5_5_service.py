"""Stage 5.5 Task 7: the service, and the one path a person may sign.

Everything here goes through the real `DoGateway` rather than calling the service directly,
because the claims worth testing are authorisation claims: that a licence without
`verify.record` refuses the same request an operator's licence allows, that a
`consequential` resolution stops to ask, and that undoing a check *appends* a withdrawal
instead of erasing one. The frames come from `VirtualDesk` through `ProjectorNormalizer`, so
the verdicts are read off real pixels; the evidence goes into a real `EvidenceStore`, so a
hash a verdict names can be loaded and found to be a PNG.

Four claims matter more than the rest:

- **A failure cannot be laundered.** Fail a step, re-check it into an `UNCERTAIN`, and an
  operator still may not sign it off — the rule is asked of the step's whole history, and the
  approver-shaped hole in the middle of it is what this stage exists to close.
- **A withdrawal removes nothing.** `undo` on a check leaves two entries, not none.
- **A step nobody could observe gets no entry.** A blind desk refuses; it does not record a
  verdict naming a calibration it could not read.
- **A gap refuses the seal.** The Stage 5 reference procedure has a `state_transition` step
  that no verifier judges yet, and the record cannot be signed while that step is unjudged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from apps.spatial_server.guidance_runtime import GuidanceRuntime
from apps.spatial_server.verify_runtime import VerifyRuntime, note_step_progress
from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.history import UndoBroker
from core.do.gateway import DoGateway
from core.do.identity import Role
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.guidance.catalogue import PartCatalogue
from core.guidance.loader import load_procedure, procedure_digest
from core.guidance.models import (
    ExpectedObservation,
    PartId,
    PartState,
    Procedure,
    ProcedureStep,
)
from core.simulation.desk import BoundsM, PrintedPatch, VirtualDesk
from core.telemetry.pilot import MetricsSink
from core.verify import skills as verify_skills
from core.verify.base import VerificationContext
from core.verify.defects import DefectCodeBook
from core.verify.evidence import EvidenceStore
from core.verify.identity import IdentityResolver, UnitIdentity
from core.verify.models import (
    MachineDecider,
    OperatorDecider,
    Outcome,
    UncertainReason,
    Verdict,
)
from core.verify.persistence import ProductionRecordStore
from core.verify.record import ProductionRecord, verify_seal
from core.verify.scan import SymbolScanner
from core.verify.service import (
    CANNOT_WITHDRAW_A_FAIL,
    CANNOT_WITHDRAW_A_SIGNATURE,
    NO_SEAL_SECRET,
    NOTHING_TO_RESOLVE,
    PilotSink,
    VerificationService,
)
from core.verify.skills import CHECK_SKILL, DISCARD_SKILL, VerificationBroker
from core.world.timeline import EventKind, Presence, Timeline, TimelineEvent
from tests.test_stage4_sop_skills import SECRET, TOKEN_SECRET, credentials
from tests.test_stage5_5_presence import (
    BOLT,
    BOLT_REGION,
    GASKET_REGION,
    GASKET_RIGHT,
    STEM_REGION,
    bolts,
    desk_state,
    rect_to_bounds,
    render,
)
from tests.test_stage5_markers import (
    CAMERA,
    DESK,
    MARKER_PART,
    PLAIN_PART,
    PROJECTOR,
    calibration_for,
)

if TYPE_CHECKING:  # pragma: no cover - the stubs below stand in for these at runtime
    from apps.spatial_server.context import ServerContext
    from core.guidance.controller import GuidanceController

STATION_ID = "station-7"
SEAL_SECRET = b"a station key, sixteen bytes at least"
# A station's own defect codes (Task 9). Three, so `counts_by_code` has something to sort and
# a station configured with `None` instead is a distinguishable state rather than an empty one.
CODE_BOOK = DefectCodeBook(
    {
        "SCRATCH": "Cosmetic scratch on a visible face",
        "THREAD": "Damaged or crossed thread",
        "WRONG-PART": "The part fitted is not the part the procedure names",
    }
)
UNIT = "SN-00041"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"

# A third of the stem's footprint: enough for the presence verifier to see something and
# refuse to say what, which is the only re-check that lands on `UNCERTAIN` rather than on a
# PASS or a FAIL. It is how the laundering route below gets its middle step.
PARTIAL_STEM: BoundsM = (0.300, 0.250, 0.012, 0.025)

STEM_STEP = ProcedureStep(
    id="stem-in-place",
    ordinal=1,
    title="Fit the stem",
    instruction="Seat the stem in the body.",
    parts=("stem",),
    expected_observation=ExpectedObservation(
        kind="part_present", part_id="stem", region_mm=STEM_REGION
    ),
)
GASKET_STEP = ProcedureStep(
    id="gasket-seated",
    ordinal=2,
    title="Seat the gasket",
    instruction="Lay the gasket over the port.",
    parts=("gasket",),
    expected_observation=ExpectedObservation(
        kind="part_present", part_id="gasket", region_mm=GASKET_REGION
    ),
)
BOLT_STEP = ProcedureStep(
    id="four-bolts",
    ordinal=3,
    title="Lay out four bolts",
    instruction="Set out four M6 bolts.",
    parts=("bolt",),
    expected_observation=ExpectedObservation(
        kind="count", part_id="bolt", region_mm=BOLT_REGION, target=4.0
    ),
)
INSTALL_STEP = ProcedureStep(
    id="stem-installed",
    ordinal=1,
    title="Insert the stem",
    instruction="Push the stem home, then take your hand away.",
    parts=("stem",),
    expected_observation=ExpectedObservation(
        kind="state_transition",
        part_id="stem",
        region_mm=STEM_REGION,
        from_state=Presence.absent,
        to_state=Presence.present,
        require_hand_withdrawn=True,
        within_s=60.0,
    ),
)
TEMPORAL_PROCEDURE = Procedure(
    id="stage-5-5-temporal",
    revision="A",
    title="One step, judged over a sequence",
    product="Test valve",
    steps=(INSTALL_STEP,),
    parts=(MARKER_PART, PLAIN_PART, BOLT),
)
# The region the timeline events below are about: `desk_state()` publishes one region covering
# the whole bench, and `STEM_REGION` sits inside it.
WHOLE_DESK = "whole-desk"

PROCEDURE = Procedure(
    id="stage-5-5-service",
    revision="A",
    title="Three judgeable steps",
    product="Test valve",
    steps=(STEM_STEP, GASKET_STEP, BOLT_STEP),
    parts=(MARKER_PART, PLAIN_PART, BOLT),
)

# The desk each step is judged against when the operator did it right. Written once, beside
# the steps, so a test cannot pass by putting the wrong part in front of the wrong step.
CORRECT: dict[str, tuple[BoundsM, ...]] = {
    STEM_STEP.id: (rect_to_bounds(STEM_REGION),),
    GASKET_STEP.id: (GASKET_RIGHT,),
    BOLT_STEP.id: bolts(4),
}


class RecordingParts:
    """A `PartStateSink` that remembers what the scene was told to draw."""

    def __init__(self) -> None:
        self.states: list[tuple[PartId, PartState]] = []

    def set_part_state(self, part_id: PartId, state: PartState) -> None:
        self.states.append((part_id, state))


class FakeDesk:
    """A `StepObservation`: which step is showing, and what the camera sees.

    The step is an *ordinal* this object holds, not an argument a caller passes, which is the
    whole point of the port. `blind` is a desk with no usable frame — no camera, or no
    clear-desk reference yet — and it makes `observe` return `None`.
    """

    def __init__(
        self,
        virtual: VirtualDesk,
        calibration: PlanarCalibration,
        evidence: EvidenceStore,
        *,
        procedure: Procedure | None = PROCEDURE,
    ) -> None:
        self._virtual = virtual
        self._calibration = calibration
        self._evidence = evidence
        self.objects: Sequence[BoundsM] = ()
        self.printed: Sequence[PrintedPatch] = ()
        #: A real scanner when a test wants symbols read off the rendered frame, and an
        #: `IdentityResolver` over the same scanner when it wants a serial confirmed. Both
        #: `None` by default, so the tests written before Task 8 see exactly what they did.
        self.scanner: SymbolScanner | None = None
        self.identity: IdentityResolver | None = None
        self.blind = False
        self.now_s = 500.0
        #: The world timeline a temporal check is judged over, and when the step being judged
        #: went up. Empty by default, which is what every step before Task 10 was judged
        #: against — a `state_transition` over an empty window is `not_yet_observed`, not a
        #: pass, so no test written earlier can be silently changed by this.
        self.timeline = Timeline()
        self.step_started_at_s = 0.0
        self.load(procedure)

    def load(self, procedure: Procedure | None) -> None:
        """Put a procedure on the desk, with the catalogue *it* names.

        Derived rather than passed, the way `GuidanceController` derives it: a catalogue built
        from a different document would describe parts the steps never mention, and a verifier
        would then be judging an outline nobody authored.
        """
        self.procedure = procedure
        parts = () if procedure is None else procedure.parts
        self._catalogue = PartCatalogue({part.id: part for part in parts})
        self.ordinal = 1

    # --- the port ---------------------------------------------------------

    def loaded_procedure(self) -> tuple[Procedure, str] | None:
        if self.procedure is None:
            return None
        return self.procedure, procedure_digest(self.procedure)

    def current_step(self) -> ProcedureStep | None:
        if self.procedure is None or self.ordinal > len(self.procedure.steps):
            return None
        return self.procedure.step(self.ordinal)

    def identified_unit(self) -> UnitIdentity | None:
        if self.identity is None or self.blind:
            return None
        calibration = self._calibration
        return self.identity.observe(self.frame(), calibration, self.now_s)

    def observe(self) -> VerificationContext | None:
        if self.blind:
            return None
        calibration = self._calibration
        frame = self.frame()
        symbols = (
            () if self.scanner is None else self.scanner.scan(frame, calibration, self.now_s)
        )
        return VerificationContext(
            frame=frame,
            reference=render(self._virtual, calibration),
            desk_state=desk_state(),
            calibration=calibration,
            detections=(),
            catalogue=self._catalogue,
            evidence=self._evidence,
            now_s=self.now_s,
            symbols=symbols,
            timeline=self.timeline,
            step_started_at_s=self.step_started_at_s,
        )

    def frame(self) -> NormalizedFrame:
        """The bench as it is now: what the operator left, and anything printed on it."""
        return render(
            self._virtual, self._calibration, objects=self.objects, printed=self.printed
        )

    # --- what a test drives it with --------------------------------------

    def show(self, step: ProcedureStep, *, objects: Sequence[BoundsM] | None = None) -> None:
        """Stand the operator in front of `step`, with the bench they left behind them."""
        self.ordinal = step.ordinal
        self.objects = CORRECT.get(step.id, ()) if objects is None else objects


class Station:
    """A gateway whose only broker that can record anything is `verify`."""

    def __init__(
        self,
        tmp_path: Path,
        desk: FakeDesk,
        *,
        role: Role = Role.operator,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        seal_secret: bytes | None = SEAL_SECRET,
        serial_pattern: re.Pattern[str] | None = None,
        codebook: DefectCodeBook | None = CODE_BOOK,
        pilot: PilotSink | None = None,
    ) -> None:
        self.desk = desk
        self.records = ProductionRecordStore()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.parts = RecordingParts()
        self.service = VerificationService(
            self.records,
            self.audit,
            station_id=STATION_ID,
            seal_secret=seal_secret,
            serial_pattern=serial_pattern,
            codebook=codebook,
            parts=self.parts,
            # `None` on every station here but `tests/test_stage6a_pilot_emission.py`'s, which
            # is the desk this repository runs as: telemetry is off unless a customer asked.
            pilot=pilot,
        )
        self.registry = SkillRegistry()
        register_builtin_skills(self.registry)
        verify_skills.register(self.registry)
        self.journal = UndoJournal()
        brokers: dict[str, ResourceBroker] = {
            verify_skills.BROKER_NAME: VerificationBroker(self.service, desk),
            "undo": UndoBroker(self.journal),
        }
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=licensed),
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def run(
        self, skill: str, at_s: float = 1.0, **arguments: str | bool | float
    ) -> SkillResult:
        """Execute `skill`, confirming it first when its tier asks to be confirmed.

        Confirming here rather than per test keeps the tests about verification; that the
        confirmation is genuinely *required* is asserted on its own below, so this helper
        cannot hide a tier that stopped asking.
        """
        self.desk.now_s = at_s
        request = SkillRequest(skill=skill, arguments=arguments)
        if self.registry.get(skill).tier is RiskTier.consequential:
            confirmation_id = self.gateway.request_confirmation(self.session.id, request, at_s)
            request = request.model_copy(update={"confirmation_id": confirmation_id})
        return self.gateway.execute(self.wire, request, at_s)

    def start(self, at_s: float = 1.0, serial: str = UNIT) -> SkillResult:
        return self.run(verify_skills.START_SKILL, at_s, unit_serial=serial)

    def check(
        self,
        step: ProcedureStep,
        at_s: float,
        *,
        objects: Sequence[BoundsM] | None = None,
    ) -> SkillResult:
        self.desk.show(step, objects=objects)
        return self.run(CHECK_SKILL, at_s)

    def actions(self, action: str) -> list[dict[str, object]]:
        return [line for line in self.audit.read_all() if line.get("action") == action]


# The valve body, 90 x 60 mm, sitting inside step 1's authored region (40..160, 40..130 mm).
# It is the only part of the reference procedure this bench can be made to pass: every other
# step either authors no region or asks for a tolerance the desk cannot resolve.
REFERENCE_BODY: tuple[BoundsM, ...] = ((0.050, 0.050, 0.090, 0.060),)

# What the nine steps of `valve-assembly.json` come to on a desk with the body in place. Eight
# refusals, each with the reason it is refused for, so a verifier that started guessing would
# change one of these rather than the count.
REFERENCE_CORRECT: tuple[tuple[int, Outcome, UncertainReason | None], ...] = (
    (1, Outcome.PASS, None),
    (2, Outcome.UNCERTAIN, UncertainReason.part_not_localisable),
    (3, Outcome.UNCERTAIN, UncertainReason.insufficient_calibration_accuracy),
    (4, Outcome.UNCERTAIN, UncertainReason.part_not_localisable),
    (5, Outcome.UNCERTAIN, UncertainReason.part_not_localisable),
    (6, Outcome.UNCERTAIN, UncertainReason.part_not_localisable),
    (7, Outcome.UNCERTAIN, UncertainReason.part_not_localisable),
    (8, Outcome.UNCERTAIN, UncertainReason.insufficient_calibration_accuracy),
    (9, Outcome.UNCERTAIN, UncertainReason.not_yet_observed),
)


def run_reference(
    station: Station, reference: Procedure, *, body: tuple[BoundsM, ...]
) -> tuple[tuple[int, Outcome, UncertainReason | None], ...]:
    """Check all nine steps in order, and report what each one came to.

    Every check must be accepted — a refused `verify.check` records nothing, and a record with
    a gap in it is what the seal exists to refuse.
    """
    outcomes: list[tuple[int, Outcome, UncertainReason | None]] = []
    for index, step in enumerate(reference.steps):
        result = station.check(step, 2.0 + index, objects=body if step.ordinal == 1 else ())
        assert result.ok is True, (step.id, result.summary)
        verdict = latest(station, step.id)
        outcomes.append((step.ordinal, verdict.outcome, verdict.reason))
    return tuple(outcomes)


def open_record(station: Station) -> ProductionRecord:
    """The record being written. A helper, so no assertion below reads `x is not None` twice."""
    record = station.service.current_record
    assert record is not None
    return record


def latest(station: Station, step_id: str) -> Verdict:
    verdict = station.service.latest_verdict(step_id)
    assert verdict is not None
    return verdict


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def evidence() -> EvidenceStore:
    return EvidenceStore()


@pytest.fixture
def desk(virtual: VirtualDesk, evidence: EvidenceStore) -> FakeDesk:
    return FakeDesk(virtual, calibration_for(virtual, calibration_id="cal-verify"), evidence)


@pytest.fixture
def station(tmp_path: Path, desk: FakeDesk) -> Station:
    return Station(tmp_path, desk)


# --- resolution: who may sign what -------------------------------------------


def test_resolve_refuses_to_overturn_a_machine_fail_for_an_operator(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """A failure is not an operator's to overturn, and an approver's licence is the control."""
    operator = Station(tmp_path / "op", desk)
    operator.start(1.0)
    failed = operator.check(STEM_STEP, 2.0, objects=())
    assert failed.data["outcome"] == Outcome.FAIL.value
    refused = operator.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Measured by hand and it is seated.",
    )
    assert refused.ok is False
    assert "approver" in refused.summary
    assert latest(operator, STEM_STEP.id).outcome is Outcome.FAIL

    approver = Station(tmp_path / "ap", desk, role=Role.approver)
    approver.start(1.0)
    assert approver.check(STEM_STEP, 2.0, objects=()).data["outcome"] == Outcome.FAIL.value
    signed = approver.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Measured by hand and it is seated.",
    )
    assert signed.ok is True
    assert signed.data["outcome"] == Outcome.PASS.value


def test_resolve_refuses_when_the_prior_verdict_was_a_machine_pass(station: Station) -> None:
    """Nothing to resolve: a second signature on a passing step says nothing an auditor can use."""
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0).data["outcome"] == Outcome.PASS.value
    refused = station.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Looks right to me too.",
    )
    assert refused.ok is False
    assert refused.summary == NOTHING_TO_RESOLVE.format(step_id=STEM_STEP.id)
    # And the record did not grow a second entry for saying so.
    assert len(open_record(station).entries) == 1


def test_resolve_requires_the_verify_record_capability(tmp_path: Path, desk: FakeDesk) -> None:
    """The licence, not the handler, is what refuses — so the record never moves."""
    narrowed = EVERY_CAPABILITY - {Capability.verify_record}
    unlicensed = Station(tmp_path / "narrow", desk, role=Role.approver, licensed=narrowed)
    assert unlicensed.start(1.0).ok is False
    assert unlicensed.check(STEM_STEP, 2.0, objects=()).ok is False
    resolved = unlicensed.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Signed off.",
    )
    assert resolved.ok is False
    assert unlicensed.service.current_record is None
    assert unlicensed.records.load_all() == ()

    licensed = Station(tmp_path / "full", desk, role=Role.approver)
    assert licensed.start(1.0).ok is True
    assert licensed.check(STEM_STEP, 2.0, objects=()).ok is True
    assert licensed.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Signed off.",
    ).ok is True


def test_resolve_stamps_an_operator_decider_with_the_principal_id(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """A person's verdict names them, their role and their reason, and inherits the picture."""
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)
    machine = station.check(STEM_STEP, 2.0, objects=())
    station.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Torque witnessed at the bench.",
    )
    verdict = latest(station, STEM_STEP.id)
    decider = verdict.decider
    assert isinstance(decider, OperatorDecider)
    assert decider.principal_id == "who"
    assert decider.role is Role.approver
    assert decider.note == "Torque witnessed at the bench."
    assert verdict.decided_at_s == 3.0
    # Inherited from the observation they signed, not re-measured or defaulted away.
    assert verdict.evidence_hash == machine.data["evidence_hash"]
    assert verdict.calibration_id == "cal-verify"
    assert verdict.calibration_p95_mm == 1.5


def test_a_resolution_needs_a_confirmation(station: Station) -> None:
    """The tier is the design, so an unconfirmed resolution has to be refused."""
    station.start(1.0)
    station.check(STEM_STEP, 2.0, objects=())
    unconfirmed = station.gateway.execute(
        station.wire,
        SkillRequest(
            skill=verify_skills.RESOLVE_SKILL,
            arguments={
                "step_id": STEM_STEP.id,
                "outcome": Outcome.PASS.value,
                "note": "No confirmation given.",
            },
        ),
        3.0,
    )
    assert unconfirmed.ok is False
    assert len(open_record(station).entries) == 1
    assert station.registry.get(verify_skills.RESOLVE_SKILL).tier is RiskTier.consequential
    assert station.registry.get(verify_skills.SEAL_SKILL).tier is RiskTier.consequential


def test_a_failure_cannot_be_laundered_through_a_recheck(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """The longer route to the same forbidden thing, and the one a per-verdict rule would miss.

    Fail the step, re-check it into an `UNCERTAIN` — which an operator *may* normally resolve
    — and it is still refused, because the step has failed at some point in its history.
    """
    operator = Station(tmp_path / "op", desk)
    operator.start(1.0)
    assert operator.check(STEM_STEP, 2.0, objects=()).data["outcome"] == Outcome.FAIL.value
    partial = operator.check(STEM_STEP, 3.0, objects=(PARTIAL_STEM,))
    assert partial.data["outcome"] == Outcome.UNCERTAIN.value
    assert partial.data["reason"] == UncertainReason.ambiguous_observation.value
    refused = operator.run(
        verify_skills.RESOLVE_SKILL,
        4.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="It is fine.",
    )
    assert refused.ok is False
    assert "approver" in refused.summary
    assert latest(operator, STEM_STEP.id).outcome is Outcome.UNCERTAIN

    # The control: an operator may resolve an UNCERTAIN on a step that never failed.
    clean = Station(tmp_path / "clean", desk)
    clean.start(1.0)
    assert clean.check(STEM_STEP, 2.0, objects=(PARTIAL_STEM,)).data["outcome"] == (
        Outcome.UNCERTAIN.value
    )
    assert clean.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Confirmed with a straight edge.",
    ).ok is True


# --- withdrawal: undo that removes nothing -----------------------------------


def test_undoing_a_check_supersedes_it_and_removes_nothing(station: Station) -> None:
    """`undo` on a check appends a withdrawal. Two entries, not none."""
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0).data["outcome"] == Outcome.PASS.value
    pending = station.gateway.peek_undo(station.session.id, 3.0)
    assert pending is not None
    assert pending.reversal.skill == DISCARD_SKILL
    assert pending.reversal.arguments == {"step_id": STEM_STEP.id}

    undone = station.gateway.undo(station.wire, 4.0)
    assert undone.ok is True
    entries = open_record(station).entries
    assert len(entries) == 2
    assert [entry.verdict.outcome for entry in entries] == [Outcome.PASS, Outcome.UNCERTAIN]
    withdrawn = latest(station, STEM_STEP.id)
    assert withdrawn.reason is UncertainReason.not_yet_observed
    assert isinstance(withdrawn.decider, OperatorDecider)
    # And the step counts as unjudged again, in the only sense that is true.
    assert station.service.may_advance(STEM_STEP) is not None
    assert station.gateway.peek_undo(station.session.id, 5.0) is None


def test_a_failure_and_a_signature_cannot_be_withdrawn(tmp_path: Path, desk: FakeDesk) -> None:
    """Both refusals, and the passing check that proves withdrawal works at all."""
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0, objects=()).data["outcome"] == Outcome.FAIL.value
    # A FAIL is never offered for undo, and asking for it directly is refused.
    assert station.gateway.peek_undo(station.session.id, 2.5) is None
    refused = station.run(DISCARD_SKILL, 3.0, step_id=STEM_STEP.id)
    assert refused.ok is False
    assert refused.summary == CANNOT_WITHDRAW_A_FAIL.format(step_id=STEM_STEP.id)

    station.run(
        verify_skills.RESOLVE_SKILL,
        4.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Signed off after rework.",
    )
    unsign = station.run(DISCARD_SKILL, 5.0, step_id=STEM_STEP.id)
    assert unsign.ok is False
    assert unsign.summary == CANNOT_WITHDRAW_A_SIGNATURE.format(step_id=STEM_STEP.id)
    assert len(open_record(station).entries) == 2

    # The control: a machine check on another step is withdrawn, and appends.
    assert station.check(GASKET_STEP, 6.0).data["outcome"] == Outcome.PASS.value
    assert station.run(DISCARD_SKILL, 7.0, step_id=GASKET_STEP.id).ok is True
    assert len(open_record(station).entries_for(GASKET_STEP.id)) == 2


# --- the gate on the procedure ----------------------------------------------


def test_advance_is_blocked_by_an_unresolved_fail(station: Station) -> None:
    station.start(1.0)
    assert station.service.may_advance(STEM_STEP) is not None  # unverified, so it holds
    assert station.check(STEM_STEP, 2.0, objects=()).data["outcome"] == Outcome.FAIL.value
    reason = station.service.may_advance(STEM_STEP)
    assert reason is not None
    assert "failed" in reason
    assert str(STEM_STEP.ordinal) in reason
    # The control: the same step done right, on a fresh unit, does not hold the procedure.
    station.start(3.0, serial="SN-00042")
    assert station.check(STEM_STEP, 4.0).data["outcome"] == Outcome.PASS.value
    assert station.service.may_advance(STEM_STEP) is None


def test_advance_is_allowed_past_an_operator_resolved_uncertain_and_the_record_says_so(
    station: Station,
) -> None:
    """The procedure moves on the verdict that stands; the record keeps both."""
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0, objects=(PARTIAL_STEM,)).data["outcome"] == (
        Outcome.UNCERTAIN.value
    )
    assert station.service.may_advance(STEM_STEP) is not None
    assert station.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Checked against the drawing.",
    ).ok is True
    assert station.service.may_advance(STEM_STEP) is None

    summary = open_record(station).summary()
    assert (summary.total, summary.machine_pass, summary.operator_resolved) == (2, 0, 1)
    assert summary.uncertain == 1
    # Resolution supersedes and never erases, so the record has not become a clean PASS.
    assert summary.overall is Outcome.UNCERTAIN


def test_may_advance_is_free_when_no_unit_has_been_started(station: Station) -> None:
    """A desk only *showing* a procedure steps as freely as it did before this stage."""
    assert station.service.current_record is None
    for step in PROCEDURE.steps:
        assert station.service.may_advance(step) is None
    # The control: once a unit is being recorded, the same step holds.
    station.start(1.0)
    assert station.service.may_advance(STEM_STEP) is not None


# --- what is recorded, and what is not --------------------------------------


def test_a_step_nobody_could_observe_gets_no_entry(station: Station) -> None:
    """No frame, no calibration to name, so no verdict — and the record keeps the gap."""
    station.start(1.0)
    station.desk.blind = True
    refused = station.check(STEM_STEP, 2.0)
    assert refused.ok is False
    assert refused.summary == verify_skills.NO_FRAME
    assert open_record(station).entries == ()
    assert station.service.latest_verdict(STEM_STEP.id) is None
    assert station.service.may_advance(STEM_STEP) is not None
    assert station.actions("verify.check") == []

    # The control: the camera comes back and the same step is judged.
    station.desk.blind = False
    assert station.check(STEM_STEP, 3.0).data["outcome"] == Outcome.PASS.value
    assert len(open_record(station).entries) == 1


def test_a_desk_showing_no_procedure_cannot_start_a_unit(station: Station) -> None:
    """A record names the document it was built to, so there is nothing to open without one."""
    station.desk.load(None)
    refused = station.start(1.0)
    assert refused.ok is False
    assert refused.summary == verify_skills.NO_PROCEDURE
    assert station.service.current_record is None
    # A serial is not optional either, and whitespace is not a serial.
    blank = station.run(verify_skills.START_SKILL, 2.0, unit_serial="   ")
    assert blank.ok is False
    assert station.service.current_record is None
    # The control: with a procedure back on the desk, the same call opens a record.
    station.desk.load(PROCEDURE)
    assert station.start(3.0).ok is True
    assert open_record(station).unit_serial == UNIT


def test_nothing_is_checked_when_the_desk_is_showing_no_step(station: Station) -> None:
    """Past the last step there is nothing in front of the operator to judge."""
    station.start(1.0)
    station.desk.ordinal = len(PROCEDURE.steps) + 1
    assert station.desk.current_step() is None
    refused = station.run(CHECK_SKILL, 2.0)
    assert refused.ok is False
    assert refused.summary == verify_skills.NO_STEP
    assert open_record(station).entries == ()
    # The control: back on a step, the same call records one.
    assert station.check(STEM_STEP, 3.0).ok is True
    assert len(open_record(station).entries) == 1


def test_check_stores_evidence_for_every_outcome_including_uncertain(
    station: Station, evidence: EvidenceStore
) -> None:
    """A verdict a person will have to resolve is the one that most needs its picture."""
    station.start(1.0)
    outcomes: dict[str, str] = {}
    hashes: list[str] = []
    cases = (
        (STEM_STEP, CORRECT[STEM_STEP.id], Outcome.PASS),
        (GASKET_STEP, (), Outcome.FAIL),
        (BOLT_STEP, bolts(2, touching=True), Outcome.UNCERTAIN),
    )
    for index, (step, objects, expected) in enumerate(cases):
        result = station.check(step, 2.0 + index, objects=objects)
        assert result.ok is True
        outcomes[step.id] = str(result.data["outcome"])
        assert outcomes[step.id] == expected.value, step.id
        digest = result.data["evidence_hash"]
        assert isinstance(digest, str)
        hashes.append(digest)
        assert evidence.exists(digest), step.id
        assert evidence.load(digest).startswith(b"\x89PNG"), step.id

    assert len(hashes) == 3
    assert len(set(hashes)) == 3  # three different benches, three different pictures
    assert set(outcomes.values()) == {
        Outcome.PASS.value,
        Outcome.FAIL.value,
        Outcome.UNCERTAIN.value,
    }
    entries = open_record(station).entries
    assert [entry.verdict.evidence_hash for entry in entries] == hashes


def test_part_state_is_drawn_for_a_pass_and_a_fail_but_not_an_uncertain(
    station: Station,
) -> None:
    """The drawn scene and the record agree, or the scene is left alone."""
    station.start(1.0)
    station.check(STEM_STEP, 2.0)
    assert station.parts.states == [("stem", PartState.verified)]
    station.check(GASKET_STEP, 3.0, objects=())
    assert station.parts.states[-1] == ("gasket", PartState.failed)
    station.check(BOLT_STEP, 4.0, objects=bolts(2, touching=True))
    # An UNCERTAIN wrote nothing: three checks, two states.
    assert len(station.parts.states) == 2
    assert all(part_id != "bolt" for part_id, _ in station.parts.states)


def test_every_check_and_every_resolution_is_audited(station: Station) -> None:
    """One line per judgement, naming the unit, the step, the person and the outcome."""
    station.start(1.0)
    station.check(STEM_STEP, 2.0, objects=(PARTIAL_STEM,))
    station.run(
        verify_skills.RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Checked with a gauge.",
    )
    started = station.actions("verify.start_unit")
    checks = station.actions("verify.check")
    resolutions = station.actions("verify.resolve")
    assert (len(started), len(checks), len(resolutions)) == (1, 1, 1)
    for line in (*started, *checks, *resolutions):
        assert line["station_id"] == STATION_ID
        assert line["unit_serial"] == UNIT
        assert line["principal_id"] == "who"
        assert line["session_id"] == station.session.id
    assert checks[0]["step_id"] == STEM_STEP.id
    assert checks[0]["outcome"] == Outcome.UNCERTAIN.value
    assert checks[0]["reason"] == UncertainReason.ambiguous_observation.value
    assert checks[0]["kind"] == "part_present"
    assert resolutions[0]["overturned"] == Outcome.UNCERTAIN.value
    assert resolutions[0]["outcome"] == Outcome.PASS.value
    assert resolutions[0]["note"] == "Checked with a gauge."
    assert resolutions[0]["role"] == Role.operator.value
    assert resolutions[0]["at_s"] == 3.0
    # The gateway's own allow/deny lines are separate from the service's: both are present.
    assert any(line.get("skill") == CHECK_SKILL for line in station.audit.read_all())


def test_starting_a_second_unit_replaces_the_first_and_keeps_it(station: Station) -> None:
    """A station whose last unit was carried away unfinished is not wedged."""
    first = station.start(1.0)
    station.check(STEM_STEP, 2.0)
    first_id = first.data["record_id"]
    second = station.start(3.0, serial="SN-00042")
    assert second.data["record_id"] != first_id
    assert open_record(station).unit_serial == "SN-00042"
    stored = {record.id: record for record in station.records.load_all()}
    assert len(stored) == 2
    assert len(stored[str(first_id)].entries) == 1  # the abandoned unit kept its check
    abandoned = [line["abandoned_record_id"] for line in station.actions("verify.start_unit")]
    assert abandoned == [None, first_id]


# --- sealing ----------------------------------------------------------------


def test_seal_requires_every_step_to_have_an_entry(station: Station) -> None:
    station.start(1.0)
    station.check(STEM_STEP, 2.0)
    refused = station.run(verify_skills.SEAL_SKILL, 3.0)
    assert refused.ok is False
    assert GASKET_STEP.id in refused.summary
    assert BOLT_STEP.id in refused.summary
    assert STEM_STEP.id not in refused.summary
    assert open_record(station).sealed is False

    station.check(GASKET_STEP, 4.0)
    station.check(BOLT_STEP, 5.0)
    sealed = station.run(verify_skills.SEAL_SKILL, 6.0)
    assert sealed.ok is True
    assert open_record(station).sealed is True


def test_missing_seal_secret_refuses_to_seal_and_says_why(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """An uncommissioned desk still verifies; it just cannot sign."""
    station = Station(tmp_path, desk, seal_secret=None)
    assert station.service.can_seal is False
    station.start(1.0)
    for index, step in enumerate(PROCEDURE.steps):
        assert station.check(step, 2.0 + index).ok is True
    refused = station.run(verify_skills.SEAL_SKILL, 6.0)
    assert refused.ok is False
    assert refused.summary == NO_SEAL_SECRET
    assert "SPATIAL_VERIFY_SEAL_SECRET" in refused.summary
    assert open_record(station).sealed is False
    assert len(open_record(station).entries) == 3


def test_full_unit_run_end_to_end(station: Station) -> None:
    """Start, three correct steps, seal, reload from the store, check the signature."""
    station.start(1.0)
    for index, step in enumerate(PROCEDURE.steps):
        result = station.check(step, 2.0 + index)
        assert result.data["outcome"] == Outcome.PASS.value, step.id
        assert station.service.may_advance(step) is None, step.id
    sealed = station.run(verify_skills.SEAL_SKILL, 6.0)
    assert sealed.ok is True
    assert sealed.data["overall"] == Outcome.PASS.value
    assert sealed.data["entries"] == 3
    assert sealed.data["machine_pass"] == 3
    assert sealed.data["operator_resolved"] == 0

    reloaded = station.records.load(str(sealed.data["record_id"]))
    assert reloaded.sealed is True
    assert verify_seal(reloaded, SEAL_SECRET) is True
    assert verify_seal(reloaded, b"another station's key entirely") is False
    assert reloaded.summary().overall is Outcome.PASS
    assert reloaded.procedure_digest == procedure_digest(PROCEDURE)
    assert reloaded.station_id == STATION_ID
    assert all(isinstance(entry.verdict.decider, MachineDecider) for entry in reloaded.entries)
    assert [entry.step_ordinal for entry in reloaded.entries] == [1, 2, 3]


def test_full_unit_run_with_a_wrong_action(tmp_path: Path, desk: FakeDesk) -> None:
    """Three bolts where four belong: an approver may sign it off, and the record still says FAIL."""
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0).data["outcome"] == Outcome.PASS.value
    assert station.check(GASKET_STEP, 3.0).data["outcome"] == Outcome.PASS.value
    wrong = station.check(BOLT_STEP, 4.0, objects=bolts(3))
    assert wrong.data["outcome"] == Outcome.FAIL.value
    assert station.service.may_advance(BOLT_STEP) is not None

    assert station.run(
        verify_skills.RESOLVE_SKILL,
        5.0,
        step_id=BOLT_STEP.id,
        outcome=Outcome.PASS.value,
        note="Fourth bolt fitted from the far side of the bench, off camera.",
    ).ok is True
    assert station.service.may_advance(BOLT_STEP) is None

    sealed = station.run(verify_skills.SEAL_SKILL, 6.0)
    assert sealed.ok is True
    assert sealed.data["entries"] == 4
    assert sealed.data["fail"] == 1
    assert sealed.data["operator_resolved"] == 1
    assert sealed.data["machine_pass"] == 2
    # The claim: a resolved failure is still a failure in the record.
    assert sealed.data["overall"] == Outcome.FAIL.value
    reloaded = station.records.load(str(sealed.data["record_id"]))
    assert verify_seal(reloaded, SEAL_SECRET) is True
    assert reloaded.summary().overall is Outcome.FAIL
    assert len(reloaded.entries_for(BOLT_STEP.id)) == 2


def test_a_state_transition_is_judged_over_the_world_timeline(
    tmp_path: Path, desk: FakeDesk, evidence: EvidenceStore
) -> None:
    """A step whose verdict is about a sequence, recorded through the real gateway.

    The same bench, judged twice. First the operator fits the stem and takes their hand away,
    and the check passes. Then the desk sees the region released again — the part was held for
    the camera and then removed — and the same step, with the same pixels in front of it,
    fails. Both verdicts are in the record: which one the desk gave depends on nothing but the
    history, which is the whole claim of the temporal verifier.
    """
    desk.load(TEMPORAL_PROCEDURE)
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)
    desk.step_started_at_s = 1.0
    for kind, at_s in (
        (EventKind.region_released, 2.0),
        (EventKind.hand_entered, 2.5),
        (EventKind.region_occupied, 3.0),
        (EventKind.hand_left, 3.5),
    ):
        desk.timeline.append(TimelineEvent(kind=kind, at_s=at_s, region_id=WHOLE_DESK))

    installed = station.check(INSTALL_STEP, 5.0, objects=(rect_to_bounds(STEM_REGION),))
    assert installed.ok is True
    assert installed.data["outcome"] == Outcome.PASS.value
    passed = latest(station, INSTALL_STEP.id)
    assert isinstance(passed.decider, MachineDecider)
    assert passed.decider.verifier == "temporal"
    assert passed.measurement is not None
    assert passed.measurement.unit == "state"
    assert passed.measurement.value == 2.0

    # What an auditor is handed for a temporal verdict is the window, not a picture of a desk
    # that looked correct in every frame.
    assert passed.evidence_hash is not None
    window = json.loads(evidence.load(passed.evidence_hash))
    assert [entry["kind"] for entry in window] == [
        EventKind.region_released.value,
        EventKind.hand_entered.value,
        EventKind.region_occupied.value,
        EventKind.hand_left.value,
    ]

    # Now the part comes off again, and the desk sees it go.
    desk.timeline.append(
        TimelineEvent(kind=EventKind.region_released, at_s=4.0, region_id=WHOLE_DESK)
    )
    removed = station.check(INSTALL_STEP, 6.0, objects=(rect_to_bounds(STEM_REGION),))
    assert removed.ok is True
    assert removed.data["outcome"] == Outcome.FAIL.value
    failed = latest(station, INSTALL_STEP.id)
    assert failed.measurement is not None
    assert failed.measurement.value == 3.0
    assert station.service.may_advance(INSTALL_STEP) is not None

    # Two entries for one step: the rework is the record, and neither verdict was edited away.
    record = open_record(station)
    assert len(record.entries_for(INSTALL_STEP.id)) == 2
    assert [entry.verdict.outcome for entry in record.entries_for(INSTALL_STEP.id)] == [
        Outcome.PASS,
        Outcome.FAIL,
    ]
    # And with no history at all the same step is a refusal, not a pass — so the verdicts
    # above came from the events and not from the step being easy.
    quiet = Station(tmp_path / "quiet", desk, role=Role.approver)
    desk.timeline = Timeline()
    quiet.start(1.0)
    silent = quiet.check(INSTALL_STEP, 5.0, objects=(rect_to_bounds(STEM_REGION),))
    assert silent.data["outcome"] == Outcome.UNCERTAIN.value
    assert latest(quiet, INSTALL_STEP.id).reason is UncertainReason.not_yet_observed


def test_the_reference_procedure_runs_end_to_end_and_the_record_seals(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """The Stage 5 reference procedure, nine steps, judged and signed.

    Until Task 10 this test asserted the opposite: step 4 of `valve-assembly.json` is a
    `state_transition`, nothing judged that kind, and `verify.check` refused the step and left
    a gap the seal would not sign. `TemporalVerifier` closed the last entry in
    `PENDING_KINDS`, so every step now gets an entry and the record can be sealed — which is
    the Stage 5.5 → 6A gate, asserted rather than described.

    What the desk *says* about step 4 is still an `UNCERTAIN`, and honestly so: the step
    authors no `region_mm`, the `stem` part carries no marker, so there is nowhere on this
    bench to look. The decider is what proves the registry wiring — `temporal` reached the
    step, and then the base class's four questions refused it.
    """
    reference = load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))
    desk.load(reference)
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)

    outcomes = run_reference(station, reference, body=REFERENCE_BODY)
    assert outcomes == REFERENCE_CORRECT

    record = open_record(station)
    assert [entry.step_ordinal for entry in record.entries] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert len(record.entries) == len(reference.steps) == 9

    # Step 4 reached the temporal verifier, and was refused for a reason about this bench.
    stem = latest(station, reference.step(4).id)
    assert isinstance(stem.decider, MachineDecider)
    assert stem.decider.verifier == "temporal"
    assert stem.outcome is Outcome.UNCERTAIN
    assert stem.reason is UncertainReason.part_not_localisable

    sealed = station.run(verify_skills.SEAL_SKILL, 20.0)
    assert sealed.ok is True
    assert sealed.data["entries"] == 9
    # Nothing here is a FAIL, and nothing was signed by a person, so the record's own verdict
    # is the refusal it is made of.
    assert sealed.data["fail"] == 0
    assert sealed.data["operator_resolved"] == 0
    assert sealed.data["machine_pass"] == 1
    assert sealed.data["overall"] == Outcome.UNCERTAIN.value

    reloaded = station.records.load(str(sealed.data["record_id"]))
    assert reloaded.sealed is True
    assert verify_seal(reloaded, SEAL_SECRET) is True
    assert verify_seal(reloaded, b"another station's key entirely") is False
    assert reloaded.summary().overall is Outcome.UNCERTAIN
    assert reloaded.procedure_digest == procedure_digest(reference)
    assert [entry.step_ordinal for entry in reloaded.entries] == [1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_the_reference_procedure_records_a_failure_and_still_seals(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """The same nine steps with the body missing: step 1 fails, and the record says so.

    The paired half of the run above. The only difference is an empty patch of bench where the
    valve body belongs, so the step that changes verdict is the only step this desk can judge
    at all — everything else was already an honest refusal and stays one.
    """
    reference = load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))
    desk.load(reference)
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)

    outcomes = run_reference(station, reference, body=())
    assert outcomes[0] == (1, Outcome.FAIL, None)
    assert outcomes[1:] == REFERENCE_CORRECT[1:]
    assert station.service.may_advance(reference.step(1)) is not None

    sealed = station.run(verify_skills.SEAL_SKILL, 20.0)
    assert sealed.ok is True
    assert sealed.data["entries"] == 9
    assert sealed.data["fail"] == 1
    assert sealed.data["machine_pass"] == 0
    assert sealed.data["overall"] == Outcome.FAIL.value

    reloaded = station.records.load(str(sealed.data["record_id"]))
    assert verify_seal(reloaded, SEAL_SECRET) is True
    assert reloaded.summary().overall is Outcome.FAIL
    assert [entry.step_ordinal for entry in reloaded.entries] == [1, 2, 3, 4, 5, 6, 7, 8, 9]


# --- the server's step window ------------------------------------------------


class StubController:
    """Enough of `GuidanceController` for `note_step_progress`: which step is showing."""

    def __init__(self) -> None:
        self.current_step: ProcedureStep | None = None


class StubWorld:
    """Enough of `SpatialWorld`: the one bounded buffer a temporal verdict is read from."""

    def __init__(self) -> None:
        self.timeline = Timeline()


class StubContext:
    """Enough of `ServerContext` for the same. Four attributes, and no camera."""

    def __init__(self) -> None:
        self.guidance = GuidanceRuntime(controller=cast("GuidanceController", StubController()))
        self.verify = VerifyRuntime()
        self.world = StubWorld()
        # A desk with no pilot running, which is what `pilot_metrics` answers by default. This
        # test is about the step window; `tests/test_stage6a_pilot_emission.py` is about what a
        # station with telemetry on writes, and sets this.
        self.pilot_metrics: MetricsSink | None = None

    def show(self, step: ProcedureStep | None) -> None:
        controller = cast(StubController, self.guidance.controller)
        controller.current_step = step


def test_the_server_stamps_the_step_window_once_per_step() -> None:
    """`note_step_progress` runs every perception cycle and must only act on a change.

    Stamping on every cycle would make the window a few hundred milliseconds long, and every
    transition the operator actually performed would fall outside it — a temporal check would
    then be `UNCERTAIN(not_yet_observed)` forever, which reads as "the desk is watching" and
    is not.
    """
    stub = StubContext()
    context = cast("ServerContext", stub)

    # No procedure: nothing to stamp, and nothing on the timeline to explain.
    note_step_progress(context, 10.0)
    assert stub.verify.step_started_at_s == 0.0
    assert stub.verify.step_started_for is None
    assert len(stub.world.timeline) == 0

    stub.show(STEM_STEP)
    note_step_progress(context, 20.0)
    assert stub.verify.step_started_at_s == 20.0
    assert stub.verify.step_started_for == STEM_STEP.id
    assert len(stub.world.timeline) == 1

    # Nine more cycles on the same step: the window keeps its start.
    for cycle in range(9):
        note_step_progress(context, 21.0 + cycle)
    assert stub.verify.step_started_at_s == 20.0
    assert len(stub.world.timeline) == 1

    stub.show(GASKET_STEP)
    note_step_progress(context, 40.0)
    assert stub.verify.step_started_at_s == 40.0
    assert stub.verify.step_started_for == GASKET_STEP.id
    assert len(stub.world.timeline) == 2

    events = stub.world.timeline.window(0.0, 100.0)
    assert [event.kind for event in events] == [EventKind.step_started] * 2
    assert [event.step_id for event in events] == [STEM_STEP.id, GASKET_STEP.id]
    assert [event.at_s for event in events] == [20.0, 40.0]
    # A step boundary carries no region, so it never lands inside a temporal window itself:
    # `presence_history` would otherwise read a `KeyError` off it or, worse, a presence.
    assert [event.region_id for event in events] == [None, None]
    assert stub.world.timeline.for_region(WHOLE_DESK, since_s=0.0) == ()

    # And putting the desk back to no procedure clears the stamp rather than leaving the
    # previous step's window open under a step nobody is standing in front of.
    stub.show(None)
    note_step_progress(context, 50.0)
    assert stub.verify.step_started_for is None
    assert stub.verify.step_started_at_s == 50.0
    assert len(stub.world.timeline) == 2
