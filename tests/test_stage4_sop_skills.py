"""Stage 4 Task 4: the skills that answer "next step".

Every step here goes through the real gateway rather than the handlers directly,
because the claims worth testing are gateway claims: that a licence without
`sop.advance` refuses the same request an operator's licence allows, and that undo
puts the procedure back by *re-authorising a reversal* rather than by remembering
where it was.

The fake host is a list and an index, so a test that passes because the SOP runner
happened to be in a convenient state cannot happen. The real adapter over
`SOPWorkflowController` has its own test at the bottom.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai.applications.workflow import SOPWorkflowController
from ai.models import SOPWorkflowRequest
from apps.spatial_server.do_runtime import WorkflowProcedureHost
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.history import UndoBroker
from core.do.brokers.procedure import ProcedureBroker, ProcedureHost, ProcedureView
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import NothingToUndo, UndoJournal

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
STEPS = ("Clamp the fixture", "Torque to 38 Nm", "Photograph the seal")


class FakeProcedureHost:
    """A list and an index. Nothing here can succeed by accident."""

    def __init__(self, steps: tuple[str, ...] = STEPS) -> None:
        self._steps = steps
        self._index = 0
        self._paused = False

    def view(self) -> ProcedureView | None:
        if not self._steps:
            return None
        return ProcedureView(
            stage="paused" if self._paused else "active",
            title="Seal replacement",
            step_index=self._index,
            step_count=len(self._steps),
            instruction=self._steps[self._index],
        )

    def advance(self) -> bool:
        if self._index + 1 >= len(self._steps):
            return False
        self._index += 1
        return True

    def go_back(self) -> bool:
        if self._index == 0:
            return False
        self._index -= 1
        return True

    def pause(self) -> bool:
        if self._paused:
            return False
        self._paused = True
        return True

    def resume(self) -> bool:
        if not self._paused:
            return False
        self._paused = False
        return True


def credentials(role: Role) -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A gateway with a procedure broker and nothing else that can move a step."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        host: ProcedureHost | None = None,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        role: Role = Role.operator,
    ) -> None:
        self.host = host if host is not None else FakeProcedureHost()
        self.broker = ProcedureBroker(self.host)
        self.journal = UndoJournal()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        registry = SkillRegistry()
        register_builtin_skills(registry)
        self.registry = registry
        brokers: dict[str, ResourceBroker] = {
            "procedure": self.broker,
            "undo": UndoBroker(self.journal),
        }
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            registry,
            PolicyEngine(registry, licensed=licensed),
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def run(self, skill: str, at_s: float = 1.0) -> tuple[bool, str, object]:
        result = self.gateway.execute(self.wire, SkillRequest(skill=skill), at_s)
        return result.ok, result.summary, result.data.get("step_index")

    def sign_in_again(self, at_s: float = 0.0) -> str:
        session = self.gateway.login("who", SECRET, at_s)
        _, wire = self.gateway.issue_token(session.id, at_s)
        return wire


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_describe_reads_the_current_step_out(desk: Desk) -> None:
    ok, summary, index = desk.run("sop.describe")
    assert ok is True
    assert index == 0
    assert summary == "Step 1 of 3: Clamp the fixture"


def test_advance_moves_one_step_and_no_further(desk: Desk) -> None:
    ok, _summary, index = desk.run("sop.advance")
    assert ok is True
    assert index == 1
    result = desk.gateway.execute(desk.wire, SkillRequest(skill="sop.describe"), 2.0)
    assert result.data["step_count"] == 3
    assert result.data["step_index"] == 1
    assert result.data["instruction"] == "Torque to 38 Nm"


def test_advancing_past_the_end_is_a_refusal_with_a_reason(desk: Desk) -> None:
    for at_s in (1.0, 2.0):
        assert desk.run("sop.advance", at_s)[0] is True
    ok, summary, index = desk.run("sop.advance", 3.0)
    assert ok is False
    assert "no next step" in summary
    assert index == 2  # and it did not creep forward on the way to refusing
    assert desk.run("sop.describe", 4.0)[2] == 2


def test_advance_then_undo_returns_to_the_previous_step(desk: Desk) -> None:
    assert desk.run("sop.advance", 1.0)[2] == 1
    undone = desk.gateway.undo(desk.wire, 2.0)
    assert undone.ok is True
    assert undone.data["step_index"] == 0
    assert desk.run("sop.describe", 3.0)[2] == 0
    lines = desk.audit.read_all()
    executed = [line["skill"] for line in lines if line.get("event") == "execute"]
    assert executed == ["sop.advance", "sop.go_back", "sop.describe"]
    undo_lines = [line for line in lines if line.get("event") == "undo"]
    assert len(undo_lines) == 1
    assert undo_lines[0]["reversal_skill"] == "sop.go_back"
    assert undo_lines[0]["allowed"] is True


def test_a_reversal_is_not_itself_undoable(desk: Desk) -> None:
    desk.run("sop.advance", 1.0)
    desk.gateway.undo(desk.wire, 2.0)
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 3.0)


def test_pause_and_resume_reverse_each_other(desk: Desk) -> None:
    ok, _summary, _index = desk.run("sop.pause", 1.0)
    assert ok is True
    assert desk.run("sop.pause", 2.0)[0] is False  # already paused
    resumed = desk.gateway.undo(desk.wire, 3.0)
    assert resumed.ok is True
    assert resumed.data["stage"] == "active"
    # And resuming an already-running procedure refuses rather than pretending.
    assert desk.run("sop.resume", 4.0)[0] is False


def test_sop_skills_need_the_sop_advance_capability(tmp_path: Path) -> None:
    without = Desk(
        tmp_path / "without",
        licensed=frozenset(EVERY_CAPABILITY - {Capability.sop_advance}),
    )
    refused = without.gateway.execute(without.wire, SkillRequest(skill="sop.advance"), 1.0)
    assert refused.ok is False
    assert "sop.advance" in refused.summary
    assert without.run("sop.describe", 2.0)[2] is None  # the read is refused too

    allowed = Desk(tmp_path / "with", licensed=EVERY_CAPABILITY)
    granted = allowed.gateway.execute(allowed.wire, SkillRequest(skill="sop.advance"), 1.0)
    assert granted.ok is True
    assert granted.data["step_index"] == 1


def test_no_sop_skill_is_consequential_or_prohibited(desk: Desk) -> None:
    specs = [spec for spec in desk.registry.specs() if spec.name.startswith("sop.")]
    assert len(specs) == 5
    assert {spec.name for spec in specs} == {
        "sop.describe",
        "sop.advance",
        "sop.go_back",
        "sop.pause",
        "sop.resume",
    }
    for spec in specs:
        assert spec.tier in {RiskTier.info, RiskTier.reversible}, spec.name
        assert spec.capabilities == frozenset({Capability.sop_advance}), spec.name
        if spec.tier is RiskTier.reversible:
            assert spec.reverser is not None, spec.name


def test_the_procedure_broker_is_session_independent(desk: Desk) -> None:
    """One desk, one procedure. A second operator sees the same step."""
    other = desk.sign_in_again(1.0)
    desk.run("sop.advance", 2.0)
    seen_by_other = desk.gateway.execute(other, SkillRequest(skill="sop.describe"), 3.0)
    assert seen_by_other.data["step_index"] == 1
    desk.broker.forget(desk.session.id)
    still_there = desk.gateway.execute(other, SkillRequest(skill="sop.describe"), 4.0)
    assert still_there.data["step_index"] == 1
    assert still_there.data["instruction"] == "Torque to 38 Nm"


def test_describe_is_readable_with_no_sop_loaded(tmp_path: Path) -> None:
    desk = Desk(tmp_path, host=FakeProcedureHost(steps=()))
    for skill in ("sop.describe", "sop.advance", "sop.go_back", "sop.pause", "sop.resume"):
        result = desk.gateway.execute(desk.wire, SkillRequest(skill=skill), 1.0)
        assert result.ok is False, skill
        assert "No procedure is loaded" in result.summary, skill
    # Nothing was recorded as reversible, so there is nothing to undo either.
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 2.0)


def test_a_desk_with_no_procedure_broker_refuses_readably(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    # Reaching into the gateway is the point: this is the misconfigured-desk case.
    desk.gateway._brokers = {}
    result = desk.gateway.execute(desk.wire, SkillRequest(skill="sop.describe"), 1.0)
    assert result.ok is False
    assert "no procedure broker" in result.summary


def test_the_real_workflow_host_steps_the_sop_runner() -> None:
    controller = SOPWorkflowController()
    host = WorkflowProcedureHost(controller)
    assert host.view() is None  # nothing loaded
    assert host.advance() is False

    controller.load(SOPWorkflowRequest(title="Seal", sop="Clamp; Torque; Photograph"))
    loaded = host.view()
    assert loaded is not None
    assert (loaded.stage, loaded.step_index, loaded.step_count) == ("ready", 0, 3)

    assert host.advance() is True  # "next step" starts a loaded procedure
    started = host.view()
    assert started is not None
    assert (started.stage, started.step_index, started.instruction) == ("active", 0, "Clamp")
    assert host.go_back() is False  # first step has nothing before it

    assert host.advance() is True
    assert host.advance() is True
    third = host.view()
    assert third is not None
    assert (third.step_index, third.instruction) == (2, "Photograph")
    # The runner's only move past the last step is `completed`, which it cannot roll
    # back, so a reversible skill must refuse it.
    assert host.advance() is False
    assert host.view() == third

    assert host.pause() is True
    assert host.pause() is False
    assert host.resume() is True
    assert host.resume() is False
    assert host.go_back() is True
    stepped_back = host.view()
    assert stepped_back is not None
    assert stepped_back.step_index == 1
