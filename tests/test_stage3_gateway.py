"""Stage 3 Task 8: the gateway is the only way in.

The assertions worth reading twice are the negative ones: a denied request never
reaches its handler, a handler cannot reach the minter, a confirmation works once,
and a delete touches exactly one file. Each of those is a thing this system claims
in prose elsewhere; here it either holds or the test fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.files import FileBroker
from core.do.brokers.history import UndoBroker
from core.do.brokers.surface import PanelView, SurfaceBroker
from core.do.gateway import DoGateway, monotonic_s
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"


class FakePanelHost:
    """Stands in for `PlanarSurfaceController`: one dict, no projector."""

    def __init__(self) -> None:
        self._panels: dict[str, PanelView] = {
            "sop": PanelView(id="sop", label="SOP", visible=True, bounds_m=(0.1, 0.2, 0.3, 0.2)),
            "parts": PanelView(
                id="parts", label="Parts", visible=False, bounds_m=(0.5, 0.6, 0.2, 0.1)
            ),
        }
        self.refusals = 0

    def panels(self) -> tuple[PanelView, ...]:
        return tuple(self._panels[key] for key in sorted(self._panels))

    def set_visible(self, panel_id: str, visible: bool) -> bool:
        panel = self._panels.get(panel_id)
        if panel is None:
            self.refusals += 1
            return False
        self._panels[panel_id] = panel.model_copy(update={"visible": visible})
        return True

    def set_position(self, panel_id: str, x_m: float, y_m: float) -> bool:
        panel = self._panels.get(panel_id)
        if panel is None:
            self.refusals += 1
            return False
        bounds = panel.bounds_m
        self._panels[panel_id] = panel.model_copy(
            update={"bounds_m": (x_m, y_m, bounds[2], bounds[3])}
        )
        return True


class Desk:
    """A whole gateway with its collaborators, assembled the way the server will."""

    def __init__(self, tmp_path: Path, *, journal: UndoJournal | None = None) -> None:
        self.root = tmp_path / "files"
        self.root.mkdir(parents=True)
        (self.root / "notes.txt").write_text("first", encoding="utf-8")
        (self.root / "torque.txt").write_text("38 Nm", encoding="utf-8")
        self.host = FakePanelHost()
        self.files = FileBroker(self.root)
        self.surface = SurfaceBroker(self.host)
        self.journal = journal or UndoJournal()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.registry = SkillRegistry()
        register_builtin_skills(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=EVERY_CAPABILITY)
        self.minter = TokenMinter(TOKEN_SECRET)
        brokers: dict[str, ResourceBroker] = {
            "files": self.files,
            "surface": self.surface,
            "undo": UndoBroker(self.journal),
        }
        # Held rather than inlined: the store is what announces a session ending, and two
        # tests below drive an ending the gateway has no method for — expiry and revocation
        # are things that happen *to* a session, not verbs a caller invokes.
        self.sessions = SessionStore(credentials(Role.approver))
        self.gateway = DoGateway(
            self.sessions,
            self.minter,
            self.registry,
            self.policy,
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def file_handle(self, name: str) -> str:
        for handle in self.files.surface(self.session.id):
            if handle.display_name == name:
                return handle.id
        raise AssertionError(f"no handle for {name}")

    def panel_handle(self, label: str) -> str:
        for handle_id, panel in self.surface.surface(self.session.id):
            if panel.label == label:
                return handle_id
        raise AssertionError(f"no handle for {label}")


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


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_an_info_skill_runs_and_is_audited(desk: Desk) -> None:
    result = desk.gateway.execute(desk.wire, SkillRequest(skill="files.list"), 1.0)
    assert result.ok is True
    assert result.data["files"] is not None
    listed = desk.audit.read_all()
    executions = [line for line in listed if line.get("event") == "execute"]
    assert len(executions) == 1
    assert executions[0]["allowed"] is True
    assert executions[0]["tier"] == "info"


def test_a_denied_request_never_reaches_its_handler(desk: Desk) -> None:
    """The handler would raise if called; the denial has to come first."""

    def explode(context: SkillContext, request: SkillRequest) -> SkillResult:
        raise AssertionError("a denied request reached its handler")

    desk.registry.register(
        SkillSpec(
            name="test.tripwire",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.admin_configure}),
            argument_schema={},
            handler=explode,
            description="never runs",
        )
    )
    result = desk.gateway.execute(desk.wire, SkillRequest(skill="test.tripwire"), 1.0)
    assert result.ok is False
    assert "admin.configure" in result.summary


def test_a_handler_cannot_reach_the_minter_the_registry_or_the_policy(desk: Desk) -> None:
    seen: list[SkillContext] = []

    def peek(context: SkillContext, request: SkillRequest) -> SkillResult:
        seen.append(context)
        return SkillResult(ok=True, summary="looked around")

    desk.registry.register(
        SkillSpec(
            name="test.peek",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.surface_read}),
            argument_schema={},
            handler=peek,
            description="inspects its context",
        )
    )
    assert desk.gateway.execute(desk.wire, SkillRequest(skill="test.peek"), 1.0).ok is True
    assert len(seen) == 1
    assert set(vars(seen[0])) == {"session", "brokers", "audit", "now_s"}
    assert set(seen[0].brokers) == {"files", "surface", "undo"}
    for forbidden in ("minter", "registry", "policy", "gateway", "sessions"):
        assert not hasattr(seen[0], forbidden)


def test_a_write_needs_a_confirmation_and_then_happens(desk: Desk) -> None:
    handle_id = desk.file_handle("notes.txt")
    request = SkillRequest(
        skill="files.write", arguments={"handle_id": handle_id, "text": "second"}
    )
    refused = desk.gateway.execute(desk.wire, request, 1.0)
    assert refused.ok is False
    assert (desk.root / "notes.txt").read_text(encoding="utf-8") == "first"
    confirmation_id = desk.gateway.request_confirmation(desk.session.id, request, 2.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    accepted = desk.gateway.execute(desk.wire, confirmed, 3.0)
    assert accepted.ok is True
    assert accepted.data["size_bytes"] == 6
    assert (desk.root / "notes.txt").read_text(encoding="utf-8") == "second"


def test_a_confirmation_works_exactly_once(desk: Desk) -> None:
    handle_id = desk.file_handle("notes.txt")
    request = SkillRequest(
        skill="files.write", arguments={"handle_id": handle_id, "text": "again"}
    )
    confirmation_id = desk.gateway.request_confirmation(desk.session.id, request, 1.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    assert desk.gateway.execute(desk.wire, confirmed, 2.0).ok is True
    second = desk.gateway.execute(desk.wire, confirmed, 3.0)
    assert second.ok is False
    assert "confirmation" in second.summary
    assert (desk.root / "notes.txt").read_text(encoding="utf-8") == "again"


def test_a_confirmation_is_bound_to_the_request_it_was_given_for(desk: Desk) -> None:
    first = desk.file_handle("notes.txt")
    other = desk.file_handle("torque.txt")
    request = SkillRequest(skill="files.write", arguments={"handle_id": first, "text": "x"})
    confirmation_id = desk.gateway.request_confirmation(desk.session.id, request, 1.0)
    smuggled = SkillRequest(
        skill="files.write",
        arguments={"handle_id": other, "text": "x"},
        confirmation_id=confirmation_id,
    )
    assert desk.gateway.execute(desk.wire, smuggled, 2.0).ok is False
    assert (desk.root / "torque.txt").read_text(encoding="utf-8") == "38 Nm"


def test_describe_hides_the_skills_this_session_cannot_use(tmp_path: Path) -> None:
    approver_desk = Desk(tmp_path / "approver")
    operator_desk = Desk(tmp_path / "operator")
    operator_desk.gateway = DoGateway(
        SessionStore(credentials(Role.operator)),
        operator_desk.minter,
        operator_desk.registry,
        operator_desk.policy,
        {"files": operator_desk.files, "surface": operator_desk.surface},
        operator_desk.audit,
        operator_desk.journal,
    )
    operator_session = operator_desk.gateway.login("who", SECRET, 0.0)
    operator_names = {
        spec.name for spec in operator_desk.gateway.describe(operator_session.id, 1.0)
    }
    approver_names = {
        spec.name for spec in approver_desk.gateway.describe(approver_desk.session.id, 1.0)
    }
    assert "files.write" in operator_names
    assert "files.delete" not in operator_names
    assert "files.delete" in approver_names
    assert operator_names < approver_names


def test_a_delete_removes_exactly_one_file(desk: Desk) -> None:
    handle_id = desk.file_handle("torque.txt")
    request = SkillRequest(skill="files.delete", arguments={"handle_id": handle_id})
    confirmation_id = desk.gateway.request_confirmation(desk.session.id, request, 1.0)
    result = desk.gateway.execute(
        desk.wire, request.model_copy(update={"confirmation_id": confirmation_id}), 2.0
    )
    assert result.ok is True
    remaining = sorted(path.name for path in desk.root.iterdir())
    assert remaining == ["notes.txt"]


def test_ten_denials_leave_ten_audit_lines(desk: Desk) -> None:
    for index in range(10):
        result = desk.gateway.execute(
            desk.wire, SkillRequest(skill=f"files.nope{index}"), 1.0 + index
        )
        assert result.ok is False
    denials = [
        line
        for line in desk.audit.read_all()
        if line.get("event") == "execute" and line["allowed"] is False
    ]
    assert len(denials) == 10
    assert {line["skill"] for line in denials} == {f"files.nope{i}" for i in range(10)}


def test_a_handler_failure_is_a_refusal_not_a_crash(desk: Desk) -> None:
    result = desk.gateway.execute(
        desk.wire, SkillRequest(skill="files.read", arguments={"handle_id": "invented"}), 1.0
    )
    assert result.ok is False
    assert "failed" in result.summary
    failures = [line for line in desk.audit.read_all() if line.get("event") == "skill_failed"]
    assert len(failures) == 1
    assert failures[0]["allowed"] is False


def test_a_dead_session_raises_rather_than_refusing(desk: Desk) -> None:
    from core.do.session import SessionExpired

    desk.gateway.logout(desk.session.id, 1.0)
    with pytest.raises(SessionExpired):
        desk.gateway.execute(desk.wire, SkillRequest(skill="files.list"), 2.0)


def test_logout_forgets_every_handle_this_session_held(desk: Desk) -> None:
    desk.file_handle("notes.txt")
    desk.panel_handle("SOP")
    assert desk.files.handle_count(desk.session.id) == 2
    assert desk.surface.handle_count(desk.session.id) == 2
    desk.gateway.logout(desk.session.id, 1.0)
    assert desk.files.handle_count(desk.session.id) == 0
    assert desk.surface.handle_count(desk.session.id) == 0


#: Past the default idle timeout (1800 s) and inside the default TTL, so what expires the
#: session below is the unattended-desk clock — the one that protects a shared bench.
_IDLE_PAST_S = 2_000.0


def test_an_expired_session_forgets_every_handle_it_held(desk: Desk) -> None:
    """The sibling of the logout case, and the one nobody was doing.

    Only `logout` ever reached a broker, so a session that merely timed out left every
    handle it had minted alive for the life of the process: the store forgot the session
    and nothing forgot the session's things. Two handles before and zero after — an
    assertion that only counted afterwards would pass on a broker that never minted one.
    """
    from core.do.session import SessionExpired

    desk.file_handle("notes.txt")
    desk.panel_handle("SOP")
    assert desk.files.handle_count(desk.session.id) == 2
    assert desk.surface.handle_count(desk.session.id) == 2

    with pytest.raises(SessionExpired):
        desk.gateway.session(desk.session.id, _IDLE_PAST_S)

    assert desk.files.handle_count(desk.session.id) == 0
    assert desk.surface.handle_count(desk.session.id) == 0
    ended = [line for line in desk.audit.read_all() if line.get("event") == "session_ended"]
    assert len(ended) == 1
    # The reason, because an expiry and a sign-out are two different facts about a desk.
    assert ended[0]["reason"] == "expired"
    assert ended[0]["session_id"] == desk.session.id


def test_a_session_is_torn_down_once_however_often_a_dead_id_is_offered(desk: Desk) -> None:
    """Exactly once. A teardown per rejected request would fill the audit with one session."""
    from core.do.session import SessionExpired

    desk.file_handle("notes.txt")
    for attempt in range(4):
        with pytest.raises(SessionExpired):
            desk.gateway.session(desk.session.id, _IDLE_PAST_S + attempt)
    ended = [line for line in desk.audit.read_all() if line.get("event") == "session_ended"]
    assert len(ended) == 1


def test_revoking_a_principals_credential_forgets_its_handles(desk: Desk) -> None:
    """A rotation mid-shift releases what those sessions held, and says that is why."""
    # Two, because listing the root mints a handle per file and the root holds two.
    desk.file_handle("notes.txt")
    assert desk.files.handle_count(desk.session.id) == 2
    assert desk.sessions.revoke_all("who", 3.0) == 1
    assert desk.files.handle_count(desk.session.id) == 0
    ended = [line for line in desk.audit.read_all() if line.get("event") == "session_ended"]
    assert len(ended) == 1
    assert ended[0]["reason"] == "credential_revoked"


def test_a_store_refuses_a_second_teardown(desk: Desk) -> None:
    """Two teardowns over one store would each believe they had released everything."""
    from core.do.gateway import SessionTeardown

    second = SessionTeardown({}, desk.policy, desk.journal, desk.audit)
    with pytest.raises(RuntimeError):
        desk.sessions.notify(second)


def test_a_rationale_is_recorded_and_labelled(desk: Desk) -> None:
    rationale = UntrustedText(
        value="the operator said to", source=UntrustedSource.language_model
    )
    desk.gateway.execute(
        desk.wire, SkillRequest(skill="files.list", rationale=rationale), 1.0
    )
    line = next(entry for entry in desk.audit.read_all() if entry.get("event") == "execute")
    assert line["rationale"] == "the operator said to"
    assert line["rationale_source"] == "language_model"


def test_no_skill_launches_a_process_through_the_gateway(desk: Desk) -> None:
    """The process broker exists, but no built-in skill is wired to it."""
    assert "process" not in set(desk.registry.names())
    for spec in desk.registry.specs():
        assert "process" not in spec.name
    assert Capability.process_launch not in {
        capability for spec in desk.registry.specs() for capability in spec.capabilities
    }


def test_the_injected_clock_is_a_real_monotonic_reading() -> None:
    first = monotonic_s()
    second = monotonic_s()
    assert first > 0.0
    assert second >= first
    assert second - first < 1.0
