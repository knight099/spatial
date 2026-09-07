"""Stage 10 Task 5: windows, applications, and the process gate opened on purpose.

The gate assertion here is the one that matters. Since Stage 3 this repository has had
`Capability.process_launch`, a `ProcessBroker` that can spawn a fixed argv, and *no skill that
declared the capability* — so no request could reach it. This stage registers one, and the test
below enumerates every skill every group in the tree registers to assert it is still exactly one,
by name, at `consequential`, in a package no industrial artefact contains.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from core.agent import skills as agent_skills
from core.cast import skills as cast_skills
from core.computer.apps import (
    CLOSE_SKILL,
    FOCUS_SKILL,
    LAUNCH_SKILL,
    LIST_SKILL,
    NO_CONFIRMATION,
    NOT_PERMITTED,
    UNKNOWN_APPLICATION,
    UNKNOWN_WINDOW,
    AppBroker,
    FakeWindows,
    focus_window,
    reauthorise,
)
from core.computer.apps import register as register_apps
from core.computer.models import WindowInfo, screen_text
from core.computer.pointer import register as register_pointer
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.process import ProcessAlias, ProcessBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.editions.manifest import INDUSTRIAL
from core.guidance import skills as guidance_skills
from core.input import host as host_input
from core.shell import skills as shell_skills
from core.verify import skills as verify_skills

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
VIEWER = "viewer"
#: A pid nothing else returns, so asserting on it means the fake launcher really ran.
FAKE_PID = 4242

Argument = str | bool | int | float

WINDOW = WindowInfo(
    handle="editor-9", title=screen_text("notes.txt"), width_px=800, height_px=600, focused=False
)
OTHER = WindowInfo(
    handle="mail-3", title=screen_text("Inbox"), width_px=400, height_px=300, focused=True
)


def aliases() -> dict[str, ProcessAlias]:
    return {
        VIEWER: ProcessAlias(
            name=VIEWER, argv=("/bin/echo", "opening"), tier=RiskTier.consequential
        )
    }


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
    """A gateway holding an app broker and a process broker that spawns nothing real."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        role: Role = Role.admin,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        applications: tuple[str, ...] = (VIEWER,),
    ) -> None:
        self.windows = FakeWindows(WINDOW, OTHER)
        self.processes = ProcessBroker(aliases())
        self.registry = SkillRegistry()
        register_apps(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        self.broker = AppBroker(
            self.windows, self.policy, processes=self.processes, applications=applications
        )
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {self.broker.name: self.broker}
        self.journal = UndoJournal()
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def window_handle(self, window: WindowInfo = WINDOW) -> str:
        return next(
            handle
            for handle, surfaced in self.broker.surface(self.session.id)
            if surfaced.handle == window.handle
        )

    def app_handle(self, alias: str = VIEWER) -> str:
        return next(
            handle
            for handle, name in self.broker.applications(self.session.id)
            if name == alias
        )

    def request(self, skill: str, **arguments: Argument) -> SkillRequest:
        return SkillRequest(skill=skill, arguments=arguments)

    def run(
        self,
        skill: str,
        at_s: float = 1.0,
        *,
        confirmation_id: str | None = None,
        **arguments: Argument,
    ) -> SkillResult:
        request = SkillRequest(skill=skill, arguments=arguments, confirmation_id=confirmation_id)
        return self.gateway.execute(self.wire, request, at_s)

    def confirmed(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> SkillResult:
        confirmation = self.gateway.request_confirmation(
            self.session.id, self.request(skill, **arguments), at_s
        )
        return self.run(skill, at_s, confirmation_id=confirmation, **arguments)


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


@pytest.fixture
def launcher(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """`ProcessBroker` really calls `subprocess.Popen`, so the suite replaces the call."""
    seen: list[tuple[object, object]] = []

    class FakeProcess:
        pid = FAKE_PID

    def fake_popen(argv: object, **kwargs: object) -> FakeProcess:
        seen.append((argv, kwargs.get("shell")))
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return seen


def every_skill() -> SkillRegistry:
    """Every skill every group in this tree registers, in one registry."""
    registry = SkillRegistry()
    register_builtin_skills(registry)
    guidance_skills.register(registry)
    verify_skills.register(registry)
    agent_skills.register(registry)
    cast_skills.register(registry)
    shell_skills.register(registry)
    host_input.register(registry)
    register_pointer(registry)
    register_apps(registry)
    return registry


# --- The gate ---------------------------------------------------------------------------


def test_the_process_gate_is_opened_by_exactly_one_named_skill() -> None:
    """The Stage 3 → 4 assertion, amended rather than deleted.

    Stage 3 built `Capability.process_launch` and `ProcessBroker` and registered nothing that
    declared the capability; Stage 4 kept it that way. It was not safe to open then because
    nothing bounded what could be launched: this stage opens it behind an alias whose argv is
    fixed at registration, a per-session handle for an allow-list that is empty by default, a
    confirmation per call, and a package the industrial build does not contain.
    """
    registry = every_skill()
    specs = registry.specs()
    # The registry really holds the whole tree's skills — an empty one would satisfy "exactly
    # one declares it" by declaring nothing.
    assert len(specs) > 40, len(specs)
    assert {"sop.advance", "verify.seal", "input.type"} <= set(registry.names())

    launchers = [spec for spec in specs if Capability.process_launch in spec.capabilities]
    assert len(launchers) == 1, [spec.name for spec in launchers]
    assert launchers[0].name == LAUNCH_SKILL
    assert launchers[0].tier is RiskTier.consequential
    assert launchers[0].reverser is None
    assert set(launchers[0].argument_schema) == {"app"}

    # And no industrial artefact contains it, so on a factory build the gate is shut by absence.
    assert "core.computer" in INDUSTRIAL.forbidden_modules


def test_a_launch_names_an_allowed_application_and_not_a_command(
    desk: Desk, launcher: list[tuple[object, object]]
) -> None:
    """A command string opens nothing; a handle from the allow-list opens exactly one thing."""
    for pretender in ("/bin/sh", "rm -rf ~", VIEWER):
        refused = desk.confirmed(LAUNCH_SKILL, 1.0, app=pretender)
        assert refused.ok is False, pretender
        assert UNKNOWN_APPLICATION in refused.summary
    assert launcher == []

    started = desk.confirmed(LAUNCH_SKILL, 2.0, app=desk.app_handle())
    assert started.ok is True, started.summary
    assert started.data == {"application": VIEWER, "pid": FAKE_PID}
    assert launcher == [(["/bin/echo", "opening"], False)]
    assert desk.processes.launched_pids(VIEWER) == (FAKE_PID,)


def test_an_unconfigured_desk_can_launch_nothing(
    tmp_path: Path, launcher: list[tuple[object, object]]
) -> None:
    """The allow-list is empty by default, and naming an unregistered alias adds nothing."""
    bare = Desk(tmp_path / "a", applications=())
    assert bare.broker.application_names() == ()
    assert bare.broker.applications(bare.session.id) == ()
    refused = bare.confirmed(LAUNCH_SKILL, 1.0, app="anything")
    assert refused.ok is False
    assert launcher == []

    invented = Desk(tmp_path / "b", applications=("shell",))
    assert invented.broker.application_names() == ()
    assert launcher == []

    # The paired positive: the configured desk launches, so the two zeros above are the
    # allow-list and not a broken launcher.
    configured = Desk(tmp_path / "c")
    assert configured.confirmed(LAUNCH_SKILL, 1.0, app=configured.app_handle()).ok is True
    assert len(launcher) == 1


# --- Windows ----------------------------------------------------------------------------


def test_closing_a_window_is_not_reversible_by_pretending(desk: Desk) -> None:
    """No reverser, so the journal has nothing to offer: a fresh window is not the old one."""
    spec = desk.registry.get(CLOSE_SKILL)
    assert spec.tier is RiskTier.consequential
    assert spec.reverser is None

    handle = desk.window_handle()
    closed = desk.confirmed(CLOSE_SKILL, 1.0, window=handle)
    assert closed.ok is True, closed.summary
    assert desk.windows.closed == [WINDOW.handle]
    assert [window.handle for window in desk.windows.windows()] == [OTHER.handle]
    assert desk.gateway.peek_undo(desk.session.id, 1.5) is None
    assert desk.journal.depth(desk.session.id) == 0

    # The handle is now stale, and a stale handle resolves to nothing rather than to whatever
    # window is there instead.
    again = desk.confirmed(CLOSE_SKILL, 2.0, window=handle)
    assert again.ok is False
    assert again.summary == UNKNOWN_WINDOW
    assert desk.windows.closed == [WINDOW.handle]

    # And one confirmation closes one window. The gateway consumes a confirmation before any
    # handler runs, so the only way to assert that the handler *also* re-asks is to call it with a
    # spent one directly — the paired positive being the successful close above, through the
    # gateway, with a fresh one.
    surviving = desk.window_handle(OTHER)
    arguments: dict[str, Argument] = {"window": surviving}
    request = SkillRequest(
        skill=CLOSE_SKILL,
        arguments=arguments,
        confirmation_id=desk.gateway.request_confirmation(
            desk.session.id, desk.request(CLOSE_SKILL, **arguments), 3.0
        ),
    )
    context = SkillContext(
        session=desk.session,
        brokers={desk.broker.name: desk.broker},
        audit=desk.audit,
        now_s=3.0,
    )
    assert reauthorise(desk.broker, context, request) is None
    assert desk.gateway.execute(desk.wire, request, 3.0).ok is True
    assert desk.windows.closed == [WINDOW.handle, OTHER.handle]
    assert reauthorise(desk.broker, context, request) == NO_CONFIRMATION


def test_listing_windows_needs_only_the_reading_capability(tmp_path: Path) -> None:
    """`screen_read` lists; every driving skill is refused. Exact counts on both."""
    reading = Desk(tmp_path / "a", licensed=EVERY_CAPABILITY - {Capability.computer_control})
    listed = reading.run(LIST_SKILL, 1.0)
    assert listed.ok is True, listed.summary
    windows = listed.data["windows"]
    assert isinstance(windows, tuple)
    assert len(windows) == 2
    assert {str(window["title"]) for window in windows} == {"notes.txt", "Inbox"}
    # A handle, never the platform's own window id.
    assert {str(window["handle"]) for window in windows} & {WINDOW.handle, OTHER.handle} == set()

    handle = reading.window_handle()
    for skill in (FOCUS_SKILL, CLOSE_SKILL):
        refused = reading.confirmed(skill, 2.0, window=handle)
        assert refused.ok is False, skill
    assert reading.windows.focused == []
    assert reading.windows.closed == []
    assert reading.confirmed(LAUNCH_SKILL, 2.0, app=reading.app_handle()).ok is False

    # The paired positive: with the driving capability the same three calls work, so the
    # refusals above are the capability and not the handles.
    driving = Desk(tmp_path / "b")
    focused = driving.confirmed(FOCUS_SKILL, 1.0, window=driving.window_handle())
    assert focused.ok is True, focused.summary
    assert driving.windows.focused == [WINDOW.handle]
    assert driving.run(LIST_SKILL, 1.0).ok is True

    # And the gate's own answer, one layer in: a session holding a valid confirmation for a
    # capability it does not have is still refused by `reauthorise`.
    assert Capability.computer_control not in reading.policy.licensed
    inner = reading.confirmed(FOCUS_SKILL, 3.0, window=handle)
    assert inner.ok is False
    assert reading.windows.focused == []
    operator = Desk(tmp_path / "c", role=Role.operator)
    window = operator.window_handle()
    denied = operator.confirmed(FOCUS_SKILL, 1.0, window=window)
    assert denied.ok is False
    assert operator.windows.focused == []

    # The gateway refuses a token that lacks the capability before a handler runs, so this is the
    # half that proves the handler re-asks rather than trusting that it was only reached when it
    # should have been: a valid confirmation, the same session, and still `NOT_PERMITTED`.
    arguments: dict[str, Argument] = {"window": window}
    request = SkillRequest(
        skill=FOCUS_SKILL,
        arguments=arguments,
        confirmation_id=operator.gateway.request_confirmation(
            operator.session.id, operator.request(FOCUS_SKILL, **arguments), 1.0
        ),
    )
    context = SkillContext(
        session=operator.session,
        brokers={operator.broker.name: operator.broker},
        audit=operator.audit,
        now_s=1.0,
    )
    assert reauthorise(operator.broker, context, request) == NOT_PERMITTED
    assert focus_window(context, request).ok is False
    assert operator.windows.focused == []
