"""Stage 10 Task 4: driving somebody else's machine, one confirmed call at a time.

Every assertion here goes through the real gateway, the real policy engine and the real audit
log, because the claims are about the gate rather than about the code that would run after it.
Each one is written so the value you would see if the gate did nothing lies *outside* the passing
range:

- **`FakePointer.injections` is checked to be exactly zero on every refusal** and exactly the
  expected count on every success. A sink that recorded everything cannot satisfy both halves.
- **One confirmation drives once.** The second use of the same confirmation is refused and the
  count does not move; a *fresh* confirmation moves it again, so the refusal is the spent
  confirmation and not a broken code path.
- **A drag is whole or it is nothing.** The path is validated before any of it reaches the sink.
- **Nothing here is undoable.** Undo is proven to work in this same registry on a reversible
  skill, and then proven to have nothing to pop after a revocation.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.computer.mapping import MappingBasis, PointerMapping
from core.computer.observation import ScreenVersioner
from core.computer.pointer import (
    CHORD_SKILL,
    CLICK_SKILL,
    DRAG_SKILL,
    DRIVING_SKILLS,
    HANDLE_ARGUMENTS,
    MOVE_SKILL,
    NO_CONFIRMATION,
    NO_SUCH_CHORD,
    NOT_PERMITTED,
    OUTSIDE_TARGET,
    REVOKE_SKILL,
    UNKNOWN_TARGET,
    FakePointer,
    GatedPointer,
    PointerBroker,
    PointerTarget,
    register,
)
from core.computer.revoke import EmergencyStop
from core.computer.serialize import ActionLock
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, ROLE_GRANTS, Capability, TokenMinter
from core.do.undo import NothingToUndo, Reversal, UndoJournal

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
#: A key name nothing else in the suite writes, so searching the audit log for it is meaningful.
CHORD_KEY = "zqxjvw-chordkey"
CHORD_NAME = "save"

POINTER_SKILLS = (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL, CHORD_SKILL, REVOKE_SKILL)

#: Argument and parameter names that would name a target as a *string a caller composed*, which
#: §8.4 forbids. `keys` is deliberately absent: it is the platform end of a configured chord and
#: names no window, file or command — that it may not be free text is
#: `test_keystroke_content_is_never_in_an_argument`'s claim, over the argument schemas.
FORBIDDEN_PARAMETERS = frozenset(
    {
        "title",
        "window_title",
        "path",
        "file_path",
        "filename",
        "command",
        "command_line",
        "url",
        "app_name",
        "application",
        "process",
        "pid",
    }
)

PACKAGE = Path(__file__).resolve().parents[1] / "core" / "computer"

Argument = str | bool | int | float


class Targets:
    """The `TargetHost` shape: what is on the host's screen right now."""

    def __init__(self, *targets: PointerTarget) -> None:
        self._targets = targets

    def targets(self) -> tuple[PointerTarget, ...]:
        return self._targets


WINDOW = PointerTarget(id="editor-9", kind="window", width_px=800, height_px=600)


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


def _reverse(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(skill="test.untouch", arguments={})


def _ok(context: object, request: SkillRequest) -> SkillResult:
    return SkillResult(ok=True, summary="done")


class Desk:
    """A gateway holding a pointer broker and nothing else that could reach the host."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        role: Role = Role.admin,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        chords: dict[str, tuple[str, ...]] | None = None,
        targets: tuple[PointerTarget, ...] = (WINDOW,),
    ) -> None:
        self.sink = FakePointer()
        self.versioner = ScreenVersioner()
        self.versioner.next("initial-hash")  # Create an initial observation
        self.registry = SkillRegistry()
        register(self.registry)
        # A reversible skill in the *same* registry, so "undo has nothing to pop" below is a
        # statement about this stage's tiers rather than about undo being broken here.
        control = frozenset({Capability.computer_control})
        self.registry.register(
            SkillSpec(
                name="test.touch",
                tier=RiskTier.reversible,
                capabilities=control,
                argument_schema={},
                handler=_ok,
                description="A reversible stand-in.",
                reverser=_reverse,
            )
        )
        self.registry.register(
            SkillSpec(
                name="test.untouch",
                tier=RiskTier.info,
                capabilities=control,
                argument_schema={},
                handler=_ok,
                description="Its reversal.",
            )
        )
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        # Default to an identity mapping that permits clicks
        mapping = PointerMapping(
            basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
        )
        # Create a lock and stop for the pointer broker
        lock = ActionLock(timeout_s=5.0)
        stop = EmergencyStop(lock=lock)
        self.broker = PointerBroker(
            self.sink, self.policy, Targets(*targets), chords=chords, mapping=mapping, lock=lock, stop=stop
        )
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {self.broker.name: self.broker}
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)
        self.handles = {
            target.id: handle for handle, target in self.broker.surface(self.session.id)
        }

    @property
    def handle(self) -> str:
        return self.handles[WINDOW.id]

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
        # Auto-add screen_version for coordinate skills if not provided (don't mutate input)
        args = dict(arguments)
        if skill in (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL) and "screen_version" not in args:
            args["screen_version"] = self.versioner.current
        request = SkillRequest(skill=skill, arguments=args, confirmation_id=confirmation_id)
        return self.gateway.execute(self.wire, request, at_s)

    def confirm(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> str:
        # Auto-add screen_version for coordinate skills if not provided (don't mutate input)
        args = dict(arguments)
        if skill in (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL) and "screen_version" not in args:
            args["screen_version"] = self.versioner.current
        return self.gateway.request_confirmation(
            self.session.id, self.request(skill, **args), at_s
        )

    def confirmed(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> SkillResult:
        # Auto-add screen_version for coordinate skills if not provided (don't mutate input)
        args = dict(arguments)
        if skill in (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL) and "screen_version" not in args:
            args["screen_version"] = self.versioner.current
        return self.run(
            skill, at_s, confirmation_id=self.confirm(skill, at_s, **args), **args
        )

    def audit_text(self) -> str:
        return "".join(str(entry) for entry in self.audit.read_all())

    def audit_events(self, event: str, *, allowed: bool) -> tuple[dict[str, object], ...]:
        return tuple(
            entry
            for entry in self.audit.read_all()
            if entry.get("event") == event and entry.get("allowed") is allowed
        )


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path, chords={CHORD_NAME: ("cmd", CHORD_KEY)})


# --- Tiers ---------------------------------------------------------------------------


def test_no_synthesised_input_is_below_consequential(desk: Desk) -> None:
    """Half of the 10 → 11 gate, enumerated by name rather than sampled."""
    registered = {spec.name for spec in desk.registry.specs() if spec.name.startswith("computer.")}
    assert registered == set(POINTER_SKILLS)

    driving = {spec.name: spec for spec in desk.registry.specs() if spec.name in DRIVING_SKILLS}
    assert set(driving) == {MOVE_SKILL, CLICK_SKILL, DRAG_SKILL, CHORD_SKILL}
    for name, spec in driving.items():
        assert spec.tier is RiskTier.consequential, name
        assert spec.capabilities == frozenset({Capability.computer_control}), name
        # Nothing here claims to be undoable, so there is no reverser to be wrong about.
        assert spec.reverser is None, name

    revoke_spec = desk.registry.get(REVOKE_SKILL)
    assert revoke_spec.tier is RiskTier.info
    assert revoke_spec.reverser is None
    # Exactly four synthesise an input, and exactly one does not. Both counts, so a fifth driving
    # skill registered at a lower tier cannot slip through as "not in the list".
    consequential = [
        spec
        for spec in desk.registry.specs()
        if spec.name.startswith("computer.") and spec.tier is RiskTier.consequential
    ]
    assert len(consequential) == 4
    # And the role that is granted this capability is the only one that is: an operator drives
    # their own keyboard through `input.inject` and does not drive a pointer.
    assert Capability.computer_control not in ROLE_GRANTS[Role.operator]
    assert Capability.computer_control in ROLE_GRANTS[Role.admin]


# --- One confirmation, one call ------------------------------------------------------


def test_a_confirmation_authorises_exactly_one_call(desk: Desk) -> None:
    """Spend it once. A gate that authorised the session would pass a single click."""
    arguments: dict[str, Argument] = {"target": desk.handle, "x_px": 10, "y_px": 20}
    confirmation = desk.confirm(CLICK_SKILL, 1.0, **arguments)

    first = desk.run(CLICK_SKILL, 1.0, confirmation_id=confirmation, **arguments)
    assert first.ok is True, first.summary
    assert len(desk.sink.clicks) == 1
    assert desk.sink.clicks[0] == ((10, 20), WINDOW.id)

    second = desk.run(CLICK_SKILL, 2.0, confirmation_id=confirmation, **arguments)
    assert second.ok is False
    assert len(desk.sink.clicks) == 1
    assert desk.sink.injections == 1

    # The paired positive: the identical call with a *fresh* confirmation works, so the refusal
    # above was the spent confirmation and not the arguments or the handle.
    third = desk.confirmed(CLICK_SKILL, 3.0, **arguments)
    assert third.ok is True, third.summary
    assert len(desk.sink.clicks) == 2
    assert desk.sink.injections == 2
    assert len(desk.audit_events("computer.click", allowed=True)) == 2

    # The gate's own answer, one layer in. The gateway refuses a spent confirmation before a
    # handler runs, so this is the half that proves `GatedPointer` re-asks rather than trusting
    # that it was only reached when it should have been: same session, same arguments, a
    # confirmation id that has been used.
    gate = GatedPointer(
        desk.sink, desk.policy, session=desk.session, audit=desk.audit
    )
    spent = SkillRequest(
        skill=CLICK_SKILL, arguments=arguments, confirmation_id=confirmation
    )
    assert gate.drive(
        spent, 4.0, target=WINDOW, action="click", path_px=((1, 1),)
    ) == NO_CONFIRMATION
    assert desk.sink.injections == 2


def test_nothing_is_injected_without_a_confirmation(tmp_path: Path) -> None:
    """The paired-zero test: a non-zero count first, then exactly zero on a fresh sink."""
    confirmed = Desk(tmp_path / "a")
    result = confirmed.confirmed(
        MOVE_SKILL, 1.0, target=confirmed.handle, x_px=5, y_px=5
    )
    assert result.ok is True, result.summary
    assert confirmed.sink.injections == 1

    bare = Desk(tmp_path / "b")
    refused = bare.run(MOVE_SKILL, 1.0, target=bare.handle, x_px=5, y_px=5)
    assert refused.ok is False
    assert bare.sink.injections == 0
    assert bare.sink.moves == []

    # And a capability the role does not hold, which is refused before the confirmation matters.
    operator = Desk(tmp_path / "c", role=Role.operator)
    denied = operator.confirmed(MOVE_SKILL, 1.0, target=operator.handle, x_px=5, y_px=5)
    assert denied.ok is False
    assert operator.sink.injections == 0

    # And the gate's own answer for the same session, holding a *valid* confirmation: the
    # capability is checked from inside the handler too, so reaching the sink is not enough.
    arguments: dict[str, Argument] = {"target": operator.handle, "x_px": 5, "y_px": 5}
    request = SkillRequest(
        skill=MOVE_SKILL,
        arguments=arguments,
        confirmation_id=operator.confirm(MOVE_SKILL, 1.0, **arguments),
    )
    gate = GatedPointer(
        operator.sink, operator.policy, session=operator.session, audit=operator.audit
    )
    assert gate.drive(
        request, 1.0, target=WINDOW, action="move", path_px=((5, 5),)
    ) == NOT_PERMITTED
    assert operator.sink.injections == 0


# --- Handles --------------------------------------------------------------------------


#: The one exemption, named rather than spelled around: `core.computer.browser.origin_of` takes a
#: URL in order to *refuse* one. It narrows an address to the origin the allow-list is written in,
#: returns a string, holds no broker and reaches nothing — and it is public because the `Browser`
#: adapter has to decompose a tab's reported URL the same way, so that a desk never lists an origin
#: it would have refused to open. Named as a pair so a second function cannot arrive under the
#: shelter of this one.
URL_NARROWING = ("browser.py", "origin_of")


def test_a_handle_is_the_only_way_to_name_a_target(desk: Desk) -> None:
    """No public signature in `core/computer/` takes a title, a path, a command or a URL."""
    walked = 0
    exempted = 0
    parameters: set[str] = set()
    for module in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            # Constructors count: a broker that took a window title in `__init__` would be just
            # as much a string a caller composed as one that took it per call.
            if node.name.startswith("_") and node.name != "__init__":
                continue
            if (module.name, node.name) == URL_NARROWING:
                exempted += 1
                continue
            walked += 1
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
            ):
                if argument.arg in {"self", "cls"}:
                    continue
                parameters.add(argument.arg)
    # The walk read something, and it read *these* files: an empty walk would satisfy the
    # forbidden-name check perfectly.
    assert walked > 20, walked
    assert {"window_handle", "session_id", "handle_id"} <= parameters
    assert parameters & FORBIDDEN_PARAMETERS == set()
    # The exemption covers exactly one function, and that function is still the one described: it
    # takes a URL, gives back an origin, and cannot act on either.
    from core.computer.browser import origin_of

    assert exempted == 1
    assert origin_of("HTTPS://Docs.Example.com:443/a?b=c") == "https://docs.example.com"
    assert origin_of("not a url") == ""

    # The positive half at the skill surface: every driving skill names its target, and a handle
    # this session was never given is refused with a reason rather than resolved to something.
    for name in DRIVING_SKILLS:
        assert "target" in desk.registry.get(name).argument_schema

    invented = desk.confirmed(CLICK_SKILL, 1.0, target="editor-9", x_px=1, y_px=1)
    assert invented.ok is False
    assert invented.summary == UNKNOWN_TARGET
    assert desk.sink.injections == 0

    # A handle dies with the session that minted it.
    desk.gateway.logout(desk.session.id, 2.0)
    assert desk.broker.handle_count(desk.session.id) == 0


# --- All or nothing -------------------------------------------------------------------


def test_a_batch_never_half_executes(desk: Desk) -> None:
    """A drag whose second point is outside the window injects nothing at all."""
    outside = desk.confirmed(
        DRAG_SKILL,
        1.0,
        target=desk.handle,
        from_x_px=10,
        from_y_px=10,
        to_x_px=WINDOW.width_px + 40,
        to_y_px=10,
    )
    assert outside.ok is False
    assert outside.summary == OUTSIDE_TARGET
    assert desk.sink.drags == []
    assert desk.sink.injections == 0
    refusals = desk.audit_events("computer.refused", allowed=False)
    assert len(refusals) == 1
    assert refusals[0]["reason"] == OUTSIDE_TARGET

    # The paired positive: the same drag inside the window arrives whole, both points, once.
    inside = desk.confirmed(
        DRAG_SKILL, 2.0, target=desk.handle, from_x_px=10, from_y_px=10, to_x_px=700, to_y_px=500
    )
    assert inside.ok is True, inside.summary
    assert len(desk.sink.drags) == 1
    assert desk.sink.drags[0] == (((10, 10), (700, 500)), WINDOW.id)
    assert desk.sink.injections == 1


# --- Withdrawal ------------------------------------------------------------------------


def test_a_revocation_cannot_be_undone(desk: Desk) -> None:
    """A reverser here would silently re-grant the authority to drive somebody's machine.

    The undo journal re-authorises a reversal and runs it; a reversal of "stop driving this
    computer" is "start driving it again", arriving through a button rather than through a person
    agreeing to it. So `computer.revoke` is `info`, the journal holds nothing for it, and the
    proof that this is a statement about the tier is the reversible skill undone just above it.
    """
    reversible = desk.confirmed("test.touch", 1.0)
    assert reversible.ok is True, reversible.summary
    assert desk.gateway.peek_undo(desk.session.id, 1.0) is not None
    assert desk.gateway.undo(desk.wire, 1.5).ok is True
    assert desk.gateway.peek_undo(desk.session.id, 2.0) is None

    withdrawn = desk.run(REVOKE_SKILL, 2.0)
    assert withdrawn.ok is True, withdrawn.summary
    assert desk.sink.revocations == 1
    assert desk.gateway.peek_undo(desk.session.id, 2.5) is None
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 3.0)

    # And it took effect before it returned: the confirmation this session was holding is gone
    # from the store the gateway will consult next, asserted valid first so the second assertion
    # is about the revocation rather than about the confirmation never having been issued.
    arguments: dict[str, Argument] = {
        "target": desk.handle,
        "x_px": 1,
        "y_px": 1,
        "screen_version": desk.versioner.current,
    }
    held = SkillRequest(
        skill=CLICK_SKILL,
        arguments=arguments,
        confirmation_id=desk.confirm(CLICK_SKILL, 3.0, **arguments),
    )
    assert desk.policy.confirmations.is_valid(desk.session.id, held, 3.0) is True
    assert desk.run(REVOKE_SKILL, 3.5).ok is True
    assert desk.policy.confirmations.is_valid(desk.session.id, held, 3.6) is False
    assert desk.sink.injections == 0


# --- Content ---------------------------------------------------------------------------


def test_keystroke_content_is_never_in_an_argument(desk: Desk) -> None:
    """No skill here takes free text, and no audit line carries what was pressed."""
    for name in POINTER_SKILLS:
        schema = desk.registry.get(name).argument_schema
        strings = {argument for argument, kind in schema.items() if kind is str}
        assert strings <= HANDLE_ARGUMENTS, (name, strings)
        assert set(schema) & FORBIDDEN_PARAMETERS == set(), name
        assert "text" not in schema and "keys" not in schema, name
    # The positive half: `chord` really is a name and really is the only string besides the
    # handle, so the allow-list is what decides which keys exist.
    assert {"target", "chord"} == set(desk.registry.get(CHORD_SKILL).argument_schema)

    pressed = desk.confirmed(CHORD_SKILL, 1.0, target=desk.handle, chord=CHORD_NAME)
    assert pressed.ok is True, pressed.summary
    assert desk.sink.chords == [(("cmd", CHORD_KEY), WINDOW.id)]

    chord_lines = desk.audit_events("computer.chord", allowed=True)
    assert len(chord_lines) == 1
    assert chord_lines[0]["handle"] == desk.handle
    assert chord_lines[0]["events"] == 2
    assert chord_lines[0]["target_kind"] == "window"
    # The keys the desk actually pressed appear nowhere in the whole log.
    assert CHORD_KEY not in desk.audit_text()

    clicked = desk.confirmed(CLICK_SKILL, 2.0, target=desk.handle, x_px=3, y_px=4)
    assert clicked.ok is True, clicked.summary
    click_lines = desk.audit_events("computer.click", allowed=True)
    assert len(click_lines) == 1
    assert click_lines[0]["handle"] == desk.handle
    assert click_lines[0]["events"] == 1


def test_an_unconfigured_desk_can_press_nothing(tmp_path: Path) -> None:
    """The allow-list is empty by default, so a chord exists only if somebody configured it."""
    bare = Desk(tmp_path)
    assert bare.broker.chord_names() == ()
    refused = bare.confirmed(CHORD_SKILL, 1.0, target=bare.handle, chord=CHORD_NAME)
    assert refused.ok is False
    assert NO_SUCH_CHORD in refused.summary
    assert bare.sink.injections == 0

    configured = Desk(tmp_path / "d", chords={CHORD_NAME: ("cmd", CHORD_KEY)})
    assert configured.broker.chord_names() == (CHORD_NAME,)
    pressed = configured.confirmed(
        CHORD_SKILL, 1.0, target=configured.handle, chord=CHORD_NAME
    )
    assert pressed.ok is True, pressed.summary
    assert configured.sink.injections == 1
