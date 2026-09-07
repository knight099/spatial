"""Stage 7 Task 6: typing into somebody's computer, gated per call.

This is the highest-consequence surface on the desk, so every assertion here goes through the
real gateway and the real audit log. Four claims, and each is written so that the value you would
see if the gate did nothing lies *outside* the passing range:

- **Nothing reaches the sink without the capability.** `FakeHostInput.keystrokes` is checked to be
  exactly 0 on every refusal and exactly the batch size on the one success, so an implementation
  that typed anyway fails rather than merely logging differently.
- **One confirmation types once.** The second identical call is refused with no new confirmation,
  and the same call *with* a new one succeeds — the paired positive, so the refusal is the spent
  confirmation and not the code path.
- **A revocation takes effect before it returns.** The next call is refused, and the confirmation
  the caller was holding is gone from the store.
- **The typed characters exist in no audit field.** The phrase typed here is a distinctive one and
  the whole log is searched for it, rather than a named field being inspected.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, ROLE_GRANTS, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText
from core.editions.licence import CAPABILITY_MODULES, effective_capabilities
from core.editions.manifest import INDUSTRIAL, WORKSHOP, Edition
from core.input.host import (
    CLICK_SKILL,
    FOREIGN_ORIGIN,
    MAX_PENDING_KEYS,
    NO_CONFIRMATION,
    NOT_PERMITTED,
    NOTHING_TO_TYPE,
    REVOKE_SKILL,
    TYPE_SKILL,
    FakeHostInput,
    HostInputBroker,
    injectable,
    register,
)
from core.input.keyboard import KeyEvent
from core.surface.scene import RectMM

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
#: A phrase nothing else in the suite writes, so searching the audit log for it is meaningful.
PHRASE = "zqxjvw-passphrase"

Argument = str | bool | int | float

HOST_SKILLS = (TYPE_SKILL, CLICK_SKILL, REVOKE_SKILL)


class Pane:
    """The `PaneLike` shape: a cast window, without importing the caster."""

    def __init__(self, source_id: str) -> None:
        self.source_id = source_id


class Panes:
    def __init__(self, *source_ids: str) -> None:
        self.panes = tuple(Pane(source_id) for source_id in source_ids)


def keystrokes(text: str, *, at_ms: float = 100.0) -> list[KeyEvent]:
    return [
        KeyEvent(key_id=character, output=character, at_ms=at_ms + index, kind="press")
        for index, character in enumerate(text)
    ]


def credentials(role: Role = Role.operator) -> HashedCredentialStore:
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
    """A gateway holding a host-input broker and nothing else that could reach the host."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        role: Role = Role.operator,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        panes: tuple[str, ...] = ("display-1",),
    ) -> None:
        self.sink = FakeHostInput()
        self.registry = SkillRegistry()
        register(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        self.panes = Panes(*panes)
        self.broker = HostInputBroker(self.sink, self.policy, self.panes)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {"host_input": self.broker}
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

    def request(self, skill: str, **arguments: Argument) -> SkillRequest:
        return SkillRequest(skill=skill, arguments=arguments)

    def run(
        self, skill: str, at_s: float = 1.0, *, confirmation_id: str | None = None, **arguments: Argument
    ) -> SkillResult:
        request = SkillRequest(skill=skill, arguments=arguments, confirmation_id=confirmation_id)
        return self.gateway.execute(self.wire, request, at_s)

    def confirm(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> str:
        return self.gateway.request_confirmation(
            self.session.id, self.request(skill, **arguments), at_s
        )

    def confirmed(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> SkillResult:
        return self.run(
            skill, at_s, confirmation_id=self.confirm(skill, at_s, **arguments), **arguments
        )

    def audit_text(self) -> str:
        return "".join(str(entry) for entry in self.audit.read_all())


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# --- The gate ------------------------------------------------------------------------


def test_typing_needs_a_capability_a_confirmation_and_a_window(desk: Desk) -> None:
    """The success case first, so every refusal below is against a path that does work."""
    assert desk.registry.get(TYPE_SKILL).tier is RiskTier.consequential
    assert desk.registry.get(CLICK_SKILL).tier is RiskTier.consequential
    # Not `reversible`: undoing a revocation would re-grant host typing through the journal.
    assert desk.registry.get(REVOKE_SKILL).tier is RiskTier.info
    assert desk.registry.get(TYPE_SKILL).reverser is None

    desk.broker.offer(keystrokes(PHRASE))
    assert desk.broker.pending == len(PHRASE)
    typed = desk.confirmed(TYPE_SKILL, 1.0, source_id="display-1")
    assert typed.ok is True, typed.summary
    assert desk.sink.keystrokes == len(PHRASE)
    assert typed.data["keystrokes"] == len(PHRASE)
    assert desk.broker.pending == 0


def test_injection_without_the_capability_is_refused(tmp_path: Path) -> None:
    """A licence that does not sell host typing, and a role that is never granted it."""
    narrowed = Desk(tmp_path, licensed=EVERY_CAPABILITY - {Capability.input_inject})
    narrowed.broker.offer(keystrokes(PHRASE))
    refusal = narrowed.confirmed(TYPE_SKILL, 1.0, source_id="display-1")
    assert refusal.ok is False
    assert narrowed.sink.keystrokes == 0

    service = Desk(tmp_path, role=Role.service)
    service.broker.offer(keystrokes(PHRASE))
    assert service.confirmed(TYPE_SKILL, 1.0, source_id="display-1").ok is False
    assert service.sink.keystrokes == 0
    assert Capability.input_inject not in ROLE_GRANTS[Role.service]
    assert Capability.input_inject in ROLE_GRANTS[Role.operator]

    # And the gate's own answer, which is the capability rather than the confirmation: a session
    # holding a valid confirmation for a capability it does not have is still refused.
    from core.input.host import GatedHostInput

    gate = GatedHostInput(
        service.sink, service.policy, session=service.session, audit=service.audit
    )
    request = SkillRequest(
        skill=TYPE_SKILL,
        arguments={"source_id": "display-1"},
        confirmation_id=service.confirm(TYPE_SKILL, 1.0, source_id="display-1"),
    )
    assert gate.type_text(keystrokes("ab"), request, 1.0) == NOT_PERMITTED
    assert service.sink.keystrokes == 0


def test_injection_requires_a_live_confirmation_on_every_call(desk: Desk) -> None:
    """A confirmation that authorised a session would authorise a whole shift of typing."""
    desk.broker.offer(keystrokes("ab"))
    confirmation = desk.confirm(TYPE_SKILL, 1.0, source_id="display-1")
    first = desk.run(TYPE_SKILL, 1.0, confirmation_id=confirmation, source_id="display-1")
    assert first.ok is True
    assert desk.sink.keystrokes == 2

    # The same confirmation id, a second time: spent.
    desk.broker.offer(keystrokes("cd"))
    reused = desk.run(TYPE_SKILL, 2.0, confirmation_id=confirmation, source_id="display-1")
    assert reused.ok is False
    assert desk.sink.keystrokes == 2, "a spent confirmation must not type"
    # And with no confirmation at all.
    desk.broker.offer(keystrokes("ef"))
    assert desk.run(TYPE_SKILL, 3.0, source_id="display-1").ok is False
    assert desk.sink.keystrokes == 2
    # A refusal happens before the handler, so those keystrokes are still waiting rather than
    # gone — which is the other half of the claim: nothing was typed, and nothing was lost.
    desk.broker.offer(keystrokes("gh"))
    assert desk.broker.pending == 6
    # The paired positive: a fresh confirmation on the same call types the six waiting keys.
    assert desk.confirmed(TYPE_SKILL, 4.0, source_id="display-1").ok is True
    assert desk.sink.keystrokes == 8


def test_the_gate_refuses_even_when_the_gateway_is_bypassed(desk: Desk) -> None:
    """`GatedHostInput` asks both questions itself, so the handler is not the only check."""
    from core.input.host import GatedHostInput

    gate = GatedHostInput(
        desk.sink, desk.policy, session=desk.session, audit=desk.audit
    )
    request = desk.request(TYPE_SKILL, source_id="display-1")
    assert gate.type_text(keystrokes("ab"), request, 1.0) == NO_CONFIRMATION
    assert desk.sink.keystrokes == 0
    # With a confirmation for exactly this request, the same call goes through.
    confirmed = SkillRequest(
        skill=TYPE_SKILL,
        arguments={"source_id": "display-1"},
        confirmation_id=desk.confirm(TYPE_SKILL, 1.0, source_id="display-1"),
    )
    assert gate.type_text(keystrokes("ab"), confirmed, 1.0) is None
    assert desk.sink.keystrokes == 2


def test_revoke_takes_effect_immediately(desk: Desk) -> None:
    confirmation = desk.confirm(TYPE_SKILL, 1.0, source_id="display-1")
    desk.broker.offer(keystrokes(PHRASE))
    assert desk.run(REVOKE_SKILL, 2.0).ok is True
    assert desk.sink.revocations == 1
    # The keystrokes nobody confirmed are dropped, not left waiting for the next confirmation.
    assert desk.broker.pending == 0

    desk.broker.offer(keystrokes("ab"))
    after = desk.run(TYPE_SKILL, 3.0, confirmation_id=confirmation, source_id="display-1")
    assert after.ok is False
    assert desk.sink.keystrokes == 0
    # And re-confirming works, so the revocation withdrew authority rather than breaking it.
    assert desk.confirmed(TYPE_SKILL, 4.0, source_id="display-1").ok is True
    assert desk.sink.keystrokes == 2


# --- What may originate a keystroke --------------------------------------------------


class ForeignEvent:
    """A `KeyEvent`-shaped object from somewhere that is not a finger on the desk."""

    def __init__(self, output: str, origin: str) -> None:
        self.key_id = output
        self.output = output
        self.at_ms = 1.0
        self.kind = "press"
        self.origin = origin


def test_only_hit_test_originated_events_are_injectable(desk: Desk) -> None:
    from core.input.host import GatedHostInput

    gate = GatedHostInput(desk.sink, desk.policy, session=desk.session, audit=desk.audit)
    request = SkillRequest(
        skill=TYPE_SKILL,
        arguments={"source_id": "display-1"},
        confirmation_id=desk.confirm(TYPE_SKILL, 1.0, source_id="display-1"),
    )
    foreign = [ForeignEvent("a", "language_model"), ForeignEvent("b", "voice")]
    assert gate.type_text(foreign, request, 1.0) == FOREIGN_ORIGIN
    assert desk.sink.keystrokes == 0
    # One foreign event poisons the whole batch: a half-typed command is worse than none.
    mixed = [*keystrokes("ok"), ForeignEvent("x", "network")]
    assert injectable(mixed) == FOREIGN_ORIGIN
    # Bounded the other way: the same predicate passes a real batch.
    assert injectable(keystrokes("ok")) is None
    assert injectable([]) == NOTHING_TO_TYPE


def test_key_events_are_constructed_in_one_place() -> None:
    """The type-level half of the same claim: nothing outside the keyboard mints a keystroke."""
    import subprocess

    found = subprocess.run(
        ["grep", "-rn", "--include=*.py", "KeyEvent(", "core", "apps", "ai", "providers"],
        capture_output=True,
        text=True,
        check=False,
    )
    files = {line.split(":", 1)[0] for line in found.stdout.splitlines() if line.strip()}
    assert files == {"core/input/keyboard.py"}, sorted(files)
    assert KeyEvent.model_fields["origin"].annotation is not None


@pytest.mark.parametrize(
    "source", [UntrustedSource.camera_ocr, UntrustedSource.language_model, UntrustedSource.network]
)
def test_untrusted_text_cannot_be_typed(desk: Desk, source: UntrustedSource) -> None:
    """Spec §9.4's injection defence, at the surface where it matters most."""
    from core.input.host import GatedHostInput

    untrusted = UntrustedText(value=f"{PHRASE} rm -rf /", source=source)
    # Route one: straight into the gate. Refused by check, not by exception.
    gate = GatedHostInput(desk.sink, desk.policy, session=desk.session, audit=desk.audit)
    request = SkillRequest(
        skill=TYPE_SKILL,
        arguments={"source_id": "display-1"},
        confirmation_id=desk.confirm(TYPE_SKILL, 1.0, source_id="display-1"),
    )
    assert gate.type_text([untrusted], request, 1.0) == FOREIGN_ORIGIN
    assert injectable([untrusted]) == FOREIGN_ORIGIN
    assert desk.sink.keystrokes == 0

    # Route two: as an argument. There is no text argument, so the request is refused before a
    # handler runs — and the skill's schema is the reason.
    assert "text" not in desk.registry.get(TYPE_SKILL).argument_schema
    smuggled = desk.run(
        TYPE_SKILL, 2.0, confirmation_id=None, source_id="display-1", text=untrusted.value
    )
    assert smuggled.ok is False
    assert desk.sink.keystrokes == 0

    # Route three: through the broker's own intake, which only accepts `KeyEvent`s the desk saw.
    with pytest.raises(AttributeError):
        desk.broker.offer([untrusted])  # type: ignore[list-item]  # asserts the runtime guard
    assert desk.broker.pending == 0


# --- Where a click may land ----------------------------------------------------------


def test_click_is_scoped_to_a_pane_source(desk: Desk) -> None:
    clicked = desk.confirmed(CLICK_SKILL, 1.0, source_id="display-1", x_px=40, y_px=30)
    assert clicked.ok is True
    assert desk.sink.clicks == [((40, 30), "display-1")]

    missing = desk.confirmed(CLICK_SKILL, 2.0, source_id="display-9", x_px=40, y_px=30)
    assert missing.ok is False
    assert "display-9" in missing.summary
    assert len(desk.sink.clicks) == 1, "a refused click must not reach the host"
    # Typing is scoped the same way, and names what the desk does show.
    desk.broker.offer(keystrokes("ab"))
    elsewhere = desk.confirmed(TYPE_SKILL, 3.0, source_id="display-9")
    assert elsewhere.ok is False
    assert "display-1" in elsewhere.summary
    assert desk.sink.keystrokes == 0


def test_a_desk_with_nothing_cast_can_reach_no_window(tmp_path: Path) -> None:
    """Injection follows the pane. With no pane there is no window to type into."""
    empty = Desk(tmp_path, panes=())
    assert empty.broker.targets() == ()
    empty.broker.offer(keystrokes(PHRASE))
    assert empty.confirmed(TYPE_SKILL, 1.0, source_id="display-1").ok is False
    assert empty.confirmed(CLICK_SKILL, 2.0, source_id="display-1", x_px=1, y_px=1).ok is False
    assert empty.sink.keystrokes == 0
    assert empty.sink.clicks == []
    # And the paired positive: a desk that is casting reaches exactly that window.
    assert Desk(tmp_path).broker.targets() == ("display-1",)


def test_the_pending_buffer_is_bounded_oldest_first(desk: Desk) -> None:
    """A phrase typed and never confirmed must not arrive minutes later."""
    desk.broker.offer(keystrokes("x" * (MAX_PENDING_KEYS + 3)))
    assert desk.broker.pending == MAX_PENDING_KEYS
    desk.broker.offer(keystrokes("z"))
    taken = desk.broker.take()
    assert len(taken) == MAX_PENDING_KEYS
    assert taken[-1].output == "z", "the newest keystroke survived and the oldest did not"
    assert desk.broker.pending == 0


# --- The audit -----------------------------------------------------------------------


def test_every_injection_is_audited_and_the_content_is_not(desk: Desk) -> None:
    desk.broker.offer(keystrokes(PHRASE))
    assert desk.confirmed(TYPE_SKILL, 1.0, source_id="display-1").ok is True
    injected = [
        entry for entry in desk.audit.read_all() if entry.get("event") == "input.injected"
    ]
    assert len(injected) == 1
    entry = injected[0]
    assert entry["session_id"] == desk.session.id
    assert entry["source_id"] == "display-1"
    assert entry["keystrokes"] == len(PHRASE)
    assert entry["allowed"] is True

    # Not one field of the whole log carries the typed characters — a keystroke may be a password.
    log = desk.audit_text()
    assert PHRASE not in log
    for character in set(PHRASE) - set("display-1input.type"):
        assert f"'{character}'" not in log, character
    # Bounded the other way: the log is not empty and does name the skill and the window.
    assert TYPE_SKILL in log
    assert "display-1" in log


def test_a_refused_injection_is_audited_too(desk: Desk) -> None:
    """A denial is the entry an auditor most wants, and there are two places one can happen."""
    desk.broker.offer(keystrokes(PHRASE))
    # The gateway refuses a `consequential` call with no confirmation before any handler runs, so
    # this denial is its own audit line rather than the gate's.
    assert desk.run(TYPE_SKILL, 1.0, source_id="display-1").ok is False
    denials = [
        entry
        for entry in desk.audit.read_all()
        if entry.get("skill") == TYPE_SKILL and entry.get("allowed") is False
    ]
    assert len(denials) == 1
    assert desk.sink.keystrokes == 0

    # And the gate's own line, for the path that reaches it: a spent confirmation.
    from core.input.host import GatedHostInput

    gate = GatedHostInput(desk.sink, desk.policy, session=desk.session, audit=desk.audit)
    request = desk.request(TYPE_SKILL, source_id="display-1")
    assert gate.type_text(keystrokes(PHRASE), request, 2.0) == NO_CONFIRMATION
    refusal = next(
        entry for entry in desk.audit.read_all() if entry.get("event") == "input.refused"
    )
    assert refusal["allowed"] is False
    assert refusal["reason"] == NO_CONFIRMATION
    assert refusal["keystrokes"] == len(PHRASE)
    assert PHRASE not in desk.audit_text()


def test_revocation_is_audited(desk: Desk) -> None:
    assert desk.run(REVOKE_SKILL, 5.0).ok is True
    entry = next(
        entry for entry in desk.audit.read_all() if entry.get("event") == "input.revoked"
    )
    assert entry["session_id"] == desk.session.id
    assert entry["at_s"] == 5.0


# --- The edition boundary ------------------------------------------------------------


def test_injection_absent_from_the_industrial_grant() -> None:
    """The capability is mapped to the one module of `core/input/` the factory build omits."""
    assert CAPABILITY_MODULES[Capability.input_inject] == "core.input.host"
    assert INDUSTRIAL.excludes("core.input.host")
    # The projected keyboard itself is not excluded: a factory desk may still be typed on.
    assert not INDUSTRIAL.excludes("core.input.keyboard")
    assert not INDUSTRIAL.excludes("core.input.layout")
    assert not WORKSHOP.excludes("core.input.host")

    from core.editions.licence import Licence

    licence = Licence(
        id="l1",
        customer="Someone",
        station_ids=frozenset({"bench-1"}),
        edition=Edition.industrial,
        capabilities=frozenset({Capability.input_inject, Capability.surface_read}),
        issued_at_s=0.0,
        expires_at_s=1.0e12,
    )
    granted = effective_capabilities(licence, Edition.industrial, Role.admin)
    assert Capability.input_inject not in granted
    assert Capability.surface_read in granted, "the intersection must not refuse everything"
    assert Capability.input_inject in effective_capabilities(
        licence.model_copy(update={"edition": Edition.workshop}), Edition.workshop, Role.admin
    )


def test_every_host_skill_needs_the_one_injection_capability(desk: Desk) -> None:
    for name in HOST_SKILLS:
        assert desk.registry.get(name).capabilities == frozenset({Capability.input_inject}), name
    assert desk.broker.name == "host_input"
    assert desk.broker.required_capabilities == frozenset({Capability.input_inject})
    assert isinstance(desk.broker, ResourceBroker)


def test_a_session_that_ends_leaves_no_authority_to_type(desk: Desk) -> None:
    """`forget` revokes rather than doing nothing: a live confirmation must not outlive a session."""
    confirmation = desk.confirm(TYPE_SKILL, 1.0, source_id="display-1")
    desk.broker.forget(desk.session.id)
    desk.broker.offer(keystrokes("ab"))
    assert desk.run(TYPE_SKILL, 2.0, confirmation_id=confirmation, source_id="display-1").ok is (
        False
    )
    assert desk.sink.keystrokes == 0


def test_host_input_holds_no_geometry_of_its_own() -> None:
    """A click arrives in host pixels. Desk millimetres stop at the pane, which owns the map."""
    from core.input import host

    assert "RectMM" not in host.__dict__
    assert RectMM.__name__ == "RectMM"  # The type exists; this module simply does not use it.
