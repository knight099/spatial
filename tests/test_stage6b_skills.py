"""Stage 6B Task 5: the shell, reached the only way anything reaches the host.

Every claim here goes through the real gateway rather than a handler, because the claims worth
testing are gateway claims: that moving a note needs no confirmation and saving over a setup
does, that touch and voice arrive at one handler, and that neither shell capability can be
granted on an edition whose artefact does not contain the shell.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText
from core.editions.licence import CAPABILITY_MODULES, Licence, effective_capabilities
from core.editions.manifest import INDUSTRIAL, Edition
from core.listen.models import Utterance
from core.listen.phrases import (
    FAST_PHRASES,
    FastPhrase,
    PhraseKind,
    index_phrases,
    lookup,
    normalize,
)
from core.listen.router import FastPathRouter, RouteOutcome
from core.shell.models import PanelKind, Workspace
from core.shell.persistence import SetupRepository
from core.shell.phrases import SHELL_PHRASES, resolve_setup_phrase
from core.shell.setups import SetupManager
from core.shell.skills import (
    CLOSE_SKILL,
    FOCUS_SKILL,
    FOCUSED,
    LIST_PANELS_SKILL,
    LIST_SETUPS_SKILL,
    MOVE_SKILL,
    OPEN_SKILL,
    PIN_SKILL,
    RECALL_SKILL,
    RESIZE_SKILL,
    SAVE_SETUP_SKILL,
    SHELL_SKILLS,
    ShellBroker,
    register,
)
from core.shell.workspace import WorkspaceManager

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"

Argument = str | bool | int | float


class Redraws:
    """A counter, so "the desk was told" cannot pass by nothing having happened."""

    def __init__(self) -> None:
        self.count = 0

    def shell_changed(self) -> None:
        self.count += 1


class Silent:
    """The status reader and control sink the router needs; this file exercises one phrase."""

    def calibration_summary(self) -> str:
        return "calibrated"

    def problem_summary(self) -> str:
        return "nothing"

    def accuracy_summary(self) -> str:
        return "unmeasured"

    def stop(self) -> None: ...

    def cancel_turn(self) -> None: ...

    def mute(self) -> None: ...

    def unmute(self) -> None: ...

    def repeat(self) -> str | None:
        return None


def spoken(text: str) -> Utterance:
    return Utterance(
        text=UntrustedText(value=text, source=UntrustedSource.user_speech),
        confidence=0.9,
        started_at_s=0.5,
        ended_at_s=1.2,
        engine="scripted",
    )


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=Role.operator,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A gateway holding a shell broker and nothing else that can move a panel."""

    def __init__(
        self, tmp_path: Path, *, licensed: frozenset[Capability] = EVERY_CAPABILITY
    ) -> None:
        self.panels = WorkspaceManager(Workspace(id="w1", name="Desk"))
        self.setups = SetupManager(SetupRepository(tmp_path / "setups"))
        self.redraws = Redraws()
        self.broker = ShellBroker(self.panels, self.setups, self.redraws)
        self.registry = SkillRegistry()
        register(self.registry)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {"shell": self.broker}
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=licensed),
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def run(
        self,
        skill: str,
        at_s: float = 1.0,
        *,
        confirmation_id: str | None = None,
        **arguments: Argument,
    ) -> SkillResult:
        request = SkillRequest(
            skill=skill, arguments=arguments, confirmation_id=confirmation_id
        )
        return self.gateway.execute(self.wire, request, at_s)

    def confirmed(self, skill: str, at_s: float, **arguments: Argument) -> SkillResult:
        """Ask for a confirmation and spend it, which is what a dashboard does."""
        confirmation = self.gateway.request_confirmation(
            self.session.id, SkillRequest(skill=skill, arguments=arguments), at_s
        )
        return self.run(skill, at_s, confirmation_id=confirmation, **arguments)

    def open_note(self, title: str = "Notes", at_s: float = 1.0) -> str:
        result = self.run(OPEN_SKILL, at_s, kind="note", title=title)
        assert result.ok is True, result.summary
        panel_id = result.data["panel_id"]
        assert isinstance(panel_id, str)  # A runtime type guard over `data`'s `object` values.
        return panel_id

    def titles(self) -> list[str]:
        return [panel.title for panel in self.panels.workspace.visible_panels()]

    def router(self) -> FastPathRouter:
        silent = Silent()
        return FastPathRouter(
            self.gateway, silent, silent, phrases=index_phrases(FAST_PHRASES, SHELL_PHRASES)
        )


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# --- Tiers, end to end through the gateway. -----------------------------------------


def test_open_and_move_are_reversible_and_need_no_confirmation(desk: Desk) -> None:
    """A shell that asks permission to nudge a note is unusable."""
    panel_id = desk.open_note()
    moved = desk.run(MOVE_SKILL, 2.0, panel_id=panel_id, x_mm=400.0, y_mm=250.0)

    assert moved.ok is True
    assert desk.registry.get(OPEN_SKILL).tier is RiskTier.reversible
    assert desk.registry.get(MOVE_SKILL).tier is RiskTier.reversible
    panel = desk.panels.workspace.panel(panel_id)
    assert panel is not None
    assert panel.origin_mm == (400.0, 250.0)
    assert panel.preferred_origin_mm == (400.0, 250.0)
    # Undo puts it back by re-authorising a reversal, not by remembering.
    assert desk.gateway.undo(desk.wire, 3.0).ok is True
    back = desk.panels.workspace.panel(panel_id)
    assert back is not None
    assert back.origin_mm == (100.0, 100.0)
    assert desk.redraws.count == 3


def test_save_setup_is_consequential_and_needs_confirmation(desk: Desk) -> None:
    desk.open_note()

    denied = desk.run(SAVE_SETUP_SKILL, 2.0, name="Morning", replace=False)
    assert denied.ok is False
    assert "needs to be confirmed" in denied.summary
    assert desk.setups.list() == ()

    allowed = desk.confirmed(SAVE_SETUP_SKILL, 3.0, name="Morning", replace=False)
    assert allowed.ok is True
    assert [setup.name for setup in desk.setups.list()] == ["Morning"]
    assert allowed.data["panel_count"] == 1


def test_recall_is_consequential_because_it_closes_unpinned_panels(desk: Desk) -> None:
    """The plan called recall reversible; nothing can reverse a note nobody kept."""
    assert desk.registry.get(RECALL_SKILL).tier is RiskTier.consequential
    desk.panels.open(PanelKind.timer, "Bake")
    desk.setups.save(desk.panels.workspace, "Baking", 1.0)
    desk.panels.close("timer-1")
    desk.open_note("Scratch")

    denied = desk.run(RECALL_SKILL, 2.0, name="Baking")
    assert denied.ok is False
    assert desk.titles() == ["Scratch"]

    allowed = desk.confirmed(RECALL_SKILL, 3.0, name="Baking")
    assert allowed.ok is True
    assert desk.titles() == ["Bake"]


def test_every_shell_skill_declares_a_tier_a_capability_and_a_reverser_only_if_it_claims_one(
    desk: Desk,
) -> None:
    assert desk.registry.names() == tuple(sorted(SHELL_SKILLS))
    assert len(SHELL_SKILLS) == 11
    for name in SHELL_SKILLS:
        spec = desk.registry.get(name)
        assert spec.tier in {RiskTier.info, RiskTier.reversible, RiskTier.consequential}, name
        assert spec.capabilities, name
        assert spec.capabilities <= {Capability.shell_layout, Capability.shell_setup}, name
        if spec.tier is RiskTier.reversible:
            assert spec.reverser is not None, name
        else:
            assert spec.reverser is None, name


# --- Reversals that do not lie. -----------------------------------------------------


def test_closing_an_empty_panel_reopens_and_closing_a_note_with_text_does_not(
    desk: Desk,
) -> None:
    """A `Reversal` holds scalars, so a note's dictated text has no honest reversal."""
    empty = desk.open_note("Empty")
    closed = desk.run(CLOSE_SKILL, 2.0, panel_id=empty)
    assert closed.ok is True
    assert closed.data["restorable"] is True
    assert desk.gateway.undo(desk.wire, 3.0).ok is True
    assert desk.titles() == ["Empty"]

    # The lowest free suffix, so the reopened "Empty" is `note-1` again and this is `note-2`.
    desk.panels.open(PanelKind.note, "Written", config={"text": "torque 38 Nm"})
    before = desk.gateway.peek_undo(desk.session.id, 4.0)
    assert before is not None
    written = desk.run(CLOSE_SKILL, 5.0, panel_id="note-2")
    assert written.ok is True
    assert written.data["restorable"] is False
    assert "will not bring back" in written.summary
    # Nothing was journalled for it, so undo steps past it to the reopen before it rather than
    # putting an empty note back wearing the same title.
    after = desk.gateway.peek_undo(desk.session.id, 6.0)
    assert after is not None
    assert after.entry_id == before.entry_id
    assert after.skill == OPEN_SKILL
    assert desk.gateway.undo(desk.wire, 7.0).ok is True
    # That reversal closed the reopened "Empty"; the note that held text stays closed.
    assert desk.titles() == []


def test_pin_reverses_to_the_state_it_actually_found(desk: Desk) -> None:
    panel_id = desk.open_note()
    desk.run(PIN_SKILL, 2.0, panel_id=panel_id, pinned=True)
    again = desk.run(PIN_SKILL, 3.0, panel_id=panel_id, pinned=True)
    assert again.data["previously_pinned"] is True

    desk.gateway.undo(desk.wire, 4.0)  # Reverses the second pin: still pinned.
    still = desk.panels.workspace.panel(panel_id)
    assert still is not None
    assert still.pinned is True
    desk.gateway.undo(desk.wire, 5.0)  # Reverses the first: back to unpinned.
    now = desk.panels.workspace.panel(panel_id)
    assert now is not None
    assert now.pinned is False


def test_resize_reverses_to_the_previous_size_after_a_clamp(desk: Desk) -> None:
    panel_id = desk.open_note()
    clamped = desk.run(RESIZE_SKILL, 2.0, panel_id=panel_id, w_mm=10.0, h_mm=10.0)

    assert clamped.data["w_mm"] == 60.0
    assert clamped.data["h_mm"] == 40.0
    desk.gateway.undo(desk.wire, 3.0)
    panel = desk.panels.workspace.panel(panel_id)
    assert panel is not None
    assert panel.size_mm == (160.0, 110.0)


# --- Naming a panel without a handle. -----------------------------------------------


def test_focused_and_a_kind_both_name_a_panel_and_a_wrong_name_refuses(desk: Desk) -> None:
    note = desk.open_note("Notes")
    assert desk.run(OPEN_SKILL, 2.0, kind="clock", title="Clock").ok is True

    by_kind = desk.run(FOCUS_SKILL, 3.0, panel_id="note")
    assert by_kind.ok is True
    assert by_kind.data["panel_id"] == note

    focused = desk.run(PIN_SKILL, 4.0, panel_id=FOCUSED, pinned=True)
    assert focused.data["panel_id"] == note

    missing = desk.run(FOCUS_SKILL, 5.0, panel_id="terminal")
    assert missing.ok is False
    assert "no panel called 'terminal'" in missing.summary


def test_an_unknown_kind_is_refused_rather_than_opened(desk: Desk) -> None:
    """`terminal`, not `keyboard`: Stage 7 made `keyboard` a real `PanelKind`.

    Which is the point of naming an unknown kind that has stayed unknown — a test whose "unknown"
    value quietly becomes valid stops asserting anything and starts asserting the opposite.
    """
    refused = desk.run(OPEN_SKILL, 1.0, kind="terminal", title="Shell")

    assert refused.ok is False
    assert "note" in refused.summary
    assert desk.panels.workspace.panels == ()
    assert desk.redraws.count == 0

    # Paired positive over the member that changed sides: a keyboard panel now opens, because the
    # kind is real. Whether this desk can *draw* one is `PENDING_KINDS`, not a refusal here.
    opened = desk.run(OPEN_SKILL, 2.0, kind="keyboard", title="Keys")
    assert opened.ok is True
    assert len(desk.panels.workspace.panels) == 1


# --- The edition boundary. ----------------------------------------------------------


def test_shell_capabilities_are_absent_from_the_industrial_grant() -> None:
    """Spec §11.1: the module is not in the artefact, so no licence can sell it."""
    licence = Licence(
        id="l1",
        customer="Someone",
        edition=Edition.industrial,
        capabilities=EVERY_CAPABILITY,
        station_ids=frozenset({"bench-1"}),
        issued_at_s=0.0,
        expires_at_s=1.0e12,
    )
    for role in (Role.operator, Role.service, Role.approver, Role.admin):
        granted = effective_capabilities(licence, Edition.industrial, role)
        assert Capability.shell_layout not in granted, role
        assert Capability.shell_setup not in granted, role
    # Paired positive, the same licence on the edition that ships the shell: both granted.
    workshop = licence.model_copy(update={"edition": Edition.workshop})
    on_workshop = effective_capabilities(workshop, Edition.workshop, Role.operator)
    assert Capability.shell_layout in on_workshop
    assert Capability.shell_setup in on_workshop
    assert INDUSTRIAL.excludes(CAPABILITY_MODULES[Capability.shell_layout]) is True
    assert CAPABILITY_MODULES[Capability.shell_setup] == "core.shell.skills"


def test_a_desk_whose_licence_omits_the_shell_refuses_the_skill_by_capability(
    tmp_path: Path,
) -> None:
    narrowed = Desk(tmp_path, licensed=EVERY_CAPABILITY - {Capability.shell_layout})

    refused = narrowed.run(OPEN_SKILL, 1.0, kind="note", title="Notes")

    assert refused.ok is False
    assert "shell.layout" in refused.summary
    assert narrowed.panels.workspace.panels == ()
    # Paired positive on the same desk: one capability is missing, not the whole gateway.
    assert narrowed.run(LIST_SETUPS_SKILL, 2.0).ok is True


# --- Phrases. -----------------------------------------------------------------------


def test_every_shell_phrase_maps_to_a_registered_skill(desk: Desk) -> None:
    assert len(SHELL_PHRASES) == 12
    for phrase in SHELL_PHRASES:
        assert phrase.skill is not None, phrase.description
        spec = desk.registry.get(phrase.skill)
        assert phrase.capability in spec.capabilities, phrase.skill
        # Every argument in a schema is mandatory, so a phrase carries all of them or none run.
        assert set(phrase.arguments) == set(spec.argument_schema), phrase.skill
        for name, value in phrase.arguments.items():
            assert type(value) is spec.argument_schema[name], (phrase.skill, name)


def test_no_shell_phrase_is_consequential(desk: Desk) -> None:
    """"Save this setup" is absent, and what the model asks for instead is held."""
    for phrase in SHELL_PHRASES:
        assert phrase.skill is not None
        assert desk.registry.get(phrase.skill).tier in {
            RiskTier.info,
            RiskTier.reversible,
        }, phrase.skill
    joined = index_phrases(FAST_PHRASES, SHELL_PHRASES)
    assert lookup("save this setup", joined) is None
    assert lookup("clear the desk", joined) is None
    held = desk.run(SAVE_SETUP_SKILL, 1.0, name="Morning", replace=True)
    assert held.ok is False
    assert "needs to be confirmed" in held.summary


def test_shell_patterns_do_not_collide_with_the_listen_table() -> None:
    joined = index_phrases(FAST_PHRASES, SHELL_PHRASES)

    assert len(joined) == sum(
        len(phrase.patterns) for phrase in (*FAST_PHRASES, *SHELL_PHRASES)
    )
    # Paired negative: joining is what refuses ambiguity, so a shared pattern raises.
    clash = FastPhrase(
        patterns=("stop",),
        kind=PhraseKind.gateway,
        description="A pattern Stage 4 already owns.",
        skill=LIST_PANELS_SKILL,
        capability=Capability.shell_layout,
    )
    with pytest.raises(ValueError, match="two phrases"):
        index_phrases(FAST_PHRASES, (clash,))


def test_every_shell_pattern_is_already_normalised() -> None:
    patterns = [pattern for phrase in SHELL_PHRASES for pattern in phrase.patterns]

    assert len(patterns) == 35
    for pattern in patterns:
        assert pattern == normalize(pattern), pattern


def test_setup_phrase_resolution_is_exact_not_fuzzy() -> None:
    saved = ["Morning setup", "Evening"]

    assert resolve_setup_phrase("morning setup", saved) == "Morning setup"
    assert resolve_setup_phrase("  MORNING   Setup. ", saved) == "Morning setup"
    # A near miss reaches the model, which can ask which one was meant.
    assert resolve_setup_phrase("morning setups", saved) is None
    assert resolve_setup_phrase("morning", saved) is None
    assert resolve_setup_phrase("", saved) is None
    assert resolve_setup_phrase("morning setup", []) is None


def test_a_spoken_phrase_reaches_the_gateway_and_opens_a_panel(desk: Desk) -> None:
    routed = desk.router().route(spoken("open a note"), desk.wire, 1.0)

    assert routed.outcome is RouteOutcome.fast_path
    assert routed.phrase is not None
    assert routed.phrase.skill == OPEN_SKILL
    assert desk.titles() == ["Note"]
    assert 0.0 < routed.latency_ms < 50.0


def test_touch_and_voice_reach_the_same_skill(desk: Desk) -> None:
    """One handler, counted twice: a panel that closed has one place to look."""
    calls: list[str] = []
    spec = desk.registry.get(CLOSE_SKILL)
    original = spec.handler

    def counted(context: SkillContext, request: SkillRequest) -> SkillResult:
        calls.append(request.skill)
        return original(context, request)

    # `SkillSpec` is frozen so a tier cannot be lowered after registration; this registry is
    # built fresh per test, so replacing the handler here reaches nothing else.
    object.__setattr__(spec, "handler", counted)

    desk.open_note("First")
    # The touch path: the request an interaction controller builds.
    touched = desk.gateway.execute(
        desk.wire, SkillRequest(skill=CLOSE_SKILL, arguments={"panel_id": FOCUSED}), 2.0
    )
    desk.open_note("Second", at_s=3.0)
    # The voice path: the same skill, chosen from a static table.
    said = desk.router().route(spoken("close that"), desk.wire, 4.0)

    assert touched.ok is True
    assert said.outcome is RouteOutcome.fast_path
    assert calls == [CLOSE_SKILL, CLOSE_SKILL]
    assert desk.panels.workspace.visible_panels() == ()


def test_an_unarmed_desk_hears_a_shell_phrase_and_refuses_to_act(desk: Desk) -> None:
    routed = desk.router().route(spoken("open a note"), None, 1.0)

    assert routed.outcome is RouteOutcome.unarmed
    assert desk.panels.workspace.panels == ()


def test_a_desk_with_no_shell_table_does_not_hear_a_shell_phrase(desk: Desk) -> None:
    """The default index is Stage 4's own, so an industrial desk is unchanged."""
    silent = Silent()
    plain = FastPathRouter(desk.gateway, silent, silent)

    routed = plain.route(spoken("open a note"), desk.wire, 1.0)

    assert routed.outcome is RouteOutcome.needs_model
    assert desk.panels.workspace.panels == ()
    # Paired positive: the same router still answers a Stage 4 phrase.
    answered = plain.route(spoken("is it calibrated"), desk.wire, 2.0)
    assert answered.outcome is RouteOutcome.fast_path


# --- The audit trail. ---------------------------------------------------------------


def test_every_shell_request_writes_one_audit_line(desk: Desk) -> None:
    panel_id = desk.open_note()
    desk.run(MOVE_SKILL, 2.0, panel_id=panel_id, x_mm=300.0, y_mm=200.0)
    desk.run(LIST_PANELS_SKILL, 3.0)
    desk.run(SAVE_SETUP_SKILL, 4.0, name="Morning", replace=False)

    executed = [line for line in desk.audit.read_all() if line.get("event") == "execute"]
    assert [str(line["skill"]) for line in executed] == [
        OPEN_SKILL,
        MOVE_SKILL,
        LIST_PANELS_SKILL,
        SAVE_SETUP_SKILL,
    ]
    assert [line["allowed"] for line in executed] == [True, True, True, False]
