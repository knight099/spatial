"""Stage 3 Task 9: undo, and the rules that keep it from becoming a back door.

A reversal is a skill request, so it is authorised again. These tests assert that
literally: narrow the licence after the action, and the undo is refused. They also
assert the boring bounds — one session, five minutes, twenty entries — because an
unbounded undo journal is an unbounded record of what a person did.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from core.do.identity import Role  # grouped with the other identity imports
from core.do.policy import Decision, PolicyEngine
from core.do.registry import SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.session import (
    SessionExpired,
    SessionStore,
)
from core.do.tokens import EVERY_CAPABILITY, Capability, CapabilityToken
from core.do.undo import UNDO_DEPTH, UNDO_WINDOW_S, NothingToUndo, Reversal, UndoJournal
from tests.test_stage3_gateway import SECRET, Desk, credentials


def hide(desk: Desk, handle_id: str, now_s: float) -> SkillResult:
    return desk.gateway.execute(
        desk.wire, SkillRequest(skill="surface.hide_panel", arguments={"handle_id": handle_id}),
        now_s,
    )


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_a_reversible_action_records_a_reversal_and_undo_restores_it(desk: Desk) -> None:
    handle_id = desk.panel_handle("SOP")
    assert desk.host.panels()[1].visible is True
    assert hide(desk, handle_id, 1.0).ok is True
    assert desk.host.panels()[1].visible is False
    entry = desk.gateway.peek_undo(desk.session.id, 2.0)
    assert entry is not None
    assert entry.reversal.skill == "surface.show_panel"
    assert entry.reversal.label == "show that panel again"
    result = desk.gateway.undo(desk.wire, 3.0)
    assert result.ok is True
    assert desk.host.panels()[1].visible is True
    assert desk.gateway.peek_undo(desk.session.id, 4.0) is None


def test_an_info_skill_records_nothing(desk: Desk) -> None:
    assert desk.gateway.execute(desk.wire, SkillRequest(skill="surface.list_panels"), 1.0).ok
    assert desk.gateway.execute(desk.wire, SkillRequest(skill="files.list"), 2.0).ok
    assert desk.journal.depth(desk.session.id) == 0
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 3.0)


def test_a_consequential_skill_records_nothing_either(desk: Desk) -> None:
    """`files.write` promises no undo, so it must not leave one in the journal."""
    handle_id = desk.file_handle("notes.txt")
    request = SkillRequest(
        skill="files.write", arguments={"handle_id": handle_id, "text": "changed"}
    )
    confirmation_id = desk.gateway.request_confirmation(desk.session.id, request, 1.0)
    assert desk.gateway.execute(
        desk.wire, request.model_copy(update={"confirmation_id": confirmation_id}), 2.0
    ).ok is True
    assert desk.journal.depth(desk.session.id) == 0


def test_undoing_a_move_restores_the_exact_prior_bounds(desk: Desk) -> None:
    handle_id = desk.panel_handle("Parts")
    before = desk.surface.view(desk.session.id, handle_id).bounds_m
    assert before == (0.5, 0.6, 0.2, 0.1)
    moved = desk.gateway.execute(
        desk.wire,
        SkillRequest(
            skill="surface.move_panel",
            arguments={"handle_id": handle_id, "x_m": 1.25, "y_m": 0.05},
        ),
        1.0,
    )
    assert moved.ok is True
    assert desk.surface.view(desk.session.id, handle_id).bounds_m == (1.25, 0.05, 0.2, 0.1)
    assert desk.gateway.undo(desk.wire, 2.0).ok is True
    assert desk.surface.view(desk.session.id, handle_id).bounds_m == before


def test_a_reversal_goes_through_the_policy_engine(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    judged: list[str] = []
    real_evaluate = desk.policy.evaluate

    def spy(request: SkillRequest, token: CapabilityToken, now_s: float) -> Decision:
        judged.append(request.skill)
        return real_evaluate(request, token, now_s)

    monkeypatch.setattr(desk.policy, "evaluate", spy)
    assert desk.gateway.undo(desk.wire, 2.0).ok is True
    assert judged == ["surface.show_panel"]


def test_an_undo_is_refused_once_the_licence_no_longer_allows_it(desk: Desk) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    desk.policy.narrow_licence(EVERY_CAPABILITY - {Capability.surface_write})
    result = desk.gateway.undo(desk.wire, 2.0)
    assert result.ok is False
    assert "licence" in result.summary
    # Still hidden: a refused reversal must not half-apply.
    assert desk.host.panels()[1].visible is False
    undos = [line for line in desk.audit.read_all() if line.get("event") == "undo"]
    assert len(undos) == 1
    assert undos[0]["allowed"] is False


def test_undo_is_scoped_to_the_session_that_acted(desk: Desk, tmp_path: Path) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    other_store = SessionStore(credentials(Role.approver))
    stranger = other_store.login("who", SECRET, 0.0)
    assert stranger.id != desk.session.id
    assert desk.journal.peek(stranger.id, 2.0) is None
    _, stranger_wire = desk.minter.mint(stranger, EVERY_CAPABILITY, 2.0)
    with pytest.raises(SessionExpired):
        # The gateway's own session store never saw this session, so the undo cannot
        # even be attempted — a token alone is not a session.
        desk.gateway.undo(stranger_wire, 2.0)


def test_undo_expires_with_its_window(desk: Desk) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    assert desk.gateway.peek_undo(desk.session.id, 1.0 + UNDO_WINDOW_S - 1.0) is not None
    assert desk.gateway.peek_undo(desk.session.id, 1.0 + UNDO_WINDOW_S + 1.0) is None
    # A fresh token: the five-minute token TTL is shorter than the undo window, so the
    # old wire would fail for the wrong reason.
    _, later_wire = desk.gateway.issue_token(desk.session.id, 1.0 + UNDO_WINDOW_S)
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(later_wire, 1.0 + UNDO_WINDOW_S + 1.0)


def test_the_journal_is_depth_bounded_per_session(tmp_path: Path) -> None:
    shallow = Desk(tmp_path, journal=UndoJournal(depth=2))
    handles = [handle_id for handle_id, _ in shallow.surface.surface(shallow.session.id)]
    for index in range(4):
        assert hide(shallow, handles[index % 2], 1.0 + index).ok is True
    assert shallow.journal.depth(shallow.session.id) == 2
    assert UNDO_DEPTH == 20


def test_an_undo_is_not_itself_undoable(desk: Desk) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    assert desk.gateway.undo(desk.wire, 2.0).ok is True
    assert desk.journal.depth(desk.session.id) == 1  # the one spent entry, marked undone
    assert desk.gateway.peek_undo(desk.session.id, 3.0) is None
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 3.0)


def test_a_failed_reversal_leaves_the_entry_spent(desk: Desk) -> None:
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 1.0).ok is True
    desk.surface.forget(desk.session.id)  # the handle the reversal names is now stale
    result = desk.gateway.undo(desk.wire, 2.0)
    assert result.ok is False
    assert "failed" in result.summary
    assert desk.gateway.peek_undo(desk.session.id, 3.0) is None


def test_every_undo_is_audited_including_the_empty_one(desk: Desk) -> None:
    with pytest.raises(NothingToUndo):
        desk.gateway.undo(desk.wire, 1.0)
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 2.0).ok is True
    assert desk.gateway.undo(desk.wire, 3.0).ok is True
    undos = [line for line in desk.audit.read_all() if line.get("event") == "undo"]
    assert len(undos) == 2
    assert [line["allowed"] for line in undos] == [False, True]
    assert undos[1]["reversal_skill"] == "surface.show_panel"


def test_undo_describe_reads_the_journal_without_spending_it(desk: Desk) -> None:
    described = desk.gateway.execute(desk.wire, SkillRequest(skill="do.undo_describe"), 1.0)
    assert described.ok is True
    assert described.data["label"] is None
    handle_id = desk.panel_handle("SOP")
    assert hide(desk, handle_id, 2.0).ok is True
    described = desk.gateway.execute(desk.wire, SkillRequest(skill="do.undo_describe"), 3.0)
    assert described.data["label"] == "show that panel again"
    assert desk.journal.depth(desk.session.id) == 1
    assert desk.gateway.peek_undo(desk.session.id, 4.0) is not None


def test_a_reversible_skill_needs_a_reverser_to_be_registered(desk: Desk) -> None:
    with pytest.raises(ValueError, match="no reverser"):
        desk.registry.register(
            SkillSpec(
                name="surface.tilt_panel",
                tier=RiskTier.reversible,
                capabilities=frozenset({Capability.surface_write}),
                argument_schema={},
                handler=lambda context, request: SkillResult(ok=True, summary="tilted"),
                description="tilt a panel",
            )
        )
    assert "surface.tilt_panel" not in desk.registry.names()


def test_every_reversible_builtin_declares_a_reverser(desk: Desk) -> None:
    reversible = [
        spec for spec in desk.registry.specs() if spec.tier is RiskTier.reversible
    ]
    # Five from Stage 3 (surface and files), four more from Stage 4's SOP skills.
    assert len(reversible) == 9
    for spec in reversible:
        assert spec.reverser is not None, spec.name


def test_a_reversal_holds_scalars_and_nothing_else() -> None:
    for hostile in ({"nested": {"x": 1}}, {"listy": [1.0]}, {"blob": b"x"}):
        with pytest.raises(ValidationError):
            Reversal(skill="surface.show_panel", arguments=hostile)  # type: ignore[arg-type]
    fine = Reversal(
        skill="surface.move_panel", arguments={"handle_id": "h", "x_m": 0.5, "flag": True}
    )
    assert fine.arguments["x_m"] == 0.5


def test_a_journal_needs_positive_bounds() -> None:
    with pytest.raises(ValueError, match="positive"):
        UndoJournal(depth=0)
    with pytest.raises(ValueError, match="positive"):
        UndoJournal(window_s=0.0)


def test_the_policy_engine_is_the_one_the_gateway_uses(desk: Desk) -> None:
    """No second engine hiding inside the gateway: narrowing the one we hold bites."""
    assert isinstance(desk.gateway.policy, PolicyEngine)
    assert desk.gateway.policy is desk.policy
    assert desk.gateway.journal is desk.journal
