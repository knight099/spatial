"""Stage 6B Task 2: the mutations, and the line between intent and feasibility.

Nothing here has a desk. That is the point of the split: `WorkspaceManager` records what the
operator asked for, and `layout.py` — Task 3 — is the only thing that asks whether the desk has
room. A test that needed a `DeskSenseState` to check that "move" moved something would be
testing the wrong module.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from core.shell.models import MIN_PANEL_MM, Panel, PanelKind, Workspace
from core.shell.workspace import (
    DEFAULT_SIZE_MM,
    PanelLimitReached,
    UnknownPanel,
    WorkspaceManager,
    next_z,
)


def empty() -> Workspace:
    return Workspace(id="w1", name="Desk")


def manager(*, max_panels: int = 12) -> WorkspaceManager:
    return WorkspaceManager(empty(), max_panels=max_panels)


def with_two() -> tuple[WorkspaceManager, str, str]:
    shell = manager()
    _, first = shell.open(PanelKind.note, "Notes")
    _, second = shell.open(PanelKind.clock, "Clock")
    return shell, first, second


# --- Opening. ------------------------------------------------------------------


def test_opening_mints_a_readable_id_focuses_it_and_puts_it_on_top() -> None:
    shell = manager()

    first_workspace, first = shell.open(PanelKind.note, "Notes")
    second_workspace, second = shell.open(PanelKind.note, "Shopping")

    assert (first, second) == ("note-1", "note-2")
    assert first_workspace.focused == "note-1"
    assert second_workspace.focused == "note-2"
    assert second_workspace.panels[-1].z > first_workspace.panels[-1].z
    top = second_workspace.top_panel()
    assert top is not None and top.id == "note-2"
    assert second_workspace.panel("note-1") is not None


def test_a_reopened_id_does_not_collide_with_one_already_on_the_desk() -> None:
    """Ids are minted from the panels present, so a reloaded workspace keeps minting safely."""
    shell, first, _ = with_two()
    shell.close(first)

    _, reopened = shell.open(PanelKind.clock, "Second clock")

    assert reopened == "clock-2"
    assert {panel.id for panel in shell.workspace.panels} == {"clock-1", "clock-2"}


def test_an_opened_panel_states_no_preference_unless_one_was_given() -> None:
    """The desk origin is not a way to say "anywhere"; `None` is."""
    shell = manager()

    workspace, panel_id = shell.open(PanelKind.clock, "Clock")
    placed = workspace.panel(panel_id)
    assert placed is not None
    assert placed.preferred_origin_mm is None
    assert placed.size_mm == DEFAULT_SIZE_MM

    workspace, asked = shell.open(PanelKind.note, "Notes", preferred_origin_mm=(400.0, 250.0))
    stated = workspace.panel(asked)
    assert stated is not None
    assert stated.preferred_origin_mm == (400.0, 250.0)
    assert stated.origin_mm == (400.0, 250.0)


def test_the_panel_limit_raises_with_a_plain_message() -> None:
    shell = manager(max_panels=2)
    shell.open(PanelKind.note, "One")
    shell.open(PanelKind.note, "Two")

    with pytest.raises(PanelLimitReached, match="close one first"):
        shell.open(PanelKind.note, "Three")

    # Paired positive: closing one makes room again, so the limit is a count and not a latch.
    shell.close("note-1")
    _, opened = shell.open(PanelKind.note, "Three")
    assert opened == "note-1"


# --- Closing, hiding, focus. ---------------------------------------------------


def test_closing_the_focused_panel_moves_focus_to_the_next_top_panel() -> None:
    """"close that" then "make it bigger" has to mean something."""
    shell, first, second = with_two()
    assert shell.workspace.focused == second

    workspace = shell.close(second)

    assert workspace.focused == first
    assert workspace.panel(second) is None


def test_closing_the_last_panel_clears_focus() -> None:
    shell = manager()
    _, only = shell.open(PanelKind.note, "Notes")

    workspace = shell.close(only)

    assert workspace.panels == ()
    assert workspace.focused is None


def test_hiding_the_focused_panel_hands_focus_to_a_visible_one() -> None:
    """A focused hidden panel is a state `Workspace` refuses to hold, so `hide` resolves it."""
    shell, first, second = with_two()

    workspace = shell.hide(second)

    hidden = workspace.panel(second)
    assert hidden is not None and hidden.visible is False
    assert workspace.focused == first
    # And hiding the only visible panel leaves nothing focused rather than an invalid pair.
    assert shell.hide(first).focused is None


def test_focus_shows_a_hidden_panel_and_raises_it_to_the_top() -> None:
    shell, first, second = with_two()
    shell.hide(first)

    workspace = shell.focus(first)

    focused = workspace.panel(first)
    assert focused is not None
    assert focused.visible is True
    assert workspace.focused == first
    top = workspace.top_panel()
    assert top is not None and top.id == first
    assert focused.z > (workspace.panel(second) or focused).z


def test_focus_keeps_every_z_unique() -> None:
    shell, first, second = with_two()

    workspace = shell.focus(first)

    zs = [panel.z for panel in workspace.panels]
    assert len(set(zs)) == len(zs)
    assert next_z(workspace) > max(zs)
    assert workspace.panel(second) is not None


def test_showing_a_hidden_panel_does_not_steal_focus() -> None:
    """"show my notes" is not "work on my notes"; `focus` is the phrase that means that."""
    shell, first, second = with_two()
    shell.hide(first)

    workspace = shell.show(first)

    shown = workspace.panel(first)
    assert shown is not None and shown.visible is True
    assert workspace.focused == second


# --- Geometry: intent here, feasibility in Task 3. -----------------------------


def test_move_is_not_clamped_here_and_records_the_preference() -> None:
    """A move off the desk is recorded, then refused by layout with a reason.

    Clamping here would make "put it on the left" silently land somewhere else with nothing
    able to say why, because the manager has no desk to explain.
    """
    shell, first, _ = with_two()

    workspace = shell.move(first, (-500.0, 4000.0))

    moved = workspace.panel(first)
    assert moved is not None
    assert moved.origin_mm == (-500.0, 4000.0)
    assert moved.preferred_origin_mm == (-500.0, 4000.0)


def test_resize_below_the_minimum_is_clamped_not_rejected() -> None:
    """A drag toward zero stops; rejecting mid-drag would make the panel jump."""
    shell, first, _ = with_two()

    workspace = shell.resize(first, (5.0, 5.0))

    resized = workspace.panel(first)
    assert resized is not None
    assert resized.size_mm == MIN_PANEL_MM
    # Paired positive: a legal size is taken verbatim, so the clamp is a floor not a constant.
    grown = shell.resize(first, (300.0, 220.0)).panel(first)
    assert grown is not None and grown.size_mm == (300.0, 220.0)


def test_resizing_does_not_move_the_panel() -> None:
    shell, first, _ = with_two()
    shell.move(first, (250.0, 150.0))

    resized = shell.resize(first, (200.0, 140.0)).panel(first)

    assert resized is not None
    assert resized.origin_mm == (250.0, 150.0)


# --- Pinning and reordering. ---------------------------------------------------


def test_a_pinned_panel_is_marked_and_survives_a_reorder() -> None:
    shell, first, second = with_two()

    shell.pin(first)
    workspace = shell.reorder_after(first, second)

    pinned = workspace.panel(first)
    assert pinned is not None
    assert pinned.pinned is True
    assert pinned.z > (workspace.panel(second) or pinned).z
    # And unpinning is the reverse, so `pinned` is a state rather than a one-way door.
    unpinned = shell.unpin(first).panel(first)
    assert unpinned is not None and unpinned.pinned is False


def test_reordering_keeps_z_unique_by_shifting_the_panels_above() -> None:
    shell = manager()
    _, bottom = shell.open(PanelKind.note, "Bottom")
    _, middle = shell.open(PanelKind.clock, "Middle")
    _, top = shell.open(PanelKind.timer, "Top")

    workspace = shell.reorder_after(top, bottom)

    order = [panel.id for panel in workspace.visible_panels()]
    assert order == [bottom, top, middle]
    zs = [panel.z for panel in workspace.panels]
    assert len(set(zs)) == len(zs)


def test_reordering_a_panel_after_itself_changes_nothing() -> None:
    shell, first, _ = with_two()
    before = shell.workspace

    assert shell.reorder_after(first, first) == before


# --- The two rules that hold across every mutation. ---------------------------


MUTATORS: tuple[tuple[str, Callable[[WorkspaceManager, str], object]], ...] = (
    ("close", lambda shell, panel_id: shell.close(panel_id)),
    ("hide", lambda shell, panel_id: shell.hide(panel_id)),
    ("show", lambda shell, panel_id: shell.show(panel_id)),
    ("move", lambda shell, panel_id: shell.move(panel_id, (10.0, 10.0))),
    ("resize", lambda shell, panel_id: shell.resize(panel_id, (200.0, 150.0))),
    ("focus", lambda shell, panel_id: shell.focus(panel_id)),
    ("pin", lambda shell, panel_id: shell.pin(panel_id)),
    ("unpin", lambda shell, panel_id: shell.unpin(panel_id)),
    ("reorder_after", lambda shell, panel_id: shell.reorder_after(panel_id, "note-1")),
)


@pytest.mark.parametrize(("name", "mutate"), MUTATORS, ids=[name for name, _ in MUTATORS])
def test_unknown_panel_raises_on_every_mutation(
    name: str, mutate: Callable[[WorkspaceManager, str], object]
) -> None:
    """Parametrised over every mutator, so a new one without the check fails the suite."""
    shell = manager()
    shell.open(PanelKind.note, "Notes")

    with pytest.raises(UnknownPanel, match="no panel 'nobody'"):
        mutate(shell, "nobody")
    # Paired positive: the same call against a panel that exists does not raise, so this is not
    # passing because every mutator raises.
    mutate(shell, "note-1")


def test_the_mutator_list_covers_every_public_mutation() -> None:
    """The parametrised test is only worth anything if nothing is missing from its list."""
    covered = {name for name, _ in MUTATORS} | {"open"}
    public = {
        name
        for name in dir(WorkspaceManager)
        if not name.startswith("_") and callable(getattr(WorkspaceManager, name))
    }
    assert public == covered, sorted(public ^ covered)


@pytest.mark.parametrize(("name", "mutate"), MUTATORS, ids=[name for name, _ in MUTATORS])
def test_every_mutation_returns_a_new_workspace_and_leaves_the_old_one_alone(
    name: str, mutate: Callable[[WorkspaceManager, str], object]
) -> None:
    shell = manager()
    shell.open(PanelKind.note, "Notes")
    shell.open(PanelKind.clock, "Clock")
    before = shell.workspace

    mutate(shell, "clock-1")

    assert shell.workspace is not before, name
    assert before == Workspace.model_validate(before.model_dump()), name
    assert [panel.id for panel in before.panels] == ["note-1", "clock-1"], name
    assert before.focused == "clock-1", name


def test_a_mutation_that_would_break_an_invariant_raises_rather_than_copying_past_it() -> None:
    """`model_copy` skips validators, so every mutation is built through `with_panels`.

    Asserted directly: handing `with_panels` a duplicate z raises, which is what makes the
    manager's own guarantees more than a comment.
    """
    shell, first, second = with_two()
    duplicated = tuple(
        panel.model_copy(update={"z": 7}) for panel in shell.workspace.panels
    )

    with pytest.raises(ValidationError, match="z-values must be unique"):
        shell.workspace.with_panels(duplicated, focused=first)

    hidden = tuple(
        panel.model_copy(update={"visible": False}) if panel.id == second else panel
        for panel in shell.workspace.panels
    )
    with pytest.raises(ValidationError, match="is hidden"):
        shell.workspace.with_panels(hidden, focused=second)


def test_the_manager_holds_the_current_workspace_after_every_call() -> None:
    shell, first, _ = with_two()

    returned = shell.move(first, (300.0, 200.0))

    assert shell.workspace is returned
    assert isinstance(returned.panels[0], Panel)
