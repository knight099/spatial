"""Stage 6B Task 4: named setups, and the promise that a setup is a preference.

The load-bearing test in this file is `test_recall_asks_desk_sense_afresh`: a setup that came
back as absolute coordinates would put a panel on top of whatever is on the desk now, which is
the one thing this whole stage is built not to do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.shell.layout import resolve_layout
from core.shell.models import MAX_PANELS, PanelKind, Setup, Workspace
from core.shell.persistence import (
    BadSetupName,
    SetupRepository,
    WorkspaceRepository,
    setup_id,
)
from core.shell.setups import SetupExists, SetupManager, SetupTooLarge, UnknownSetup
from core.shell.workspace import WorkspaceManager
from tests.test_stage6b_layout import ALL_CELLS, desk, placed

NOW_S = 1_700_000_000.0


def manager(tmp_path: Path) -> SetupManager:
    return SetupManager(SetupRepository(tmp_path / "setups"))


def desk_with_two_panels() -> WorkspaceManager:
    shell = WorkspaceManager(Workspace(id="w1", name="Desk"))
    shell.open(PanelKind.note, "Notes", preferred_origin_mm=(100.0, 100.0))
    shell.open(PanelKind.clock, "Clock", preferred_origin_mm=(500.0, 400.0))
    return shell


# --- Recall is a preference, not a command. ------------------------------------


def test_recall_asks_desk_sense_afresh(tmp_path: Path) -> None:
    """Saved on a clear desk, recalled onto a cluttered one: the panels move, and say so."""
    setups = manager(tmp_path)
    shell = desk_with_two_panels()
    setups.save(shell.workspace, "Morning setup", NOW_S)

    clear = resolve_layout(shell.workspace, desk())
    assert [item.honoured_preference for item in clear] == [True, True]

    recalled = setups.recall("morning setup", Workspace(id="w1", name="Desk"))
    covering = frozenset((col, row) for col, row in ALL_CELLS if col < 8)
    cluttered = resolve_layout(recalled, desk(occupied=covering))

    assert len(placed(cluttered)) == 2
    for placement in cluttered:
        assert placement.honoured_preference is False
        assert "something is there" in placement.reason
        assert placement.bounds_mm is not None
        assert placement.bounds_mm.x_mm >= 800.0


def test_a_recalled_panel_keeps_its_size_title_kind_and_config(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    shell = WorkspaceManager(Workspace(id="w1", name="Desk"))
    shell.open(
        PanelKind.timer,
        "Bake",
        preferred_origin_mm=(300.0, 200.0),
        size_mm=(240.0, 150.0),
        config={"minutes": 12, "chime": True},
    )
    setups.save(shell.workspace, "Baking", NOW_S)

    recalled = setups.recall("Baking", Workspace(id="w1", name="Desk"))

    assert len(recalled.panels) == 1
    panel = recalled.panels[0]
    assert panel.kind is PanelKind.timer
    assert panel.title == "Bake"
    assert panel.size_mm == (240.0, 150.0)
    assert panel.preferred_origin_mm == (300.0, 200.0)
    assert dict(panel.config) == {"minutes": 12, "chime": True}


def test_a_panel_that_stated_no_preference_is_saved_as_stating_none(tmp_path: Path) -> None:
    """Otherwise a position the desk chose comes back as one the operator asked for."""
    setups = manager(tmp_path)
    shell = WorkspaceManager(Workspace(id="w1", name="Desk"))
    shell.open(PanelKind.note, "Notes")
    setups.save(shell.workspace, "Plain", NOW_S)

    saved = setups.get("Plain").panels[0]
    recalled = setups.recall("Plain", Workspace(id="w1", name="Desk"))

    assert saved.preferred_origin_mm is None
    assert recalled.panels[0].preferred_origin_mm is None
    # Paired positive: a stated preference does survive, so `None` is a fact and not a bug.
    shell.move("note-1", (450.0, 350.0))
    setups.save(shell.workspace, "Stated", NOW_S)
    assert setups.get("Stated").panels[0].preferred_origin_mm == (450.0, 350.0)


def test_recall_preserves_pinned_panels(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    saved = desk_with_two_panels()
    setups.save(saved.workspace, "Evening", NOW_S)

    current = WorkspaceManager(Workspace(id="w1", name="Desk"))
    current.open(PanelKind.reference, "Wiring diagram", preferred_origin_mm=(700.0, 100.0))
    current.open(PanelKind.note, "Scratch")
    current.pin("reference-1")

    recalled = setups.recall("Evening", current.workspace)

    kinds = sorted(panel.kind.value for panel in recalled.panels)
    assert kinds == ["clock", "note", "reference"]
    pinned = recalled.panel("reference-1")
    assert pinned is not None and pinned.pinned is True
    # The unpinned one is gone: a recall replaces the desk apart from what was pinned.
    assert all(panel.title != "Scratch" for panel in recalled.panels)


def test_a_recall_puts_the_panel_that_was_on_top_back_on_top(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    shell = desk_with_two_panels()
    shell.focus("note-1")
    setups.save(shell.workspace, "Ordered", NOW_S)

    recalled = setups.recall("Ordered", Workspace(id="w1", name="Desk"))

    order = [panel.title for panel in recalled.visible_panels()]
    assert order == ["Clock", "Notes"]
    top = recalled.top_panel()
    assert top is not None and top.title == "Notes"


def test_recall_of_a_setup_with_more_panels_than_the_limit_raises_clearly(
    tmp_path: Path,
) -> None:
    setups = SetupManager(SetupRepository(tmp_path / "setups"), max_panels=4)
    crowded = WorkspaceManager(Workspace(id="w1", name="Desk"))
    for index in range(4):
        crowded.open(PanelKind.note, f"Note {index + 1}")
    setups.save(crowded.workspace, "Crowded", NOW_S)

    current = WorkspaceManager(Workspace(id="w1", name="Desk"))
    current.open(PanelKind.reference, "Pinned")
    current.pin("reference-1")

    with pytest.raises(SetupTooLarge, match="more than the 4 this desk holds"):
        setups.recall("Crowded", current.workspace)

    # Paired positive: with nothing pinned the same setup recalls, so the limit is arithmetic
    # over what is actually on the desk and not a refusal of the setup itself.
    recalled = setups.recall("Crowded", Workspace(id="w1", name="Desk"))
    assert len(recalled.panels) == 4


# --- Names. --------------------------------------------------------------------


@pytest.mark.parametrize(
    "spoken", ["morning setup", "Morning Setup.", "  MORNING   setup ", "Morning setup!"]
)
def test_setup_names_are_normalised(tmp_path: Path, spoken: str) -> None:
    """Stage 4's `normalize`, so a spoken phrase and a saved name agree about one name."""
    setups = manager(tmp_path)
    setups.save(desk_with_two_panels().workspace, "morning setup", NOW_S)

    recalled = setups.recall(spoken, Workspace(id="w1", name="Desk"))

    assert len(recalled.panels) == 2
    assert setup_id(spoken) == "morning setup"
    # Paired negative: a different name is a different setup, so this is not matching everything.
    with pytest.raises(UnknownSetup):
        setups.recall("evening setup", Workspace(id="w1", name="Desk"))


def test_the_display_name_keeps_the_operators_own_capitals(tmp_path: Path) -> None:
    setups = manager(tmp_path)

    saved = setups.save(desk_with_two_panels().workspace, "  Morning Setup ", NOW_S)

    assert saved.name == "Morning Setup"
    assert saved.id == "morning setup"


def test_a_name_with_nothing_in_it_is_refused(tmp_path: Path) -> None:
    """`"..."` normalises to nothing, and a setup addressed by nothing is a file called `.json`."""
    setups = manager(tmp_path)

    with pytest.raises(BadSetupName):
        setups.save(desk_with_two_panels().workspace, "...", NOW_S)


def test_a_name_cannot_reach_out_of_the_setup_directory(tmp_path: Path) -> None:
    setups = manager(tmp_path)

    saved = setups.save(desk_with_two_panels().workspace, "../../etc/passwd", NOW_S)

    assert saved.id == "etc passwd"
    written = sorted(path.name for path in (tmp_path / "setups").iterdir())
    assert written == ["etc-passwd.setup.json"]
    assert not (tmp_path.parent / "etc").exists()


# --- Overwriting, deleting, renaming. -----------------------------------------


def test_duplicate_save_overwrites_only_when_asked(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    setups.save(desk_with_two_panels().workspace, "Morning", NOW_S)

    with pytest.raises(SetupExists, match="already saved"):
        setups.save(Workspace(id="w1", name="Desk"), "Morning", NOW_S + 60.0)
    assert len(setups.get("Morning").panels) == 2

    replaced = setups.save(
        Workspace(id="w1", name="Desk"), "Morning", NOW_S + 60.0, replace=True
    )
    assert replaced.panels == ()
    assert setups.get("Morning").created_at_s == NOW_S + 60.0


def test_delete_then_recall_raises_unknown_setup(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    setups.save(desk_with_two_panels().workspace, "Morning", NOW_S)
    assert [setup.name for setup in setups.list()] == ["Morning"]

    setups.delete("morning")

    assert setups.list() == ()
    with pytest.raises(UnknownSetup, match="no setup called 'Morning'"):
        setups.recall("Morning", Workspace(id="w1", name="Desk"))
    with pytest.raises(UnknownSetup):
        setups.delete("Morning")


def test_renaming_moves_the_panels_and_frees_the_old_name(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    setups.save(desk_with_two_panels().workspace, "Morning", NOW_S)

    renamed = setups.rename("Morning", "Early shift")

    assert renamed.name == "Early shift"
    assert len(renamed.panels) == 2
    assert [setup.name for setup in setups.list()] == ["Early shift"]
    with pytest.raises(UnknownSetup):
        setups.get("Morning")


def test_renaming_onto_a_name_in_use_is_refused(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    setups.save(desk_with_two_panels().workspace, "Morning", NOW_S)
    setups.save(Workspace(id="w1", name="Desk"), "Evening", NOW_S)

    with pytest.raises(SetupExists, match="already saved"):
        setups.rename("Morning", "Evening")

    assert len(setups.get("Morning").panels) == 2
    assert setups.get("Evening").panels == ()
    # Renaming to the same name is not a collision with itself.
    assert setups.rename("Morning", "morning").id == "morning"
    assert len(setups.get("Morning").panels) == 2


def test_the_list_is_in_a_stable_order_regardless_of_when_things_were_saved(
    tmp_path: Path,
) -> None:
    setups = manager(tmp_path)
    for index, name in enumerate(["Zebra", "apple", "Mango"]):
        setups.save(Workspace(id="w1", name="Desk"), name, NOW_S + index)

    assert [setup.name for setup in setups.list()] == ["apple", "Mango", "Zebra"]


# --- Persistence. --------------------------------------------------------------


def test_workspace_survives_a_restart(tmp_path: Path) -> None:
    """A new repository over the same directory, and the same workspace comes back whole."""
    shell = desk_with_two_panels()
    shell.focus("note-1")
    shell.pin("clock-1")
    WorkspaceRepository(tmp_path / "state").save(shell.workspace)

    reloaded = WorkspaceRepository(tmp_path / "state").load("w1")

    assert reloaded == shell.workspace
    assert reloaded.focused == "note-1"
    assert [panel.id for panel in reloaded.visible_panels()] == ["clock-1", "note-1"]
    pinned = reloaded.panel("clock-1")
    assert pinned is not None and pinned.pinned is True


def test_a_workspace_that_was_never_saved_loads_as_none(tmp_path: Path) -> None:
    repository = WorkspaceRepository(tmp_path / "state")

    assert repository.load_optional("w1") is None
    repository.save(Workspace(id="w1", name="Desk"))
    assert repository.load_optional("w1") == Workspace(id="w1", name="Desk")


def test_setup_round_trips_through_json(tmp_path: Path) -> None:
    setups = manager(tmp_path)
    shell = WorkspaceManager(Workspace(id="w1", name="Desk"))
    shell.open(
        PanelKind.list,
        "Shopping",
        preferred_origin_mm=(120.0, 340.0),
        size_mm=(200.0, 160.0),
        config={"items": "milk,bread", "checked": 1},
    )
    saved = setups.save(shell.workspace, "Weekly", NOW_S)

    from_disk = Setup.model_validate_json(saved.model_dump_json())

    assert from_disk == saved
    assert setups.get("Weekly") == saved
    assert dict(from_disk.panels[0].config) == {"items": "milk,bread", "checked": 1}


def test_a_recall_after_a_restart_is_the_same_recall(tmp_path: Path) -> None:
    """The whole point of persistence: the phrase works tomorrow morning."""
    manager(tmp_path).save(desk_with_two_panels().workspace, "Morning", NOW_S)

    fresh = SetupManager(SetupRepository(tmp_path / "setups"))
    recalled = fresh.recall("morning", Workspace(id="w1", name="Desk"))

    assert [panel.title for panel in recalled.visible_panels()] == ["Notes", "Clock"]
    assert fresh.max_panels == MAX_PANELS
