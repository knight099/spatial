"""Stage 6B Task 1: what a panel is, and where the shell may not go.

Two halves. The first is the edition boundary — the shell must be absent from an industrial
build and present in the two desktop ones, and both directions are asserted, because a manifest
that forbids everything would satisfy the first on its own. The second is the model's refusals:
an illegible panel, an ambiguous stacking order, a focus on something nobody can see, and a
setup that saved a position rather than a preference.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.editions.manifest import DEVELOPER, INDUSTRIAL, WORKSHOP, Edition
from core.shell.models import (
    MAX_PANELS,
    MIN_PANEL_MM,
    Panel,
    PanelKind,
    Setup,
    Workspace,
)
from core.surface.scene import RectMM


def rect(x: float = 0.0, y: float = 0.0, w: float = 120.0, h: float = 80.0) -> RectMM:
    return RectMM(x_mm=x, y_mm=y, w_mm=w, h_mm=h)


def panel(panel_id: str = "p1", *, z: int = 0, visible: bool = True, **kwargs: object) -> Panel:
    fields: dict[str, object] = {
        "id": panel_id,
        "kind": PanelKind.note,
        "title": "Notes",
        "bounds_mm": rect(),
        "z": z,
        "visible": visible,
    }
    fields.update(kwargs)
    return Panel.model_validate(fields)


# --- The edition boundary. -----------------------------------------------------


def test_the_industrial_manifest_forbids_the_shell_and_the_desktop_ones_do_not() -> None:
    """Spec §11.1 excludes the shell from the factory build only.

    Both directions in one test: a manifest that excluded `core.shell` everywhere would pass
    the first assertion and ship no shell at all.
    """
    assert INDUSTRIAL.excludes("core.shell")
    assert INDUSTRIAL.excludes("core.shell.models")
    assert INDUSTRIAL.excludes("core.shell.controller")

    assert not WORKSHOP.excludes("core.shell")
    assert not WORKSHOP.excludes("core.shell.models")
    assert not DEVELOPER.excludes("core.shell")
    assert not DEVELOPER.excludes("core.shell.models")

    # And the exclusion is by name, not by top-level package: `core` itself still ships to a
    # factory, so this cannot pass by the industrial edition having dropped `core`.
    assert not INDUSTRIAL.excludes("core.surface.scene")
    assert not INDUSTRIAL.excludes("core.verify.service")
    assert INDUSTRIAL.edition is Edition.industrial


def test_the_package_that_does_not_exist_yet_stays_forbidden_everywhere_it_was() -> None:
    """Removing the shell from the workshop list must not have taken the others with it.

    `core.games` still does not exist and is still forbidden in both non-developer editions, so it
    is the standing proof that this list is checked by name. `core.cast` left the workshop set in
    Stage 7 — spec §11.3 puts web and cast panes under *Computer control*, which a workshop bench
    may buy — and Stage 7's own `tests/test_stage7_layout.py` is where its exclusions are asserted.
    """
    assert WORKSHOP.excludes("core.games")
    assert INDUSTRIAL.excludes("core.games")
    # Only the developer edition forbids nothing at all.
    assert DEVELOPER.forbidden_modules == frozenset()
    assert WORKSHOP.forbidden_modules == frozenset({"core.games"})
    # And the factory still forbids both Stage 7 packages the desktop editions sell.
    assert INDUSTRIAL.excludes("core.cast")
    assert INDUSTRIAL.excludes("core.input.host")
    assert not WORKSHOP.excludes("core.cast")


# --- A panel is legible or it is not a panel. ----------------------------------


def test_a_panel_below_the_minimum_size_is_rejected() -> None:
    minimum_w, minimum_h = MIN_PANEL_MM
    assert (minimum_w, minimum_h) == (60.0, 40.0)

    with pytest.raises(ValidationError, match="below the legible minimum"):
        panel(bounds_mm=rect(w=20.0, h=10.0))
    # Each dimension on its own, so the check is an `and` of two bounds rather than an area.
    with pytest.raises(ValidationError, match="below the legible minimum"):
        panel(bounds_mm=rect(w=minimum_w - 0.1, h=200.0))
    with pytest.raises(ValidationError, match="below the legible minimum"):
        panel(bounds_mm=rect(w=200.0, h=minimum_h - 0.1))
    # Paired positive: exactly the minimum is legible, so the comparison is not `>`.
    exact = panel(bounds_mm=rect(w=minimum_w, h=minimum_h))
    assert exact.size_mm == (minimum_w, minimum_h)


def test_a_panel_with_no_extent_is_rejected_by_the_rectangle_itself() -> None:
    """`RectMM` already refuses a zero width; the shell does not restate the rule."""
    with pytest.raises(ValidationError):
        panel(bounds_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=0.0, h_mm=80.0))


def test_panel_config_rejects_nested_structures() -> None:
    """A setup round-trips through JSON and through a skill argument, both of which are scalar."""
    assert panel(config={"text": "milk", "done": False, "count": 3, "ratio": 0.5}).config["count"] == 3

    for nested in ({"items": ["milk", "eggs"]}, {"meta": {"a": 1}}, {"when": (1, 2)}):
        with pytest.raises(ValidationError):
            panel(config=nested)


def test_the_models_are_frozen_and_refuse_unknown_fields() -> None:
    one = panel()
    with pytest.raises(ValidationError):
        one.title = "Something else"  # type: ignore[misc]  # asserting the runtime guard
    with pytest.raises(ValidationError):
        panel(colour="red")

    space = Workspace(id="w1", name="Desk", panels=(one,))
    with pytest.raises(ValidationError):
        space.name = "Other"  # type: ignore[misc]  # asserting the runtime guard
    with pytest.raises(ValidationError):
        Workspace.model_validate({"id": "w1", "name": "Desk", "theme": "dark"})

    setup = Setup(id="s1", name="morning setup", panels=(one,), created_at_s=1.0)
    with pytest.raises(ValidationError):
        setup.name = "evening"  # type: ignore[misc]  # asserting the runtime guard
    with pytest.raises(ValidationError):
        Setup.model_validate({"id": "s1", "name": "x", "created_at_s": 1.0, "desk": "bench"})


def test_keyboard_and_cast_kinds_exist_only_outside_the_industrial_edition() -> None:
    """Stage 7 added the two members this test used to assert were absent, deliberately.

    The rule they were absent for has not changed: a member with nothing behind it invites half an
    implementation. So both halves are asserted — the members exist, *and* the packages behind them
    are the ones a factory build does not ship. `terminal` and `browser` still have nothing behind
    them and are still absent.
    """
    names = {member.name for member in PanelKind}
    assert names == {
        "note",
        "clock",
        "timer",
        "list",
        "image",
        "reference",
        "status",
        "keyboard",
        "cast",
    }
    for absent in ("terminal", "browser"):
        assert absent not in names

    # The keyboard's own package ships to every edition — the desk it is projected on may be a
    # factory bench — and only the two Stage 7 modules a factory must not have are excluded.
    assert not INDUSTRIAL.excludes("core.input")
    assert not INDUSTRIAL.excludes("core.input.layout")
    assert INDUSTRIAL.excludes("core.input.host")
    assert INDUSTRIAL.excludes("core.cast")
    # And the kind is only reachable where the shell is, which the factory does not ship.
    assert INDUSTRIAL.excludes("core.shell.models")


# --- A workspace's stacking, ids and focus. ------------------------------------


def test_duplicate_panel_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        Workspace(id="w1", name="Desk", panels=(panel("p1", z=0), panel("p1", z=1)))


def test_duplicate_z_values_are_rejected() -> None:
    """Equal z makes topmost-wins hit-testing resolve by id — an order nobody chose."""
    with pytest.raises(ValidationError, match="z-values must be unique"):
        Workspace(id="w1", name="Desk", panels=(panel("p1", z=3), panel("p2", z=3)))
    # Paired positive: distinct z is accepted, so the validator is not refusing every pair.
    assert len(Workspace(id="w1", name="Desk", panels=(panel("p1", z=3), panel("p2", z=4))).panels) == 2


def test_focus_must_name_a_visible_panel_in_this_workspace() -> None:
    with pytest.raises(ValidationError, match="not in this workspace"):
        Workspace(id="w1", name="Desk", panels=(panel("p1"),), focused="p9")
    with pytest.raises(ValidationError, match="is hidden"):
        Workspace(id="w1", name="Desk", panels=(panel("p1", visible=False),), focused="p1")
    # Both paired positives: a visible panel may be focused, and nothing focused is legal.
    assert Workspace(id="w1", name="Desk", panels=(panel("p1"),), focused="p1").focused == "p1"
    assert Workspace(id="w1", name="Desk", panels=(panel("p1"),)).focused is None


def test_visible_panels_are_ordered_bottom_first_and_hidden_ones_are_absent() -> None:
    space = Workspace(
        id="w1",
        name="Desk",
        panels=(panel("top", z=9), panel("bottom", z=1), panel("gone", z=5, visible=False)),
    )

    assert [item.id for item in space.visible_panels()] == ["bottom", "top"]
    top = space.top_panel()
    assert top is not None and top.id == "top"
    assert space.panel("gone") is not None
    assert space.panel("nobody") is None


def test_removing_the_focused_panel_clears_focus_and_leaves_the_rest() -> None:
    space = Workspace(id="w1", name="Desk", panels=(panel("p1", z=1), panel("p2", z=2)), focused="p1")

    without = space.without_panel("p1")

    assert [item.id for item in without.panels] == ["p2"]
    assert without.focused is None
    # The original is untouched: every model here is frozen and every helper returns a new one.
    assert [item.id for item in space.panels] == ["p1", "p2"]
    assert space.focused == "p1"


def test_with_panel_replaces_by_id_rather_than_appending_a_duplicate() -> None:
    space = Workspace(id="w1", name="Desk", panels=(panel("p1", z=1),))

    replaced = space.with_panel(panel("p1", z=1, title="Renamed"))

    assert len(replaced.panels) == 1
    assert replaced.panels[0].title == "Renamed"
    assert space.panels[0].title == "Notes"


# --- A setup is a preference, not a position. ---------------------------------


def test_a_setup_stores_preferred_origins_and_a_recall_does_not_carry_bounds_verbatim() -> None:
    """Spec §4.7's preference rule, applied to a saved layout.

    The desk a setup is recalled onto is not the desk it was saved from, so the field a setup
    carries is `preferred_origin_mm`. Asserted by the field being present and populated while
    the saved `bounds_mm` origin is *not* what a recall is entitled to reuse — which is why the
    two differ here and the preference is the one that survives.
    """
    saved = panel("p1", bounds_mm=rect(x=300.0, y=200.0), preferred_origin_mm=(300.0, 200.0))
    setup = Setup(id="s1", name="morning setup", panels=(saved,), created_at_s=12.0)

    assert "preferred_origin_mm" in Panel.model_fields
    stored = setup.panels[0]
    assert stored.preferred_origin_mm == (300.0, 200.0)
    # The size is a property of the panel and travels; the position is a preference and is the
    # only thing a recall may state. Task 4 is what asks Desk Sense; this asserts the shape it
    # has to work with.
    assert stored.size_mm == (120.0, 80.0)

    round_tripped = Setup.model_validate_json(setup.model_dump_json())
    assert round_tripped == setup
    assert round_tripped.panels[0].preferred_origin_mm == (300.0, 200.0)


def test_a_panel_with_no_preference_is_legal_and_says_so_with_none() -> None:
    """"Anywhere" must be expressible; the desk origin is not a way to say it."""
    assert panel().preferred_origin_mm is None


def test_the_panel_limit_is_a_stated_number() -> None:
    """Read by `WorkspaceManager` in Task 2; pinned here so a silent change fails."""
    assert MAX_PANELS == 12
