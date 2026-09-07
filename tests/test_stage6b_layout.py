"""Stage 6B Task 3: layout, which is where the desk gets a vote.

Every test here builds a `DeskSenseState` by hand, because the whole point of the module is
that it never chooses a position itself: it asks `place` and reports the answer. A test that
let the shell pick coordinates would be asserting the bug this module exists to prevent.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.desk_sense.models import (
    BoundsM,
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.shell.layout import (
    CHROME_MM,
    CONTENT_Z_OFFSET,
    SHELL_ID_PREFIX,
    STATUS_ID,
    Z_STRIDE,
    PanelPlacement,
    layout,
    resolve_layout,
)
from core.shell.models import PanelKind, Workspace
from core.shell.workspace import WorkspaceManager
from core.surface.diff import UpdateOp, diff_scenes
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.units import bounds_m_from_rect

LAYOUT_SOURCE = Path(__file__).resolve().parent.parent / "core" / "shell" / "layout.py"

#: The desk this suite works on: 1.2 x 0.7 m in 0.1 m cells, the geometry `place`'s own suite
#: uses. `place` searches on a 0.05 m step, so a panel can sit on a half-cell boundary.
CELL_M = 0.1
COLS = 12
ROWS = 7

#: `place` tests candidates a micron inside their own edges, so a panel edge landing exactly on
#: a cell boundary is legal. The assertions below inset by the same amount — without it a
#: correct placement flush against an occupied cell would read as an overlap.
INSET_M = 1e-6


def desk(
    *,
    occupied: frozenset[tuple[int, int]] = frozenset(),
    unknown: frozenset[tuple[int, int]] = frozenset(),
    legibility: float = 1.0,
) -> DeskSenseState:
    regions = []
    for col in range(COLS):
        for row in range(ROWS):
            if (col, row) in occupied:
                occupancy = Occupancy.occupied
            elif (col, row) in unknown:
                occupancy = Occupancy.unknown
            else:
                occupancy = Occupancy.free
            regions.append(
                SurfaceRegion(
                    id=f"r{col}-{row}",
                    bounds_m=(col * CELL_M, row * CELL_M, CELL_M, CELL_M),
                    occupancy=occupancy,
                    legibility=legibility,
                )
            )
    return DeskSenseState(
        desk_id="desk",
        calibration_id="cal",
        accuracy=CalibrationAccuracy(rms_mm=0.4, p95_mm=0.8, inlier_count=40, sample_count=42),
        scale_source=ScaleSource.charuco,
        regions=tuple(regions),
    )


#: Every cell on the desk, for the fully-degraded cases.
ALL_CELLS = frozenset((col, row) for col in range(COLS) for row in range(ROWS))


def shell_with(
    count: int, *, preferred_origin_mm: tuple[float, float] | None = None
) -> WorkspaceManager:
    manager = WorkspaceManager(Workspace(id="w1", name="Desk"))
    for index in range(count):
        manager.open(
            PanelKind.note, f"Note {index + 1}", preferred_origin_mm=preferred_origin_mm
        )
    return manager


def inset(bounds: RectMM) -> BoundsM:
    x, y, width, height = bounds_m_from_rect(bounds)
    return (x + INSET_M, y + INSET_M, width - 2 * INSET_M, height - 2 * INSET_M)


def placed(placements: tuple[PanelPlacement, ...]) -> list[PanelPlacement]:
    return [item for item in placements if item.bounds_mm is not None]


# --- What the desk decides. ----------------------------------------------------


def test_a_panel_lands_where_the_operator_asked_when_the_desk_allows_it() -> None:
    """The paired positive for every refusal below: a clear desk honours the preference."""
    manager = shell_with(1, preferred_origin_mm=(300.0, 200.0))

    placements = resolve_layout(manager.workspace, desk())

    assert len(placements) == 1
    assert placements[0].honoured_preference is True
    assert placements[0].bounds_mm == RectMM(x_mm=300.0, y_mm=200.0, w_mm=160.0, h_mm=110.0)


def test_no_two_panels_overlap_each_other() -> None:
    """Desk Sense knows about clutter, not about our own panels — so we tell it."""
    manager = shell_with(8)

    placements = resolve_layout(manager.workspace, desk())

    boxes = [item.bounds_mm for item in placed(placements)]
    assert len(boxes) == 8, [item.reason for item in placements if item.bounds_mm is None]
    for first_index, first in enumerate(boxes):
        for second in boxes[first_index + 1 :]:
            assert first is not None and second is not None
            ax, ay, aw, ah = inset(first)
            bx, by, bw, bh = inset(second)
            overlaps = ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah
            assert not overlaps, f"{first} overlaps {second}"


@pytest.mark.parametrize("occupancy", [Occupancy.occupied, Occupancy.unknown])
def test_nothing_is_drawn_over_a_region_the_desk_will_not_give_up(occupancy: Occupancy) -> None:
    """`unknown` is refused for the same reason `occupied` is: we cannot see what is there."""
    blocked = frozenset((col, row) for col in range(6) for row in range(ROWS))
    state = desk(
        occupied=blocked if occupancy is Occupancy.occupied else frozenset(),
        unknown=blocked if occupancy is Occupancy.unknown else frozenset(),
    )
    manager = shell_with(3, preferred_origin_mm=(100.0, 100.0))

    placements = resolve_layout(manager.workspace, state)

    assert len(placed(placements)) == 3
    for placement in placed(placements):
        assert placement.bounds_mm is not None
        for region in state.regions:
            if region.occupancy is occupancy:
                assert not region.overlaps(inset(placement.bounds_mm)), (
                    f"{placement.panel_id} lands on {region.id}, which is {occupancy.value}"
                )


def test_an_illegible_desk_refuses_rather_than_drawing_faintly() -> None:
    manager = shell_with(1)

    dark = resolve_layout(manager.workspace, desk(legibility=0.2), min_legibility=0.5)
    lit = resolve_layout(manager.workspace, desk(legibility=0.8), min_legibility=0.5)

    assert dark[0].bounds_mm is None
    assert "easy to read" in dark[0].reason
    assert lit[0].bounds_mm is not None


# --- Pinning: the one panel layout may not move. -------------------------------


def test_a_pinned_panel_under_new_clutter_is_hidden_with_a_reason_not_moved() -> None:
    manager = shell_with(1, preferred_origin_mm=(0.0, 0.0))
    manager.pin("note-1")
    covering = frozenset((col, row) for col in range(3) for row in range(3))

    placements = resolve_layout(manager.workspace, desk(occupied=covering))

    assert placements[0].bounds_mm is None
    assert placements[0].honoured_preference is False
    assert "pinned" in placements[0].reason
    assert "something is there" in placements[0].reason
    # Paired positive: unpinned, the same panel is relocated rather than hidden — so the
    # refusal is the pin's doing and not an unplaceable desk.
    manager.unpin("note-1")
    moved = resolve_layout(manager.workspace, desk(occupied=covering))
    assert moved[0].bounds_mm is not None
    assert moved[0].honoured_preference is False


def test_a_pinned_panel_on_a_clear_desk_keeps_its_exact_spot() -> None:
    manager = shell_with(1, preferred_origin_mm=(400.0, 300.0))
    manager.pin("note-1")

    placements = resolve_layout(manager.workspace, desk())

    assert placements[0].bounds_mm == RectMM(x_mm=400.0, y_mm=300.0, w_mm=160.0, h_mm=110.0)
    assert placements[0].honoured_preference is True


def test_a_panel_pinned_without_a_stated_preference_is_pinned_where_it_is() -> None:
    """Otherwise `place` would choose, every answer would read as a move, and it would vanish."""
    manager = shell_with(1)
    manager.move("note-1", (500.0, 400.0))
    manager.pin("note-1")

    placements = resolve_layout(manager.workspace, desk())

    assert placements[0].bounds_mm == RectMM(x_mm=500.0, y_mm=400.0, w_mm=160.0, h_mm=110.0)


# --- Refusals are visible. -----------------------------------------------------


def test_an_unplaceable_panel_produces_a_status_element_rather_than_silence() -> None:
    manager = shell_with(1)

    scene, placements = layout(manager.workspace, desk(occupied=ALL_CELLS))

    assert placements[0].bounds_mm is None
    status = scene.by_id[STATUS_ID]
    assert status.content is not None
    assert "note-1" in status.content
    assert "cluttered" in status.content
    # Nothing else is drawn: a panel with nowhere to go is not half-drawn.
    assert set(scene.by_id) == {STATUS_ID}


def test_a_desk_that_can_place_everything_shows_no_status_element() -> None:
    """The paired positive: the status element is a report, not furniture."""
    manager = shell_with(3)

    scene, placements = layout(manager.workspace, desk())

    assert len(placed(placements)) == 3
    assert STATUS_ID not in scene.by_id


def test_a_fully_cluttered_desk_degrades_to_a_message_and_no_exception() -> None:
    manager = shell_with(6)

    scene, placements = layout(manager.workspace, desk(occupied=ALL_CELLS))

    assert [item.bounds_mm for item in placements] == [None] * 6
    assert set(scene.by_id) == {STATUS_ID}
    status = scene.by_id[STATUS_ID]
    assert status.content is not None
    for index in range(6):
        assert f"note-{index + 1}" in status.content


def test_a_partly_cluttered_desk_places_what_it_can_and_names_what_it_could_not() -> None:
    """The interesting middle: some panels fit, some do not, and both facts reach the operator."""
    # Free: a 400 x 200 mm corner, which holds two 160 x 110 mm panels side by side and no
    # more — the second row would need 220 mm.
    blocked = frozenset(
        (col, row) for col, row in ALL_CELLS if col >= 4 or row >= 2
    )
    manager = shell_with(4)

    scene, placements = layout(manager.workspace, desk(occupied=blocked))

    fitted = placed(placements)
    assert len(fitted) == 2, [item.reason for item in placements]
    assert len(fitted) < len(placements)
    status = scene.by_id[STATUS_ID]
    assert status.content is not None
    for placement in placements:
        drawn = f"{SHELL_ID_PREFIX}panel-{placement.panel_id}" in scene.by_id
        assert drawn is (placement.bounds_mm is not None)
        if not drawn:
            assert placement.panel_id in status.content


# --- The scene. ----------------------------------------------------------------


def test_every_element_the_shell_draws_is_in_its_own_id_namespace() -> None:
    manager = shell_with(2)

    scene, _ = layout(manager.workspace, desk(occupied=frozenset({(11, 6)})))

    assert scene.elements
    for element in scene.elements:
        assert element.id.startswith(SHELL_ID_PREFIX), element.id


def test_element_order_follows_the_stacking_order_of_the_panels() -> None:
    """A panel raised by `focus` is drawn over the one it was raised above."""
    manager = shell_with(3)
    manager.focus("note-1")

    scene, _ = layout(manager.workspace, desk())

    order = [panel.id for panel in manager.workspace.visible_panels()]
    assert order == ["note-2", "note-3", "note-1"]
    bodies = [
        element.id
        for element in scene.elements
        if element.id.startswith(f"{SHELL_ID_PREFIX}panel-")
    ]
    assert bodies == [f"{SHELL_ID_PREFIX}panel-{panel_id}" for panel_id in order]


def test_a_panels_chrome_and_targets_sit_above_its_own_body_and_below_the_next_panel() -> None:
    manager = shell_with(2)

    scene, _ = layout(manager.workspace, desk())

    first = scene.by_id[f"{SHELL_ID_PREFIX}panel-note-1"]
    second = scene.by_id[f"{SHELL_ID_PREFIX}panel-note-2"]
    for role in ("chrome", "title", "close", "resize"):
        part = scene.by_id[f"{SHELL_ID_PREFIX}{role}-note-1"]
        assert part.z > first.z, role
        assert part.z < second.z, role


def test_the_close_and_resize_targets_are_large_enough_to_dwell_on() -> None:
    """24 mm is Stage 1's floor for a dwell target, and it holds at the minimum panel size."""
    manager = WorkspaceManager(Workspace(id="w1", name="Desk"))
    manager.open(PanelKind.note, "Notes")
    manager.resize("note-1", (60.0, 40.0))

    scene, _ = layout(manager.workspace, desk())

    for role in ("close", "resize"):
        target = scene.by_id[f"{SHELL_ID_PREFIX}{role}-note-1"]
        assert target.bounds.w_mm >= 20.0 and target.bounds.h_mm >= 20.0, role
        assert target.bounds.w_mm <= CHROME_MM and target.bounds.h_mm <= CHROME_MM, role
        assert target.interactive is True, role


def test_the_targets_stay_inside_the_panel_they_belong_to() -> None:
    manager = shell_with(1, preferred_origin_mm=(200.0, 150.0))

    scene, _ = layout(manager.workspace, desk())

    body = scene.by_id[f"{SHELL_ID_PREFIX}panel-note-1"].bounds
    for role in ("chrome", "title", "close", "resize"):
        part = scene.by_id[f"{SHELL_ID_PREFIX}{role}-note-1"].bounds
        assert part.x_mm >= body.x_mm and part.y_mm >= body.y_mm, role
        assert part.x_mm + part.w_mm <= body.x_mm + body.w_mm + 1e-9, role
        assert part.y_mm + part.h_mm <= body.y_mm + body.h_mm + 1e-9, role


def test_the_title_carries_the_panels_own_words() -> None:
    manager = WorkspaceManager(Workspace(id="w1", name="Desk"))
    manager.open(PanelKind.clock, "Shift clock")

    scene, _ = layout(manager.workspace, desk())

    assert scene.by_id[f"{SHELL_ID_PREFIX}title-clock-1"].content == "Shift clock"


def test_a_hidden_panel_is_not_drawn_and_is_not_reported_as_refused() -> None:
    manager = shell_with(2)
    manager.hide("note-2")

    scene, placements = layout(manager.workspace, desk())

    assert [item.panel_id for item in placements] == ["note-1"]
    assert f"{SHELL_ID_PREFIX}panel-note-2" not in scene.by_id
    assert STATUS_ID not in scene.by_id


# --- Content from a provider. --------------------------------------------------


def test_provider_content_is_clipped_to_the_panel_and_stacked_above_it() -> None:
    manager = shell_with(1, preferred_origin_mm=(200.0, 150.0))
    content = {
        "note-1": (
            SceneElement(
                id="line",
                kind="text",
                bounds=RectMM(x_mm=200.0, y_mm=150.0, w_mm=400.0, h_mm=90.0),
                content="a long line",
            ),
        )
    }

    scene, _ = layout(manager.workspace, desk(), content=content)

    body = scene.by_id[f"{SHELL_ID_PREFIX}panel-note-1"]
    drawn = scene.by_id[f"{SHELL_ID_PREFIX}content-note-1-line"]
    assert drawn.bounds.w_mm == body.bounds.w_mm
    assert drawn.bounds.h_mm == 90.0
    assert drawn.content == "a long line"
    assert drawn.z > body.z


def test_content_entirely_outside_its_panel_is_dropped() -> None:
    manager = shell_with(1, preferred_origin_mm=(200.0, 150.0))
    content = {
        "note-1": (
            SceneElement(
                id="stray",
                kind="rect",
                bounds=RectMM(x_mm=900.0, y_mm=600.0, w_mm=40.0, h_mm=40.0),
            ),
            SceneElement(
                id="inside",
                kind="rect",
                bounds=RectMM(x_mm=210.0, y_mm=200.0, w_mm=40.0, h_mm=40.0),
            ),
        )
    }

    scene, _ = layout(manager.workspace, desk(), content=content)

    assert f"{SHELL_ID_PREFIX}content-note-1-stray" not in scene.by_id
    assert f"{SHELL_ID_PREFIX}content-note-1-inside" in scene.by_id


def test_no_z_a_provider_asks_for_can_draw_its_content_over_another_panel() -> None:
    manager = shell_with(2)
    content = {
        "note-1": (
            SceneElement(
                id="greedy",
                kind="rect",
                bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=2000.0, h_mm=2000.0),
                z=10_000,
            ),
        )
    }

    scene, _ = layout(manager.workspace, desk(), content=content)

    greedy = scene.by_id[f"{SHELL_ID_PREFIX}content-note-1-greedy"]
    assert greedy.z < scene.by_id[f"{SHELL_ID_PREFIX}panel-note-2"].z
    # Paired positive: a modest z is honoured verbatim within the panel's own band.
    modest = layout(
        manager.workspace,
        desk(),
        content={
            "note-1": (
                SceneElement(
                    id="modest",
                    kind="rect",
                    bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=40.0, h_mm=40.0),
                    z=2,
                ),
            )
        },
    )[0].by_id[f"{SHELL_ID_PREFIX}content-note-1-modest"]
    body_z = scene.by_id[f"{SHELL_ID_PREFIX}panel-note-1"].z
    assert modest.z == body_z + CONTENT_Z_OFFSET + 2
    assert modest.z - body_z < Z_STRIDE


# --- Purity, stability, and what this module may not touch. --------------------


def test_layout_is_pure_over_fifty_runs_with_the_clock_taken_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No clock, no counter, no randomness: the same workspace and desk give the same scene.

    `time.monotonic` is replaced with something that raises, so a reading anywhere in the call
    is an error rather than a value that happens to be stable within one test.
    """
    manager = shell_with(4)
    state = desk(occupied=frozenset({(0, 0), (5, 3)}))
    expected, first_placements = layout(manager.workspace, state)

    def refuse() -> float:
        raise AssertionError("layout read the clock")

    monkeypatch.setattr("time.monotonic", refuse)
    monkeypatch.setattr("time.perf_counter", refuse)

    for _ in range(50):
        scene, placements = layout(manager.workspace, state)
        assert scene == expected
        assert placements == first_placements
    assert len(placed(first_placements)) == 4


def test_ids_are_stable_so_a_moved_panel_diffs_to_updates_only() -> None:
    """The transport sends a diff, and a re-layout must not re-add every element."""
    manager = shell_with(3)
    before, _ = layout(manager.workspace, desk())

    manager.move("note-2", (600.0, 400.0))
    after, _ = layout(manager.workspace, desk())

    ops = diff_scenes(before, after)
    assert ops, "moving a panel changed nothing"
    assert all(isinstance(operation, UpdateOp) for operation in ops), [
        type(operation).__name__ for operation in ops
    ]
    assert set(before.by_id) == set(after.by_id), "a re-layout re-minted an id"
    updated = {operation.element.id for operation in ops if isinstance(operation, UpdateOp)}
    assert updated >= {
        f"{SHELL_ID_PREFIX}{role}-note-2"
        for role in ("panel", "chrome", "title", "close", "resize")
    }
    # A moved panel may push its neighbours along — that is layout doing its job — but nothing
    # outside the shell's own namespace is touched, and every change is an update.
    assert all(element_id.startswith(SHELL_ID_PREFIX) for element_id in updated)


def test_layout_never_reaches_a_store_a_socket_or_a_clock() -> None:
    """Read from the source: `layout.py` returns a `Scene` and never writes one anywhere."""
    source = LAYOUT_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)

    assert "core.desk_sense.placement" in imported, "layout must ask Stage 2 where things go"
    for forbidden in ("time", "random", "datetime", "asyncio", "core.surface.store"):
        assert forbidden not in imported, forbidden
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    for writer in ("set_scene", "mutate", "broadcast", "publish"):
        assert writer not in called, writer


def test_layout_runs_with_the_scene_store_replaced_by_something_that_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime half of the rule above, with the patch itself proved to bite.

    Weaker on its own than the source read — `layout.py` never imports the store, so this would
    pass for a module that had no way to reach one — which is why the paired construction is
    asserted to raise. Both together say the store is unreachable *and* would have been noticed.
    """
    import core.surface.store as store_module

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("layout constructed a SceneStore")

    monkeypatch.setattr(store_module.SceneStore, "__init__", refuse)
    manager = shell_with(2)

    scene, placements = layout(manager.workspace, desk())

    assert len(placed(placements)) == 2
    assert len(scene.elements) == 10
    with pytest.raises(AssertionError, match="constructed a SceneStore"):
        store_module.SceneStore()


def test_the_only_metre_millimetre_conversion_is_the_one_seam() -> None:
    """A bare 1000.0 here is how a panel ends up a metre wide on a desk that thinks in mm."""
    source = LAYOUT_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    from_units = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "core.surface.units"
        for alias in node.names
    }
    assert from_units == {"bounds_m_from_rect", "point_mm_to_m", "rect_from_bounds_m"}
    for literal in ("1000", "0.001", "MM_PER_M"):
        assert literal not in source.split('"""')[-1], literal


def test_the_scene_layout_returns_is_a_plain_scene_nobody_has_versioned() -> None:
    manager = shell_with(1)

    scene, _ = layout(manager.workspace, desk())

    assert isinstance(scene, Scene)
    assert len(scene.elements) == 5
