"""Stage 5 Task 5: one step, drawn deterministically, or honestly not drawn."""

from __future__ import annotations

import inspect
import json
from collections.abc import Collection
from pathlib import Path

import pytest

from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.guidance.catalogue import PartCatalogue
from core.guidance.loader import load_procedure
from core.guidance.models import Callout, PartState, Procedure
from core.guidance.render import (
    DEFAULT_PANEL_ORIGIN_MM,
    INSTRUCTION_PANEL_MM,
    PANEL_ID,
    GuidanceView,
    render_guidance,
)
from core.surface import UpdateOp, diff_scenes
from core.surface.units import MM_PER_M, point_mm_to_m

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"

CELL = 0.2
COLS = 10
ROWS = 8


def grid_state(
    occupied: Collection[tuple[int, int]] = (),
    unknown: Collection[tuple[int, int]] = (),
    legibility: float = 0.9,
    usable_polygon_m: tuple[tuple[float, float], ...] = (),
) -> DeskSenseState:
    regions = []
    for row in range(ROWS):
        for col in range(COLS):
            if (col, row) in occupied:
                occupancy = Occupancy.occupied
            elif (col, row) in unknown:
                occupancy = Occupancy.unknown
            else:
                occupancy = Occupancy.free
            regions.append(
                SurfaceRegion(
                    id=f"cell-{col}-{row}",
                    bounds_m=(col * CELL, row * CELL, CELL, CELL),
                    occupancy=occupancy,
                    legibility=legibility,
                )
            )
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=CalibrationAccuracy(rms_mm=1.0, p95_mm=2.0, inlier_count=30, sample_count=35),
        scale_source=ScaleSource.spoken_measurement,
        regions=tuple(regions),
        usable_polygon_m=usable_polygon_m,
    )


def procedure() -> Procedure:
    return load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))


def catalogue(doc: Procedure) -> PartCatalogue:
    return PartCatalogue.from_procedure(doc)


def view(
    ordinal: int = 4,
    desk_state: DeskSenseState | None = None,
    part_states: dict[str, PartState] | None = None,
    doc: Procedure | None = None,
) -> GuidanceView:
    document = doc if doc is not None else procedure()
    return render_guidance(
        document,
        ordinal,
        grid_state() if desk_state is None else desk_state,
        part_states or {},
        catalogue=catalogue(document),
    )


def element_ids(result: GuidanceView) -> frozenset[str]:
    return result.scene.element_ids()


def test_step_ordinal_out_of_range_raises() -> None:
    with pytest.raises(KeyError, match="no step with ordinal 12"):
        view(ordinal=12)
    with pytest.raises(KeyError, match="no step with ordinal 0"):
        view(ordinal=0)


def test_render_is_pure(monkeypatch: pytest.MonkeyPatch) -> None:
    """No clock, no randomness, no I/O: the same arguments always draw the same scene."""

    def forbidden() -> float:
        raise AssertionError("render_guidance must not read a clock")

    monkeypatch.setattr("time.monotonic", forbidden)
    document = procedure()
    parts = catalogue(document)
    state = grid_state()
    first = render_guidance(document, 4, state, {}, catalogue=parts)
    for _ in range(50):
        assert render_guidance(document, 4, state, {}, catalogue=parts) == first
    assert first.scene.elements


def test_render_does_not_touch_the_scene_store() -> None:
    """The store is the server's; a pure renderer that reached for it would not be pure."""
    source = Path(inspect.getfile(render_guidance)).read_text(encoding="utf-8")
    for forbidden in ("SceneStore", "SurfaceHub", "async ", "await ", "requests", "httpx"):
        assert forbidden not in source, forbidden
    assert "def render_guidance(" in source


def test_millimetres_become_metres_exactly_once() -> None:
    """A factor-of-1000 error here would put every panel in one corner and still 'move'."""
    assert point_mm_to_m(INSTRUCTION_PANEL_MM) == (0.22, 0.14)
    result = view()
    assert result.placement.bounds_m is not None
    _, _, width_m, height_m = result.placement.bounds_m
    assert (width_m, height_m) == (0.22, 0.14)
    panel = result.scene.by_id[PANEL_ID]
    assert (panel.bounds.w_mm, panel.bounds.h_mm) == INSTRUCTION_PANEL_MM


def test_the_panel_element_matches_the_placement_decision() -> None:
    result = view()
    assert result.placement.bounds_m is not None
    x_m, y_m, w_m, h_m = result.placement.bounds_m
    panel = result.scene.by_id[PANEL_ID]
    assert panel.bounds.x_mm == pytest.approx(x_m * MM_PER_M)
    assert panel.bounds.y_mm == pytest.approx(y_m * MM_PER_M)
    assert panel.bounds.w_mm == pytest.approx(w_m * MM_PER_M)
    assert panel.bounds.h_mm == pytest.approx(h_m * MM_PER_M)


def test_panel_goes_where_desk_sense_allows() -> None:
    """A cluttered desk moves the panel; the element follows the decision, not a memory."""
    clear = view(desk_state=grid_state())
    cluttered = view(desk_state=grid_state(occupied={(0, 0), (1, 0), (0, 1), (1, 1)}))
    assert clear.placement.bounds_m is not None
    assert cluttered.placement.bounds_m is not None
    assert cluttered.placement.bounds_m != clear.placement.bounds_m
    assert cluttered.scene.by_id[PANEL_ID].bounds != clear.scene.by_id[PANEL_ID].bounds
    # And the moved panel is on free desk, not merely somewhere else.
    x_m, y_m, w_m, h_m = cluttered.placement.bounds_m
    assert cluttered.placement.bounds_m is not None
    state = grid_state(occupied={(0, 0), (1, 0), (0, 1), (1, 1)})
    assert state.is_usable_for((x_m + 1e-6, y_m + 1e-6, w_m - 2e-6, h_m - 2e-6))


def test_when_nothing_fits_the_scene_carries_a_message_not_a_panel() -> None:
    every_cell = {(col, row) for col in range(COLS) for row in range(ROWS)}
    result = view(desk_state=grid_state(occupied=every_cell))
    assert result.placement.bounds_m is None
    assert PANEL_ID not in element_ids(result)
    assert result.message is not None
    assert "cluttered" in result.message
    assert result.layout is None


def test_an_unsurveyed_desk_renders_with_a_stated_reason() -> None:
    """Stage 4 open item 7: `None` means nothing observed yet, not calibration lost."""
    document = procedure()
    result = render_guidance(document, 4, None, {}, catalogue=catalogue(document))
    panel = result.scene.by_id[PANEL_ID]
    assert (panel.bounds.x_mm, panel.bounds.y_mm) == DEFAULT_PANEL_ORIGIN_MM
    assert result.message is not None
    assert "not been surveyed" in result.message
    # It still draws the parts: a refusal here would make the stage untestable on this desk.
    assert result.layout is not None
    assert "guidance-part-stem" in element_ids(result)


def test_installed_parts_are_styled_differently_from_staged() -> None:
    """Not by colour alone: a projector on a coloured workbench cannot rely on hue."""
    staged = view(part_states={"stem": PartState.staged}).scene.by_id["guidance-part-stem"]
    installed = view(part_states={"stem": PartState.installed}).scene.by_id["guidance-part-stem"]
    assert staged.style["state"] == "staged"
    assert installed.style["state"] == "installed"
    assert staged.style["stroke-dasharray"] != installed.style["stroke-dasharray"]
    assert staged.style["stroke-width"] != installed.style["stroke-width"]
    assert staged.style["points"] == installed.style["points"]


def test_failed_part_is_visually_distinct_from_not_started() -> None:
    failed = view(part_states={"stem": PartState.failed}).scene.by_id["guidance-part-stem"]
    fresh = view(part_states={}).scene.by_id["guidance-part-stem"]
    assert fresh.style["state"] == "not_started"
    assert failed.style["state"] == "failed"
    assert failed.style["stroke"] != fresh.style["stroke"]
    assert failed.style["stroke-dasharray"] != fresh.style["stroke-dasharray"]
    assert failed.style["stroke-width"] != fresh.style["stroke-width"]


def test_element_ids_are_stable_across_a_state_change() -> None:
    """Stable ids are what let the diff send an update, so an outline does not flicker."""
    before = view(part_states={"stem": PartState.staged})
    after = view(part_states={"stem": PartState.installed})
    assert element_ids(before) == element_ids(after)
    ops = diff_scenes(before.scene, after.scene)
    assert len(ops) == 1
    op = ops[0]
    assert isinstance(op, UpdateOp)
    assert op.element.id == "guidance-part-stem"


def test_outline_points_travel_as_an_element_local_svg_string() -> None:
    result = view()
    outline = result.scene.by_id["guidance-part-stem"]
    assert result.layout is not None
    item = result.layout.item("stem")
    pairs = [pair.split(",") for pair in str(outline.style["points"]).split(" ")]
    assert len(pairs) == len(item.outline_mm)
    for (local_x, local_y), (desk_x, desk_y) in zip(pairs, item.outline_mm, strict=True):
        assert float(local_x) == pytest.approx(desk_x - outline.bounds.x_mm, abs=1e-3)
        assert float(local_y) == pytest.approx(desk_y - outline.bounds.y_mm, abs=1e-3)
    # Local, not desk, coordinates: the element is not at the desk origin.
    assert outline.bounds.x_mm > 1.0
    assert min(float(x) for x, _ in pairs) == pytest.approx(0.0, abs=1e-3)


def test_leader_lines_are_arrows_with_two_points() -> None:
    document = procedure()
    result = render_guidance(
        document,
        4,
        grid_state(),
        {},
        catalogue=catalogue(document),
        assembly_anchor_mm=(900.0, 700.0),
    )
    leader = result.scene.by_id["guidance-leader-stem"]
    assert leader.kind == "arrow"
    assert len(str(leader.style["points"]).split(" ")) == 2
    plain = view()
    assert "guidance-leader-stem" not in element_ids(plain)


def test_only_stage_0_element_kinds_are_used() -> None:
    """A new kind would silently draw a rectangle in the browser."""
    kinds = {element.kind for element in view().scene.elements}
    assert kinds == {"rect", "ring", "text", "outline"}


def test_warning_callouts_are_always_rendered_even_when_space_is_tight() -> None:
    """A warning is the last thing dropped, and a dropped warning says so in words."""
    document = procedure()
    # Three callouts anchored off the surveyed desk, so all three must be relocated into
    # the slots under the panel. Only three slots exist, and the fourth loses.
    off_desk = (
        Callout(text="Note one", anchor_mm=(4000.0, 4000.0), kind="note"),
        Callout(text="Note two", anchor_mm=(4100.0, 4000.0), kind="note"),
        Callout(text="Note three", anchor_mm=(4200.0, 4000.0), kind="note"),
        Callout(text="Do not exceed 24 Nm", anchor_mm=(4300.0, 4000.0), kind="warning"),
    )
    step = document.step(4).model_copy(update={"callouts": off_desk})
    crowded = document.model_copy(
        update={"steps": tuple(step if item.ordinal == 4 else item for item in document.steps)}
    )
    result = render_guidance(crowded, 4, grid_state(), {}, catalogue=catalogue(crowded))
    drawn = {
        str(element.content)
        for element in result.scene.elements
        if str(element.id).startswith("guidance-callout-")
    }
    assert "Do not exceed 24 Nm" in drawn
    assert len(drawn) == 3
    assert result.message is not None
    assert "could not be shown" in result.message
    # The thing that lost a slot is a note, and it is named rather than silently gone.
    assert "Note three" in result.message
    assert "warning could not be shown" not in result.message


def test_a_callout_at_a_usable_anchor_stays_where_it_was_authored() -> None:
    """Otherwise the relocation test above would pass with everything always relocated."""
    result = view(ordinal=7)
    callouts = [
        element
        for element in result.scene.elements
        if str(element.id).startswith("guidance-callout-")
    ]
    assert len(callouts) == 1
    assert callouts[0].style["relocated"] is False
    assert callouts[0].style["callout"] == "warning"
    assert (callouts[0].bounds.x_mm, callouts[0].bounds.y_mm) == (
        procedure().step(7).callouts[0].anchor_mm
    )


def test_no_element_falls_outside_the_usable_polygon() -> None:
    """`toBeVisible`'s Python cousin: an element off the surveyed surface is not drawn."""
    polygon = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.8), (0.0, 0.8))
    state = grid_state(usable_polygon_m=polygon)
    result = view(desk_state=state)
    assert result.scene.elements
    for element in result.scene.elements:
        for x_mm, y_mm in (
            (element.bounds.x_mm, element.bounds.y_mm),
            (element.bounds.x_mm + element.bounds.w_mm, element.bounds.y_mm),
            (element.bounds.x_mm + element.bounds.w_mm, element.bounds.y_mm + element.bounds.h_mm),
            (element.bounds.x_mm, element.bounds.y_mm + element.bounds.h_mm),
        ):
            assert 0.0 <= x_mm <= 1000.0, (element.id, x_mm)
            assert 0.0 <= y_mm <= 800.0, (element.id, y_mm)
    # And the polygon was the binding constraint: without it the panel sits elsewhere.
    narrow = ((0.6, 0.0), (1.9, 0.0), (1.9, 1.5), (0.6, 1.5))
    shifted = view(desk_state=grid_state(usable_polygon_m=narrow))
    assert shifted.placement.bounds_m is not None
    assert shifted.placement.bounds_m[0] >= 0.6
    assert result.placement.bounds_m is not None
    assert result.placement.bounds_m[0] < 0.6


def test_a_polygon_that_holds_nothing_refuses_the_panel() -> None:
    tiny = ((0.0, 0.0), (0.05, 0.0), (0.05, 0.05), (0.0, 0.05))
    result = view(desk_state=grid_state(usable_polygon_m=tiny))
    assert result.placement.bounds_m is None
    assert PANEL_ID not in element_ids(result)
    assert result.message is not None
    # Desk Sense's own words: outside the surveyed polygon is "we cannot see there", which
    # is `Occupancy.unknown`, so `place` refuses for the reason it refuses an unseen desk.
    assert "easy to read" in result.message


def test_a_step_with_no_parts_draws_no_layout_and_no_complaint() -> None:
    document = procedure()
    bare = document.step(9).model_copy(update={"parts": ()})
    without_parts = document.model_copy(
        update={"steps": tuple(bare if item.ordinal == 9 else item for item in document.steps)}
    )
    result = view(ordinal=9, doc=without_parts)
    assert result.layout is None
    assert not any(
        str(element.id).startswith("guidance-part-") for element in result.scene.elements
    )
    assert PANEL_ID in element_ids(result)
    assert result.message is None


def test_the_badge_counts_the_step_the_server_is_on() -> None:
    result = view(ordinal=4)
    badge = result.scene.by_id["guidance-step-badge"]
    assert badge.content == "4/9"
    assert badge.style["progress"] == pytest.approx(4 / 9)
    assert badge.style["complete"] is False
    last = view(ordinal=9).scene.by_id["guidance-step-badge"]
    assert last.style["complete"] is True
    assert last.style["progress"] == pytest.approx(1.0)


def test_the_panel_carries_the_authored_words_unchanged() -> None:
    document = procedure()
    step = document.step(4)
    result = view(ordinal=4, doc=document)
    assert result.scene.by_id["guidance-step-title"].content == step.title
    assert result.scene.by_id["guidance-step-instruction"].content == step.instruction
