"""Stage 5 Task 4: an exploded layout that fits, never overlaps, and never flatters."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from core.guidance.catalogue import PartCatalogue
from core.guidance.exploded import (
    MAX_SCALE,
    MIN_SCALE,
    ExplodedItem,
    LayoutImpossible,
    explode,
)
from core.guidance.loader import load_procedure
from core.guidance.models import Point
from core.surface.scene import RectMM

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"
AREA = RectMM(x_mm=100.0, y_mm=80.0, w_mm=400.0, h_mm=300.0)
ORDER = ("body", "seat", "stem", "gasket", "bonnet", "handwheel")


def catalogue() -> PartCatalogue:
    return PartCatalogue.from_procedure(
        load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))
    )


def _axes(points: tuple[Point, ...]) -> list[Point]:
    """Outward edge normals, for the separating-axis test."""
    normals: list[Point] = []
    for index in range(len(points)):
        (ax, ay), (bx, by) = points[index], points[(index + 1) % len(points)]
        length = math.hypot(bx - ax, by - ay)
        if length > 0.0:
            normals.append((-(by - ay) / length, (bx - ax) / length))
    return normals


def _span(points: tuple[Point, ...], axis: Point) -> tuple[float, float]:
    projected = [x * axis[0] + y * axis[1] for x, y in points]
    return min(projected), max(projected)


def polygons_are_disjoint(first: tuple[Point, ...], second: tuple[Point, ...]) -> bool:
    """True when some axis separates them. Exact for convex shapes, conservative otherwise."""
    for axis in _axes(first) + _axes(second):
        low_a, high_a = _span(first, axis)
        low_b, high_b = _span(second, axis)
        if high_a <= low_b or high_b <= low_a:
            return True
    return False


def test_the_disjointness_helper_can_tell_the_two_cases_apart() -> None:
    """A helper that answered True always would make `test_no_two_parts_overlap` a no-op."""
    left = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
    right = ((20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0))
    overlapping = ((5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0))
    assert polygons_are_disjoint(left, right)
    assert not polygons_are_disjoint(left, overlapping)


def test_no_two_parts_overlap() -> None:
    layout = explode(catalogue(), ORDER, area_mm=AREA)
    assert len(layout.items) == 6
    pairs = 0
    for index, first in enumerate(layout.items):
        for second in layout.items[index + 1 :]:
            assert polygons_are_disjoint(first.outline_mm, second.outline_mm), (
                first.part_id,
                second.part_id,
            )
            pairs += 1
    assert pairs == 15


@pytest.mark.parametrize(
    "area",
    [
        # Roomy, where the scale caps at 1.0 and the gaps have room to spare, and cramped,
        # where the gaps are what the scale is solved against. Only the second one notices
        # a solver that forgets them.
        RectMM(x_mm=100.0, y_mm=80.0, w_mm=400.0, h_mm=300.0),
        RectMM(x_mm=-30.0, y_mm=15.0, w_mm=200.0, h_mm=160.0),
    ],
    ids=["roomy", "cramped"],
)
def test_layout_fits_inside_the_area(area: RectMM) -> None:
    layout = explode(catalogue(), ORDER, area_mm=area, gap_mm=20.0)
    assert len(layout.items) == 6
    for item in layout.items:
        for x, y in item.outline_mm:
            assert area.x_mm <= x <= area.x_mm + area.w_mm, (item.part_id, x)
            assert area.y_mm <= y <= area.y_mm + area.h_mm, (item.part_id, y)
    assert area.x_mm <= layout.bounds_mm.x_mm
    assert layout.bounds_mm.x_mm + layout.bounds_mm.w_mm <= area.x_mm + area.w_mm
    assert area.y_mm <= layout.bounds_mm.y_mm
    assert layout.bounds_mm.y_mm + layout.bounds_mm.h_mm <= area.y_mm + area.h_mm


def test_reported_bounds_contain_every_item() -> None:
    """`bounds_mm` is what a caller reserves on the desk, so it may not under-report."""
    layout = explode(catalogue(), ORDER, area_mm=AREA, gap_mm=20.0)
    rect = layout.bounds_mm
    for item in layout.items:
        for x, y in item.outline_mm:
            assert rect.x_mm <= x <= rect.x_mm + rect.w_mm, (item.part_id, x)
            assert rect.y_mm <= y <= rect.y_mm + rect.h_mm, (item.part_id, y)
    # And it is not simply the whole area: an over-reported rect would waste desk.
    assert rect.w_mm < AREA.w_mm
    assert rect.h_mm < AREA.h_mm


def test_the_grid_shape_follows_the_area_shape() -> None:
    """Several grids reach the 1.0 cap in a roomy area; the one drawn matches the space."""
    parts = catalogue()
    wide = explode(parts, ORDER, area_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=900.0, h_mm=260.0))
    tall = explode(parts, ORDER, area_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=260.0, h_mm=900.0))
    assert wide.scale == tall.scale == MAX_SCALE
    # Columns are read back from the reported bounds: the per-part origins are centred in
    # their cells, so parts of different widths do not share an x even in one column.
    cell_w = max(parts.bounds_mm(part_id).w_mm for part_id in ORDER)
    gap = 12.0

    def columns_of(bounds_w: float, scale: float) -> int:
        return round((bounds_w + gap) / (cell_w * scale + gap))

    wide_columns = columns_of(wide.bounds_mm.w_mm, wide.scale)
    tall_columns = columns_of(tall.bounds_mm.w_mm, tall.scale)
    # Pinned exactly, not merely ordered: a tie broken by "the most columns that still fit"
    # would also give the wide area more columns than the tall one, and would put two
    # columns in the tall area where matching its shape puts one.
    assert (tall_columns, wide_columns) == (1, 5)
    assert wide.bounds_mm.w_mm > wide.bounds_mm.h_mm
    assert tall.bounds_mm.h_mm > tall.bounds_mm.w_mm


def test_uniform_scale() -> None:
    """Relative size is how an operator tells one bolt from another."""
    parts = catalogue()
    layout = explode(parts, ORDER, area_mm=AREA)
    assert 0.0 < layout.scale <= MAX_SCALE
    for item in layout.items:
        source = parts.outline_mm(item.part_id)
        bounds = parts.bounds_mm(item.part_id)
        assert len(item.outline_mm) == len(source)
        for (drawn_x, drawn_y), (source_x, source_y) in zip(item.outline_mm, source, strict=True):
            assert drawn_x == pytest.approx(
                item.origin_mm[0] + (source_x - bounds.x_mm) * layout.scale
            )
            assert drawn_y == pytest.approx(
                item.origin_mm[1] + (source_y - bounds.y_mm) * layout.scale
            )
    # And the scale is a single number applied to differently sized parts: the drawn
    # width ratio must equal the catalogue width ratio.
    body = parts.bounds_mm("body").w_mm
    gasket = parts.bounds_mm("gasket").w_mm
    assert body != gasket
    drawn_body = _span(layout.item("body").outline_mm, (1.0, 0.0))
    drawn_gasket = _span(layout.item("gasket").outline_mm, (1.0, 0.0))
    assert (drawn_body[1] - drawn_body[0]) / (drawn_gasket[1] - drawn_gasket[0]) == pytest.approx(
        body / gasket
    )


def test_a_part_is_never_drawn_larger_than_life() -> None:
    """An enlarged outline is not a diagram; it is a wrong answer with a confident border."""
    parts = catalogue()
    layout = explode(parts, ("gasket",), area_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=900.0, h_mm=900.0))
    assert layout.scale == MAX_SCALE
    drawn = _span(layout.item("gasket").outline_mm, (1.0, 0.0))
    assert drawn[1] - drawn[0] == pytest.approx(parts.bounds_mm("gasket").w_mm)


def test_assembly_order_is_preserved() -> None:
    layout = explode(catalogue(), ORDER, area_mm=AREA)
    assert tuple(item.part_id for item in layout.items) == ORDER
    assert tuple(item.order for item in layout.items) == (0, 1, 2, 3, 4, 5)
    reversed_order = tuple(reversed(ORDER))
    other = explode(catalogue(), reversed_order, area_mm=AREA)
    assert tuple(item.part_id for item in other.items) == reversed_order
    # Order changes where a part lands, so `order` is not merely a label.
    assert other.item("body").origin_mm != layout.item("body").origin_mm


def test_leader_lines_point_at_the_anchor() -> None:
    anchor = (260.0, 150.0)
    layout = explode(catalogue(), ORDER, area_mm=AREA, assembly_anchor_mm=anchor)
    assert [item.leader_to_mm for item in layout.items] == [anchor] * 6
    without = explode(catalogue(), ORDER, area_mm=AREA)
    assert [item.leader_to_mm for item in without.items] == [None] * 6


def test_too_small_an_area_raises_rather_than_shrinking_below_legibility() -> None:
    with pytest.raises(LayoutImpossible) as caught:
        explode(catalogue(), ORDER, area_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=40.0, h_mm=30.0))
    message = str(caught.value)
    assert f"{MIN_SCALE:.2f}" in message
    assert "40 x 30 mm" in message
    assert "larger area" in message


def test_an_area_just_large_enough_does_not_raise() -> None:
    """The refusal above must be about the size, not about refusing everything."""
    parts = catalogue()
    cell_w = max(parts.bounds_mm(part_id).w_mm for part_id in ORDER)
    cell_h = max(parts.bounds_mm(part_id).h_mm for part_id in ORDER)
    # Three columns, two rows, at exactly the minimum scale, plus the gaps.
    area = RectMM(
        x_mm=0.0,
        y_mm=0.0,
        w_mm=3 * cell_w * MIN_SCALE + 2 * 12.0,
        h_mm=2 * cell_h * MIN_SCALE + 12.0,
    )
    layout = explode(parts, ORDER, area_mm=area)
    assert MIN_SCALE <= layout.scale < 0.6


def test_no_parts_is_refused_with_a_reason() -> None:
    with pytest.raises(LayoutImpossible, match="no parts"):
        explode(catalogue(), (), area_mm=AREA)


def test_layout_is_deterministic() -> None:
    parts = catalogue()
    first = explode(parts, ORDER, area_mm=AREA, assembly_anchor_mm=(260.0, 150.0))
    for _ in range(50):
        assert explode(parts, ORDER, area_mm=AREA, assembly_anchor_mm=(260.0, 150.0)) == first


def test_a_single_part_is_centred() -> None:
    parts = catalogue()
    layout = explode(parts, ("bonnet",), area_mm=AREA)
    drawn = layout.item("bonnet").outline_mm
    horizontal = _span(drawn, (1.0, 0.0))
    vertical = _span(drawn, (0.0, 1.0))
    assert (horizontal[0] + horizontal[1]) / 2.0 == pytest.approx(AREA.x_mm + AREA.w_mm / 2.0)
    assert (vertical[0] + vertical[1]) / 2.0 == pytest.approx(AREA.y_mm + AREA.h_mm / 2.0)


def test_a_negative_gap_is_refused() -> None:
    with pytest.raises(ValueError, match="gap_mm cannot be negative"):
        explode(catalogue(), ORDER, area_mm=AREA, gap_mm=-1.0)


def test_a_wider_gap_shrinks_the_parts() -> None:
    # A cramped area, because in a roomy one both layouts sit at the 1.0 cap and the gap
    # changes nothing about the scale — which is the correct behaviour, not a comparison.
    parts = catalogue()
    cramped = RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=160.0)
    tight = explode(parts, ORDER, area_mm=cramped, gap_mm=2.0)
    loose = explode(parts, ORDER, area_mm=cramped, gap_mm=20.0)
    assert MIN_SCALE <= loose.scale < tight.scale < MAX_SCALE


def test_items_and_layouts_are_frozen() -> None:
    layout = explode(catalogue(), ORDER, area_mm=AREA)
    with pytest.raises(ValueError, match="frozen"):
        layout.items[0].part_id = "other"  # type: ignore[misc]  # asserts the runtime guard
    with pytest.raises(ValueError, match="frozen"):
        layout.scale = 2.0  # type: ignore[misc]  # asserts the runtime guard


def test_an_unknown_part_in_a_layout_is_a_named_key_error() -> None:
    layout = explode(catalogue(), ORDER, area_mm=AREA)
    with pytest.raises(KeyError, match="no part 'flange'"):
        layout.item("flange")


def test_an_item_rejects_an_unknown_field() -> None:
    with pytest.raises(ValueError, match="colour"):
        ExplodedItem(
            part_id="body",
            origin_mm=(0.0, 0.0),
            outline_mm=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
            order=0,
            colour="red",  # type: ignore[call-arg]  # asserts extra="forbid"
        )
