import numpy as np
import pytest

from core.desk_sense.models import Occupancy, SurfaceRegion
from core.desk_sense.normalize import NormalizedFrame
from core.desk_sense.usable_area import annotate_legibility, estimate_legibility, usable_polygon

GRID = 64


def frame(albedo_value: float, reliable: bool = True) -> NormalizedFrame:
    return NormalizedFrame(
        albedo=np.full((GRID, GRID), albedo_value),
        reliable=np.full((GRID, GRID), reliable),
        illumination=np.ones((GRID, GRID)),
    )


def coords() -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:GRID, 0:GRID]
    return xs / GRID, ys / GRID


def region(region_id: str, x: float, y: float, occupancy=Occupancy.free) -> SurfaceRegion:
    return SurfaceRegion(id=region_id, bounds_m=(x, y, 0.25, 0.25), occupancy=occupancy)


def test_matte_mid_albedo_surface_is_legible() -> None:
    desk_x, desk_y = coords()
    assert estimate_legibility(frame(0.45), region("r", 0.0, 0.0), desk_x, desk_y) > 0.7


def test_very_dark_surface_is_less_legible() -> None:
    desk_x, desk_y = coords()
    dark = estimate_legibility(frame(0.03), region("r", 0.0, 0.0), desk_x, desk_y)
    good = estimate_legibility(frame(0.45), region("r", 0.0, 0.0), desk_x, desk_y)
    assert 0.0 <= dark < good


def test_saturated_surface_is_less_legible() -> None:
    desk_x, desk_y = coords()
    washed = estimate_legibility(frame(0.99), region("r", 0.0, 0.0), desk_x, desk_y)
    good = estimate_legibility(frame(0.45), region("r", 0.0, 0.0), desk_x, desk_y)
    assert 0.0 <= washed < good


def test_unreliable_region_has_zero_legibility() -> None:
    desk_x, desk_y = coords()
    scored = estimate_legibility(frame(0.45, reliable=False), region("r", 0.0, 0.0), desk_x, desk_y)
    assert scored == 0.0


def test_annotate_legibility_scores_every_region_in_place() -> None:
    desk_x, desk_y = coords()
    # One region over the sampled area and one off it: the first must score, the second
    # must not, so a function that returned its input unchanged fails either way.
    regions = (region("on", 0.0, 0.0), region("off", 4.0, 4.0))
    scored = annotate_legibility(regions, frame(0.45), desk_x, desk_y)
    assert [item.id for item in scored] == ["on", "off"]
    assert scored[0].legibility > 0.7
    assert scored[1].legibility == 0.0


def test_polygon_covers_free_legible_cells() -> None:
    regions = (
        region("a", 0.0, 0.0).model_copy(update={"legibility": 0.9}),
        region("b", 0.25, 0.0).model_copy(update={"legibility": 0.9}),
        region("c", 0.25, 0.25).model_copy(update={"legibility": 0.9}),
        region("d", 0.0, 0.25).model_copy(update={"legibility": 0.9}),
    )
    polygon = usable_polygon(regions, min_legibility=0.5)
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    assert min(xs) == pytest.approx(0.0)
    assert max(xs) == pytest.approx(0.5)
    assert max(ys) == pytest.approx(0.5)
    # A hull, not the raw corner list: four squares contribute sixteen corners.
    assert 4 <= len(polygon) < 16


def test_occupied_and_unknown_cells_are_excluded() -> None:
    regions = (
        region("a", 0.0, 0.0).model_copy(update={"legibility": 0.9}),
        region("b", 0.25, 0.0, Occupancy.occupied).model_copy(update={"legibility": 0.9}),
        region("c", 0.5, 0.0, Occupancy.unknown).model_copy(update={"legibility": 0.9}),
    )
    polygon = usable_polygon(regions, min_legibility=0.5)
    assert max(point[0] for point in polygon) == pytest.approx(0.25)


def test_illegible_cells_are_excluded() -> None:
    regions = (region("a", 0.0, 0.0).model_copy(update={"legibility": 0.1}),)
    assert usable_polygon(regions, min_legibility=0.5) == ()
    # The same cell qualifies once the bar is below its score, so the emptiness above
    # is the threshold and not a polygon that is always empty.
    assert usable_polygon(regions, min_legibility=0.05) != ()


def test_no_regions_yields_empty_polygon() -> None:
    assert usable_polygon((), min_legibility=0.5) == ()
