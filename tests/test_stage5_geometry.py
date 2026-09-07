"""Stage 5 Task 3: outlines, simplification, and a catalogue that computes nothing lazily."""

from __future__ import annotations

import json
import logging
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from core.do.brokers.files import FileBroker
from core.guidance import geometry
from core.guidance.catalogue import PartCatalogue
from core.guidance.geometry import (
    CadUnavailable,
    import_part_outline,
    outline_from_mesh,
    simplify_polygon,
)
from core.guidance.loader import load_procedure
from core.guidance.models import Part, Point, polygon_is_simple

REPO = Path(__file__).resolve().parent.parent
PARTS = REPO / "tests" / "fixtures" / "parts"
PROCEDURE = REPO / "tests" / "fixtures" / "procedures" / "valve-assembly.json"


def fixture_part(name: str) -> Part:
    return Part.model_validate(json.loads((PARTS / f"{name}.json").read_text(encoding="utf-8")))


def catalogue_from_fixtures() -> PartCatalogue:
    parts = [fixture_part(path.stem) for path in sorted(PARTS.glob("*.json"))]
    assert len(parts) == 3, [part.id for part in parts]
    return PartCatalogue({part.id: part for part in parts})


class FakeMesh:
    """A vertex cloud, which is all `outline_from_mesh` reads."""

    def __init__(self, vertices: NDArray[np.float64]) -> None:
        self._vertices = vertices

    @property
    def vertices(self) -> NDArray[np.float64]:
        return self._vertices


def _max_deviation(original: tuple[Point, ...], simplified: tuple[Point, ...]) -> float:
    """Greatest distance from any original vertex to the simplified boundary."""
    ring = np.asarray(simplified, dtype=np.float64)
    worst = 0.0
    for point in original:
        target = np.asarray(point, dtype=np.float64)
        best = math.inf
        for index in range(len(ring)):
            start, end = ring[index], ring[(index + 1) % len(ring)]
            span = end - start
            length_squared = float(span @ span)
            if length_squared == 0.0:
                distance = float(np.linalg.norm(target - start))
            else:
                t = max(0.0, min(1.0, float((target - start) @ span) / length_squared))
                distance = float(np.linalg.norm(target - (start + t * span)))
            best = min(best, distance)
        worst = max(worst, best)
    return worst


def test_simplify_preserves_a_rectangle_exactly() -> None:
    rectangle = ((0.0, 0.0), (40.0, 0.0), (40.0, 25.0), (0.0, 25.0))
    assert simplify_polygon(rectangle, 0.5) == rectangle


def test_simplify_reduces_points_without_moving_the_boundary_much() -> None:
    circle = tuple(
        (50.0 + 50.0 * math.cos(2 * math.pi * i / 400), 50.0 + 50.0 * math.sin(2 * math.pi * i / 400))
        for i in range(400)
    )
    simplified = simplify_polygon(circle, 0.5)
    assert 8 <= len(simplified) < 60, len(simplified)
    assert _max_deviation(circle, simplified) <= 0.5


def test_a_tighter_tolerance_keeps_more_points() -> None:
    """Otherwise a `simplify_polygon` that ignored its tolerance would pass the test above."""
    circle = tuple(
        (50.0 * math.cos(2 * math.pi * i / 400), 50.0 * math.sin(2 * math.pi * i / 400))
        for i in range(400)
    )
    coarse = simplify_polygon(circle, 2.0)
    fine = simplify_polygon(circle, 0.05)
    assert len(coarse) < len(fine) < 400
    assert _max_deviation(circle, coarse) <= 2.0


def test_simplification_leaves_no_seam_where_the_ring_closes() -> None:
    """A ring simplified from vertex 0 in one pass keeps both its first neighbours, leaving
    one edge a tenth the length of the rest. Bounded from both sides: a single retained
    vertex would make min and max equal and pass a one-sided check."""
    circle = tuple(
        (50.0 * math.cos(2 * math.pi * i / 400), 50.0 * math.sin(2 * math.pi * i / 400))
        for i in range(400)
    )
    ring = simplify_polygon(circle, 0.5)
    lengths = [math.dist(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
    assert len(lengths) > 8
    assert min(lengths) > 0.5 * max(lengths)
    assert max(lengths) < 2.0 * min(lengths)


def test_simplify_refuses_a_zero_tolerance() -> None:
    with pytest.raises(ValueError, match="tolerance_mm must exceed"):
        simplify_polygon(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), 0.0)


def test_simplify_keeps_a_triangle_whole() -> None:
    triangle = ((0.0, 0.0), (10.0, 0.0), (5.0, 8.0))
    assert simplify_polygon(triangle, 5.0) == triangle


def test_outline_from_mesh_projects_hulls_and_simplifies() -> None:
    # A 20 x 10 x 4 block, plus an interior vertex that no hull may keep.
    corners = np.array(
        [[x, y, z] for x in (0.0, 20.0) for y in (0.0, 10.0) for z in (0.0, 4.0)]
        + [[10.0, 5.0, 2.0]],
        dtype=np.float64,
    )
    # Ordered, not just a set: an unhulled projection of these same vertices simplifies to
    # the same four corners in a self-crossing order, which no projector can draw.
    outline = outline_from_mesh(FakeMesh(corners), plane="xy", simplify_mm=0.5)
    assert outline == ((0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0))
    assert polygon_is_simple(outline)
    side = outline_from_mesh(FakeMesh(corners), plane="xz", simplify_mm=0.5)
    assert side == ((0.0, 0.0), (20.0, 0.0), (20.0, 4.0), (0.0, 4.0))
    assert polygon_is_simple(side)


def test_a_degenerate_projection_is_refused_rather_than_drawn() -> None:
    flat = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(CadUnavailable, match="degenerate"):
        outline_from_mesh(FakeMesh(flat), plane="xy")


def test_missing_cad_extra_raises_a_named_error() -> None:
    """The message must name the extra, because the fix is a command."""
    with pytest.raises(CadUnavailable, match="cad"):
        geometry.load_mesh(b"solid nothing", file_type="stl")


def test_import_reads_through_the_broker_and_needs_no_path(tmp_path: Path) -> None:
    broker = FileBroker(tmp_path)
    handle = broker.create("session-1", "bracket.stl", b"solid nothing\nendsolid nothing\n")
    with pytest.raises(CadUnavailable, match="cad"):
        import_part_outline(broker, "session-1", handle)
    extensionless = broker.create("session-1", "bracket", b"solid nothing\n")
    with pytest.raises(CadUnavailable, match="no extension"):
        import_part_outline(broker, "session-1", extensionless)


def test_trimesh_is_an_extra_and_not_a_default_dependency() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    assert "trimesh" not in " ".join(project["dependencies"]).lower()
    cad = project["optional-dependencies"]["cad"]
    assert len(cad) == 1
    assert ">=" in cad[0] and "latest" not in cad[0]


def test_trimesh_is_imported_inside_a_function_only() -> None:
    source = Path(geometry.__file__).read_text(encoding="utf-8")
    for line in source.splitlines():
        if "import trimesh" in line:
            assert line.startswith("    "), line
    assert "import trimesh" in source


def test_catalogue_works_with_no_cad_installed() -> None:
    """What keeps CI honest: the fixtures carry the whole stage."""
    catalogue = catalogue_from_fixtures()
    assert catalogue.ids() == ("bonnet_plate", "handwheel_rim", "stale_gasket")
    assert len(catalogue) == 3
    assert catalogue.get("bonnet_plate").number == "V100-005-P"
    assert len(catalogue.outline_mm("bonnet_plate")) == 8
    # The 400-point export is simplified once, at construction.
    assert 8 <= len(catalogue.outline_mm("handwheel_rim")) < 60


def test_catalogue_precomputes_every_outline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any lazy computation is a fast-loop hazard."""
    catalogue = catalogue_from_fixtures()

    def explode(points: object, tolerance_mm: float) -> tuple[Point, ...]:
        raise AssertionError("simplify_polygon must not run after construction")

    monkeypatch.setattr(geometry, "simplify_polygon", explode)
    for part_id in catalogue.ids():
        assert len(catalogue.outline_mm(part_id)) >= 3
        assert catalogue.bounds_mm(part_id).w_mm > 0.0
    # And the patch really would have fired: construction now raises.
    with pytest.raises(AssertionError, match="must not run after construction"):
        catalogue_from_fixtures()


def test_bounds_are_derived_from_the_outline_not_declared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Trusting a stale declared size is how a projected outline ends up the wrong size."""
    stale = fixture_part("stale-gasket")
    assert stale.nominal_size_mm == (34.0, 30.0)
    with caplog.at_level(logging.WARNING, logger="spatial.guidance"):
        catalogue = PartCatalogue({stale.id: stale})
    bounds = catalogue.bounds_mm("stale_gasket")
    assert (bounds.w_mm, bounds.h_mm) == (30.0, 30.0)
    assert (bounds.x_mm, bounds.y_mm) == (0.0, 0.0)
    assert "the outline wins" in caplog.text
    assert "34.00" in caplog.text and "30.00" in caplog.text


def test_an_agreeing_part_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """The warning above must be about the disagreement, not about every part."""
    agreeing = fixture_part("bonnet-plate")
    with caplog.at_level(logging.WARNING, logger="spatial.guidance"):
        PartCatalogue({agreeing.id: agreeing})
    assert caplog.text == ""


def test_by_marker_returns_none_for_an_unassigned_marker() -> None:
    catalogue = catalogue_from_fixtures()
    found = catalogue.by_marker(21)
    assert found is not None
    assert found.id == "handwheel_rim"
    assert catalogue.by_marker(99) is None


def test_two_parts_cannot_claim_one_marker() -> None:
    first = fixture_part("handwheel-rim")
    second = first.model_copy(update={"id": "spare_rim"})
    with pytest.raises(ValueError, match="marker 21 is claimed by both"):
        PartCatalogue({first.id: first, second.id: second})


def test_catalogue_from_the_reference_procedure() -> None:
    procedure = load_procedure(json.loads(PROCEDURE.read_text(encoding="utf-8")))
    catalogue = PartCatalogue.from_procedure(procedure)
    assert catalogue.ids() == ("body", "bonnet", "gasket", "handwheel", "seat", "stem")
    assert catalogue.bounds_mm("body").w_mm == 90.0
    marked = catalogue.by_marker(13)
    assert marked is not None
    assert marked.id == "bonnet"


def test_an_unknown_part_is_a_named_key_error() -> None:
    catalogue = catalogue_from_fixtures()
    with pytest.raises(KeyError, match="no part 'flange'"):
        catalogue.outline_mm("flange")
