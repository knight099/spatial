"""Which patches of desk guidance may draw on, in millimetres.

Two things constrain a rectangle: the region grid Desk Sense maintains, and the surveyed
usable polygon. The polygon is the finer of the two — a region can be free while part of it
lies off the surveyed surface entirely — and it has to take part in `place`'s *search*
rather than veto its answer, which is what `polygon_restricted` is for.

This lives apart from `render.py` because more than one thing places something: the panel,
the exploded area, callouts and reference images all ask the same question, and the answer
must not fork.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.desk_sense.models import DeskSenseState, Occupancy
from core.guidance.models import Point
from core.surface.scene import RectMM
from core.surface.units import bounds_m_from_rect, m_to_mm, rect_from_bounds_m


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting, with the boundary counted as inside."""
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        if (ay > y) != (by > y):
            crossing = ax + (y - ay) / (by - ay) * (bx - ax)
            if abs(crossing - x) < 1e-9:
                return True
            if x < crossing:
                inside = not inside
        elif ay == y and by == y and min(ax, bx) <= x <= max(ax, bx):
            return True
    return inside


def corners(rect: RectMM) -> tuple[Point, ...]:
    return (
        (rect.x_mm, rect.y_mm),
        (rect.x_mm + rect.w_mm, rect.y_mm),
        (rect.x_mm + rect.w_mm, rect.y_mm + rect.h_mm),
        (rect.x_mm, rect.y_mm + rect.h_mm),
    )


def within_usable_polygon(rect: RectMM, desk_state: DeskSenseState | None) -> bool:
    """Every corner inside the surveyed polygon. An empty polygon constrains nothing.

    The polygon comes from `core/desk_sense/usable_area.py`.
    """
    if desk_state is None or not desk_state.usable_polygon_m:
        return True
    polygon = tuple((m_to_mm(x), m_to_mm(y)) for x, y in desk_state.usable_polygon_m)
    return all(point_in_polygon(corner, polygon) for corner in corners(rect))


def polygon_restricted(desk_state: DeskSenseState) -> DeskSenseState:
    """Regions not wholly inside the surveyed polygon become `unknown`.

    Checking the chosen rect afterwards would refuse a desk that has plenty of room a few
    centimetres further along — `place` returns the spot nearest the anchor, and the nearest
    spot is exactly the one a polygon that starts mid-desk excludes. Downgrading to `unknown`
    rather than `occupied` is the honest label: outside the surveyed polygon is precisely
    "we cannot see there", which `Occupancy.unknown` already means.
    """
    if not desk_state.usable_polygon_m:
        return desk_state
    regions = tuple(
        region
        if within_usable_polygon(rect_from_bounds_m(region.bounds_m), desk_state)
        else region.model_copy(update={"occupancy": Occupancy.unknown})
        for region in desk_state.regions
    )
    return desk_state.model_copy(update={"regions": regions})


def is_usable(rect: RectMM, desk_state: DeskSenseState | None, min_legibility: float) -> bool:
    if desk_state is None:
        return True
    if not within_usable_polygon(rect, desk_state):
        return False
    return desk_state.is_usable_for(bounds_m_from_rect(rect), min_legibility=min_legibility)
