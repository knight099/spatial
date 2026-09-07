"""Where a panel actually goes.

A remembered position is a preference. The desk is a shared physical surface: the
spot where a panel lived yesterday may hold a torque wrench today. So placement
negotiates — honour the preference if it is free and legible, otherwise move to
the nearest place that is and say why, in words a person can act on.

Refusing is a valid outcome. Drawing a panel on top of a customer's part, or on a
region we cannot see, is worse than saying there is no room.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from core.desk_sense.models import BoundsM, DeskSenseState, Occupancy

SEARCH_STEP_M = 0.05
# Candidate rectangles are tested a micron inside their own edges. A panel whose edge
# lands exactly on a cell boundary otherwise "overlaps" the neighbouring cell by a
# rounding error — 0.05 m steps do not land exactly on 0.2 m cell edges in binary — and
# a single unknown cell next door would then veto every legal position on the desk.
EDGE_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class PlacementRequest:
    panel_id: str
    size_m: tuple[float, float]
    preferred_origin_m: tuple[float, float] | None
    min_legibility: float = 0.5


@dataclass(frozen=True)
class PlacementDecision:
    panel_id: str
    bounds_m: BoundsM | None
    honoured_preference: bool
    reason: str


def _overlaps(first: BoundsM, second: BoundsM) -> bool:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _fits(
    bounds: BoundsM,
    state: DeskSenseState,
    min_legibility: float,
    occupied_by_others: Sequence[BoundsM],
) -> bool:
    if any(_overlaps(bounds, other) for other in occupied_by_others):
        return False
    return state.is_usable_for(_inset(bounds), min_legibility=min_legibility)


def _inset(bounds: BoundsM) -> BoundsM:
    x, y, width, height = bounds
    tolerance = min(EDGE_TOLERANCE_M, width / 4.0, height / 4.0)
    return (
        x + tolerance,
        y + tolerance,
        width - 2.0 * tolerance,
        height - 2.0 * tolerance,
    )


def _desk_extent(state: DeskSenseState) -> tuple[float, float]:
    if not state.regions:
        return (0.0, 0.0)
    return (
        max(region.bounds_m[0] + region.bounds_m[2] for region in state.regions),
        max(region.bounds_m[1] + region.bounds_m[3] for region in state.regions),
    )


def place(
    request: PlacementRequest,
    state: DeskSenseState,
    *,
    occupied_by_others: Sequence[BoundsM] = (),
) -> PlacementDecision:
    width, height = request.size_m
    extent_x, extent_y = _desk_extent(state)
    if width > extent_x or height > extent_y:
        return PlacementDecision(
            request.panel_id,
            None,
            False,
            "That panel is larger than the desk, so it will not fit anywhere.",
        )

    if request.preferred_origin_m is not None:
        preferred = (*request.preferred_origin_m, width, height)
        if _fits(preferred, state, request.min_legibility, occupied_by_others):
            return PlacementDecision(
                request.panel_id, preferred, True, "Placed where you last left it."
            )

    anchor = request.preferred_origin_m or (0.0, 0.0)
    candidates: list[tuple[float, BoundsM]] = []
    # Multiplied, not accumulated: repeated `+= 0.05` drifts, and a candidate origin that
    # misses a cell edge by 1e-16 is the difference between a placement and a refusal.
    rows = int((extent_y - height) / SEARCH_STEP_M) + 1
    cols = int((extent_x - width) / SEARCH_STEP_M) + 1
    for row in range(max(rows, 0)):
        for col in range(max(cols, 0)):
            x, y = col * SEARCH_STEP_M, row * SEARCH_STEP_M
            bounds = (x, y, width, height)
            if _fits(bounds, state, request.min_legibility, occupied_by_others):
                candidates.append((abs(x - anchor[0]) + abs(y - anchor[1]), bounds))

    if not candidates:
        blocked = any(region.occupancy is Occupancy.occupied for region in state.regions)
        reason = (
            "The desk is too cluttered right now — clear some space and I will place it."
            if blocked
            else "I cannot find a spot on this desk where the panel would be easy to read."
        )
        return PlacementDecision(request.panel_id, None, False, reason)

    _, chosen = min(candidates, key=lambda item: item[0])
    if request.preferred_origin_m is None:
        reason = "No saved position, so I picked a clear, readable spot."
    else:
        reason = "Moved from your usual spot because something is there."
    return PlacementDecision(request.panel_id, chosen, False, reason)
