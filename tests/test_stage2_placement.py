from collections.abc import Collection

import pytest

from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.placement import PlacementRequest, place

CELL = 0.2
COLS = 6
ROWS = 4


def grid_state(
    occupied: Collection[tuple[int, int]] = (),
    unknown: Collection[tuple[int, int]] = (),
    legibility: float = 0.9,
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
    )


def request(
    origin: tuple[float, float] | None = (0.2, 0.2),
    size: tuple[float, float] = (0.2, 0.2),
    min_legibility: float = 0.5,
) -> PlacementRequest:
    return PlacementRequest(
        panel_id="sop", size_m=size, preferred_origin_m=origin, min_legibility=min_legibility
    )


def test_preference_is_honoured_on_a_clear_desk() -> None:
    decision = place(request(), grid_state())
    assert decision.honoured_preference is True
    assert decision.bounds_m == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_occupied_preferred_spot_is_relocated_not_refused() -> None:
    decision = place(request(), grid_state(occupied={(1, 1)}))
    assert decision.bounds_m is not None
    assert decision.honoured_preference is False
    assert "something is there" in decision.reason.lower()
    # The relocation must actually leave the occupied cell, not merely report that it did.
    assert decision.bounds_m != pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_relocation_picks_a_nearby_spot() -> None:
    decision = place(request(), grid_state(occupied={(1, 1)}))
    assert decision.bounds_m is not None
    distance = abs(decision.bounds_m[0] - 0.2) + abs(decision.bounds_m[1] - 0.2)
    # Bounded below too: a zero distance would mean the panel never moved off the
    # blocked cell, which the assertion above would then be reading as a success.
    assert 0.0 < distance <= 0.6


def test_unknown_regions_are_never_used() -> None:
    """Cannot see it, will not draw on it.

    Every cell but (4, 3) is unknown, so there is exactly one legal placement. Asserting
    that precise rectangle rather than `is None or x >= 0.8` matters: refusing outright
    would satisfy the looser form without ever testing that unknown cells are avoided.
    """
    unknown = {(col, row) for col in range(COLS) for row in range(ROWS)} - {(4, 3)}
    decision = place(request(), grid_state(unknown=unknown))
    assert decision.bounds_m == pytest.approx((0.8, 0.6, 0.2, 0.2))
    assert decision.honoured_preference is False


def test_illegible_desk_yields_no_placement_with_a_plain_reason() -> None:
    state = grid_state(legibility=0.1)
    decision = place(request(), state)
    assert decision.bounds_m is None
    assert "read" in decision.reason.lower()
    # Control: the same desk with a legibility bar below 0.1 does place the panel, so the
    # refusal above is the legibility rule and not some other reason for finding no room.
    lenient = place(request(min_legibility=0.05), state)
    assert lenient.bounds_m is not None


def test_existing_panels_are_not_overlapped() -> None:
    decision = place(request(), grid_state(), occupied_by_others=[(0.2, 0.2, 0.2, 0.2)])
    assert decision.bounds_m is not None
    assert decision.bounds_m != pytest.approx((0.2, 0.2, 0.2, 0.2))
    assert decision.honoured_preference is False
    x, y, width, height = decision.bounds_m
    assert x >= 0.4 or y >= 0.4 or x + width <= 0.2 or y + height <= 0.2


def test_panel_larger_than_the_desk_is_refused_clearly() -> None:
    decision = place(
        PlacementRequest(panel_id="huge", size_m=(5.0, 5.0), preferred_origin_m=(0.0, 0.0)),
        grid_state(),
    )
    assert decision.bounds_m is None
    assert "fit" in decision.reason.lower()
    assert decision.honoured_preference is False


def test_no_preference_still_produces_a_placement() -> None:
    decision = place(request(origin=None), grid_state())
    assert decision.bounds_m is not None
    assert decision.honoured_preference is False
    assert "picked" in decision.reason.lower()
    # And the chosen rectangle sits on the desk it was given.
    x, y, width, height = decision.bounds_m
    assert 0.0 <= x and x + width <= COLS * CELL
    assert 0.0 <= y and y + height <= ROWS * CELL
