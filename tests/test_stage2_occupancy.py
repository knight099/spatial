import numpy as np
import pytest

from core.calibration.planar import PlanarCalibrationService
from core.desk_sense.models import Occupancy
from core.desk_sense.normalize import ProjectorNormalizer
from core.desk_sense.occupancy import OccupancyGrid
from core.simulation.desk import VirtualDesk
from tests.test_interaction import hand_at_desk_point

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)
OBJECT = (0.15, 0.15, 0.3, 0.25)


@pytest.fixture
def rig():
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    desk_points = [(0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])]
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    calibration = PlanarCalibrationService().create(
        calibration_id="cal-occ",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        camera_points=[desk_to_camera.apply(point) for point in desk_points],
        desk_points=desk_points,
        projector_points=[virtual.truth_desk_to_projector.apply(point) for point in desk_points],
    )
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    grid = OccupancyGrid(calibration, DESK)
    lit = np.full((PROJECTOR[1], PROJECTOR[0]), 255, dtype=np.uint8)
    grid.set_reference(normalizer.normalize(virtual.render_camera(lit), lit))
    return virtual, normalizer, grid, lit


def hold(
    grid,
    normalizer,
    virtual,
    projector_image,
    *,
    objects=(),
    hands=(),
    start_s=0.0,
    duration_s=3.0,
    hz=10.0,
):
    t = start_s
    step = 1.0 / hz
    regions = grid.regions()
    while t < start_s + duration_s:
        t += step
        frame = normalizer.normalize(
            virtual.render_camera(projector_image, objects=objects), projector_image
        )
        regions = grid.update(frame, hands, CAMERA, t)
    return regions


def occupancy_over(regions, bounds) -> set[Occupancy]:
    return {region.occupancy for region in regions if region.overlaps(bounds)}


def test_clear_desk_is_free(rig) -> None:
    virtual, normalizer, grid, lit = rig
    regions = hold(grid, normalizer, virtual, lit, duration_s=3.0)
    assert all(region.occupancy is Occupancy.free for region in regions)
    assert len(regions) == grid.cols * grid.rows


def test_object_becomes_occupied_after_the_reserve_window(rig) -> None:
    virtual, normalizer, grid, lit = rig
    early = hold(grid, normalizer, virtual, lit, objects=[OBJECT], duration_s=0.5)
    assert Occupancy.occupied not in occupancy_over(early, OBJECT)
    settled = hold(grid, normalizer, virtual, lit, objects=[OBJECT], start_s=0.5, duration_s=2.0)
    assert Occupancy.occupied in occupancy_over(settled, OBJECT)
    # The reservation is local: a cell on the far side of the desk stays free, so the
    # assertion above is the object and not a grid that turned wholly occupied.
    far = [region for region in settled if not region.overlaps(OBJECT)]
    assert far
    assert Occupancy.occupied not in {region.occupancy for region in far}


def test_removed_object_releases_only_after_the_release_window(rig) -> None:
    virtual, normalizer, grid, lit = rig
    hold(grid, normalizer, virtual, lit, objects=[OBJECT], duration_s=3.0)
    brief = hold(grid, normalizer, virtual, lit, start_s=3.0, duration_s=1.0)
    assert Occupancy.occupied in occupancy_over(brief, OBJECT)
    later = hold(grid, normalizer, virtual, lit, start_s=4.0, duration_s=3.0)
    assert Occupancy.occupied not in occupancy_over(later, OBJECT)
    assert occupancy_over(later, OBJECT) == {Occupancy.free}


def test_projected_ui_changes_do_not_create_phantom_clutter(rig) -> None:
    """REGRESSION, spec §4.4: the desk must not detect its own output as an object.

    The reference is captured under full white; here we project a UI panel over a
    dimmer field — a drastically different projected image over an unchanged desk.

    The projected image is deliberately kept bright everywhere. A dark pattern would
    make every cell `unknown` for want of light, and the test would pass without ever
    judging the desk: the plan's original version used `pattern_frame` and did exactly
    that, surviving a probe that compared un-normalized frames.
    """
    virtual, normalizer, grid, lit = rig
    panel = np.full((PROJECTOR[1], PROJECTOR[0]), 130, dtype=np.uint8)
    panel[120:600, 200:1080] = 255
    regions = hold(grid, normalizer, virtual, panel, duration_s=4.0)
    assert not any(region.occupancy is Occupancy.occupied for region in regions), (
        "projected content was misread as physical occupancy"
    )
    # The desk was actually judged rather than shrugged off as unlit, so the line above
    # is normalization working and not an absence of evidence.
    assert sum(region.occupancy is Occupancy.free for region in regions) > len(regions) // 2
    # And the projected image really did change under an unchanged desk.
    raw = np.abs(
        virtual.render_camera(lit).astype(float) - virtual.render_camera(panel).astype(float)
    )
    assert float(np.percentile(raw, 95)) > 40.0


def test_unlit_regions_report_unknown_not_free(rig) -> None:
    virtual, normalizer, grid, _lit = rig
    dark = np.zeros((PROJECTOR[1], PROJECTOR[0]), dtype=np.uint8)
    regions = hold(grid, normalizer, virtual, dark, duration_s=3.0)
    unknown = [region for region in regions if region.occupancy is Occupancy.unknown]
    assert len(unknown) > len(regions) // 2
    assert not any(region.occupancy is Occupancy.occupied for region in regions)


def test_a_hand_passing_over_never_reserves_the_desk(rig) -> None:
    virtual, normalizer, grid, lit = rig
    hand = hand_at_desk_point((0.3, 0.3), virtual.truth_camera_to_desk, CAMERA)
    # Big enough to cover the cells around (0.3, 0.3) outright: occupancy compares a
    # cell's *mean* albedo, so an object smaller than a cell is diluted below the
    # threshold — a known grid-resolution limit, not what this test is about.
    under_hand = (0.15, 0.14, 0.30, 0.28)
    regions = hold(
        grid, normalizer, virtual, lit, objects=[under_hand], hands=[hand], duration_s=5.0
    )
    over_hand = [region for region in regions if region.contains((0.3, 0.3))]
    assert over_hand
    assert all(region.occupancy is Occupancy.unknown for region in over_hand)
    # Without the hand the same object does reserve those cells, so the masking above
    # is the hand and not a grid that never reserves anything.
    grid.reset()
    without = hold(grid, normalizer, virtual, lit, objects=[under_hand], duration_s=5.0)
    assert Occupancy.occupied in {
        region.occupancy for region in without if region.contains((0.3, 0.3))
    }


def test_desk_coordinates_are_cached_and_public(rig) -> None:
    virtual, normalizer, grid, lit = rig
    frame = normalizer.normalize(virtual.render_camera(lit), lit)
    assert grid.has_reference is True
    assert OccupancyGrid(normalizer.calibration, DESK).has_reference is False
    first = grid.desk_coordinates(frame.albedo.shape, CAMERA)
    second = grid.desk_coordinates(frame.albedo.shape, CAMERA)
    # Same object identity proves the cache was hit rather than recomputed: this grid
    # runs on every perception frame, and re-solving a per-pixel homography each time
    # would show up in the Stage 0 budgets.
    assert first[0] is second[0]
    assert first[1] is second[1]
    # And the coordinates really span the desk, so the identity above is not two
    # references to an empty array.
    assert first[0].min() < 0.1 < first[0].max()


def test_reset_clears_all_state(rig) -> None:
    virtual, normalizer, grid, lit = rig
    settled = hold(grid, normalizer, virtual, lit, objects=[OBJECT], duration_s=3.0)
    assert Occupancy.occupied in {region.occupancy for region in settled}
    grid.reset()
    assert all(region.occupancy is Occupancy.unknown for region in grid.regions())


def test_update_before_reference_reports_unknown(rig) -> None:
    virtual, normalizer, _, lit = rig
    fresh = OccupancyGrid(normalizer.calibration, DESK)
    frame = normalizer.normalize(virtual.render_camera(lit), lit)
    regions = fresh.update(frame, [], CAMERA, 1.0)
    assert all(region.occupancy is Occupancy.unknown for region in regions)
