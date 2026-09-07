import numpy as np
import pytest

from core.calibration.models import PlanarCalibration
from core.calibration.planar import PlanarCalibrationService
from core.desk_sense.normalize import ProjectorNormalizer
from core.desk_sense.patterns import pattern_frame
from core.simulation.desk import VirtualDesk

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    """Build a PlanarCalibration from the virtual desk's ground truth."""
    desk_points = [(0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])]
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    return PlanarCalibrationService().create(
        calibration_id="cal-test",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        camera_points=[desk_to_camera.apply(point) for point in desk_points],
        desk_points=desk_points,
        projector_points=[virtual.truth_desk_to_projector.apply(point) for point in desk_points],
    )


def bright(size: tuple[int, int]) -> np.ndarray:
    return np.full((size[1], size[0]), 255, dtype=np.uint8)


def test_albedo_is_stable_across_different_projected_content(virtual, calibration) -> None:
    """The whole point: what the projector shows must not change inferred albedo."""
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    white = normalizer.normalize(virtual.render_camera(bright(PROJECTOR)), bright(PROJECTOR))
    patterned = pattern_frame(PROJECTOR, step=0)
    coded = normalizer.normalize(virtual.render_camera(patterned), patterned)

    shared = white.reliable & coded.reliable
    assert shared.sum() > 1000
    difference = np.abs(white.albedo[shared] - coded.albedo[shared])
    assert float(np.percentile(difference, 95)) < 0.15
    # The two raw frames really do differ, so the stability above is normalization
    # working rather than the projector content being identical.
    raw = np.abs(
        virtual.render_camera(bright(PROJECTOR)).astype(float)
        - virtual.render_camera(patterned).astype(float)
    )
    assert float(np.percentile(raw, 95)) > 40.0


def test_unlit_regions_are_marked_unreliable(virtual, calibration) -> None:
    dark = np.zeros((PROJECTOR[1], PROJECTOR[0]), dtype=np.uint8)
    frame = ProjectorNormalizer(calibration, CAMERA).normalize(virtual.render_camera(dark), dark)
    assert frame.reliable.mean() < 0.2
    assert np.all(frame.albedo[~frame.reliable] == 0.0)
    # A lit desk is mostly reliable, so the bound above is the darkness and not a
    # mask that is always empty.
    lit = ProjectorNormalizer(calibration, CAMERA).normalize(
        virtual.render_camera(bright(PROJECTOR)), bright(PROJECTOR)
    )
    assert lit.reliable.mean() > 0.5


def test_physical_object_lowers_albedo_where_it_sits(virtual, calibration) -> None:
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    lit = bright(PROJECTOR)
    clear = normalizer.normalize(virtual.render_camera(lit), lit)
    occupied = normalizer.normalize(
        virtual.render_camera(lit, objects=[(0.3, 0.2, 0.25, 0.25)]), lit
    )
    shared = clear.reliable & occupied.reliable
    assert occupied.albedo[shared].mean() < clear.albedo[shared].mean()
    # And by a margin an occupancy threshold can act on, not a rounding difference.
    drop = float(clear.albedo[shared].mean() - occupied.albedo[shared].mean())
    assert 0.01 < drop < 0.5


def test_reliable_fraction_reports_coverage(virtual, calibration) -> None:
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    lit = bright(PROJECTOR)
    fraction = normalizer.reliable_fraction(normalizer.normalize(virtual.render_camera(lit), lit))
    # The projector's trapezoid covers most but not all of the camera's view, so a
    # fraction of exactly 1.0 would mean the reliability mask is not being computed.
    assert 0.5 < fraction < 1.0


def test_shape_mismatch_is_an_error(virtual, calibration) -> None:
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    with pytest.raises(ValueError, match="shape"):
        normalizer.normalize(np.zeros((10, 10), dtype=np.uint8), bright(PROJECTOR))
