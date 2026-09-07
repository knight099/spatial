import numpy as np
import pytest

from core.desk_sense.autocal import AutoCalibrationResult, AutoCalibrator
from core.desk_sense.models import ScaleSource
from core.desk_sense.scale import apply_scale, assumed_scale, scale_from_measurement
from core.simulation.desk import VirtualDesk

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)


def calibrate(assumed_size: tuple[float, float]) -> tuple[VirtualDesk, AutoCalibrationResult]:
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR)

    def capture(frame: np.ndarray) -> np.ndarray:
        return virtual.render_camera(frame)

    result = AutoCalibrator().run(
        capture,
        calibration_id="cal-scale",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        projector_size=PROJECTOR,
        desk_size_m=assumed_size,
    )
    return virtual, result


def span(homography, first: tuple[float, float], second: tuple[float, float]) -> float:
    return float(np.hypot(*np.subtract(homography.apply(second), homography.apply(first))))


def test_one_spoken_number_recovers_true_scale() -> None:
    """Calibrated with a wrong assumed size, then corrected by one measurement."""
    virtual, result = calibrate(assumed_size=(1.0, 1.0))
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    left = desk_to_camera.apply((0.05, DESK[1] / 2))
    right = desk_to_camera.apply((DESK[0] - 0.05, DESK[1] / 2))
    truth_span = DESK[0] - 0.10

    # The assumed size was wrong, so the unscaled desk frame measures the wrong
    # distance. Without this the assertion below could pass on a no-op scale.
    before = span(result.calibration.camera_to_desk(), left, right)
    assert abs(before - truth_span) > 0.10

    scale = scale_from_measurement(
        result.calibration,
        observed_span_m=truth_span,
        reference_points_camera=(left, right),
    )
    scaled = apply_scale(result.calibration, scale.scale_factor).camera_to_desk()
    assert span(scaled, left, right) == pytest.approx(truth_span, rel=0.03)
    assert scale.source is ScaleSource.spoken_measurement


def test_scaling_preserves_the_camera_to_projector_chain() -> None:
    """Rescaling the desk frame must not move projected content on the desk."""
    _, result = calibrate(assumed_size=(1.0, 1.0))
    original = result.calibration
    scaled = apply_scale(original, 1.35)
    # The desk frame really did change, so the equality below is compensation and
    # not a scale that quietly did nothing.
    assert not np.allclose(
        np.asarray(scaled.camera_to_desk_matrix), np.asarray(original.camera_to_desk_matrix)
    )
    for point in ((120.0, 110.0), (480.0, 150.0), (500.0, 360.0)):
        assert scaled.camera_pixel_to_projector_pixel(point) == pytest.approx(
            original.camera_pixel_to_projector_pixel(point), abs=1.0
        )


def test_scale_result_reports_desk_size() -> None:
    virtual, result = calibrate(assumed_size=(1.0, 1.0))
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    scale = scale_from_measurement(
        result.calibration,
        observed_span_m=DESK[0] - 0.10,
        reference_points_camera=(
            desk_to_camera.apply((0.05, DESK[1] / 2)),
            desk_to_camera.apply((DESK[0] - 0.05, DESK[1] / 2)),
        ),
    )
    assert scale.desk_size_m[0] == pytest.approx(DESK[0], rel=0.06)
    # The height comes along too: the assumed 1.0 m square becomes 1.2 m square, so a
    # size that ignored the factor would report 1.0 here.
    assert scale.desk_size_m[1] == pytest.approx(DESK[0], rel=0.06)


def test_absurd_measurements_are_rejected() -> None:
    _, result = calibrate(assumed_size=(1.0, 1.0))
    points = ((100.0, 200.0), (500.0, 200.0))
    for bad in (0.0, -1.0, 0.001, 42.0):
        with pytest.raises(ValueError, match="measurement"):
            scale_from_measurement(
                result.calibration, observed_span_m=bad, reference_points_camera=points
            )
    # A sane measurement between the same two points is accepted, so the rejections
    # above are the bounds and not a function that always raises.
    assert (
        scale_from_measurement(
            result.calibration, observed_span_m=1.0, reference_points_camera=points
        ).scale_factor
        > 0.0
    )


def test_coincident_reference_points_are_rejected() -> None:
    _, result = calibrate(assumed_size=(1.0, 1.0))
    with pytest.raises(ValueError, match="distinct"):
        scale_from_measurement(
            result.calibration,
            observed_span_m=1.0,
            reference_points_camera=((200.0, 200.0), (200.0, 200.0)),
        )


def test_assumed_scale_cannot_satisfy_a_tight_tolerance() -> None:
    """An unscaled desk must never claim it can judge a 1 mm tolerance."""
    result = assumed_scale(desk_size_m=(1.2, 0.7))
    assert result.source is ScaleSource.assumed
    assert result.scale_factor == 1.0
    assert result.accuracy.is_sufficient_for(1.0) is False
    assert result.accuracy.is_sufficient_for(5.0) is False
    # A measured scale can satisfy a tolerance it is good enough for, so the two
    # refusals above are the assumed error and not a check that never passes.
    assert result.accuracy.is_sufficient_for(600.0) is True
