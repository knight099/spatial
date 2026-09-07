import numpy as np

from core.calibration.models import PlanarCalibration
from core.calibration.planar import PlanarCalibrationService
from core.desk_sense.autocal import CaptureFn
from core.desk_sense.drift import (
    DRIFT_RECALIBRATE_MM,
    MIN_CONFIDENT_BLOBS,
    PROBE_STEPS,
    check_drift,
)
from core.simulation.desk import VirtualDesk

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)


def calibration_for(virtual: VirtualDesk) -> PlanarCalibration:
    desk_points = [(0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])]
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    return PlanarCalibrationService().create(
        calibration_id="cal-drift",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        camera_points=[desk_to_camera.apply(point) for point in desk_points],
        desk_points=desk_points,
        projector_points=[virtual.truth_desk_to_projector.apply(point) for point in desk_points],
    )


def capture_from(virtual: VirtualDesk, **kwargs) -> CaptureFn:
    def capture(frame: np.ndarray) -> np.ndarray:
        return virtual.render_camera(frame, **kwargs)

    return capture


def test_stationary_desk_reports_no_drift() -> None:
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    report = check_drift(capture_from(virtual), calibration_for(virtual), PROJECTOR)
    assert report.confident is True
    assert report.observed_count >= MIN_CONFIDENT_BLOBS
    # Bounded below as well: a stationary desk still has a real residual, so a zero
    # here would mean the probe never measured anything.
    assert 0.0 < report.drift_mm < DRIFT_RECALIBRATE_MM
    assert report.needs_recalibration is False


def test_moved_camera_is_detected_and_triggers_recalibration() -> None:
    original = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    calibration = calibration_for(original)
    # A knocked camera, not a relabelled desk frame: `shift` moves the desk and the
    # projected rectangle together, which leaves camera↔projector agreement — and so
    # the drift — untouched.
    moved = original.move_camera(dx_px=20.0, dy_px=10.0)
    report = check_drift(capture_from(moved), calibration, PROJECTOR)
    assert report.confident is True
    # Twenty-two camera pixels is roughly 48 mm on this desk, and the report must be in
    # that neighbourhood rather than merely large: a drift of a metre would also clear
    # the threshold.
    assert DRIFT_RECALIBRATE_MM < report.drift_mm < 90.0
    assert report.needs_recalibration is True


def test_small_movement_is_reported_without_forcing_recalibration() -> None:
    original = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    calibration = calibration_for(original)
    nudged = original.move_camera(dx_px=1.0, dy_px=0.0)
    report = check_drift(capture_from(nudged), calibration, PROJECTOR)
    assert report.confident is True
    assert 0.0 < report.drift_mm < DRIFT_RECALIBRATE_MM
    assert report.needs_recalibration is False


def test_occluded_probe_is_not_confident_and_does_not_trigger() -> None:
    """A hand over the desk must never be read as the desk having moved.

    The blocker is an *occluder*, not a dark object: a dark surface still modulates
    when the projector blinks, so its blobs still decode. Only something that
    reflects nothing makes the probe genuinely blind.
    """
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    calibration = calibration_for(virtual)
    blocked = capture_from(virtual, occluders=[(0.0, 0.0, DESK[0], DESK[1])])
    report = check_drift(blocked, calibration, PROJECTOR)
    assert report.confident is False
    assert report.observed_count < MIN_CONFIDENT_BLOBS
    assert report.needs_recalibration is False
    assert report.drift_mm == 0.0


def test_probe_is_short_enough_to_run_periodically() -> None:
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    calls = 0

    def counting(frame: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return virtual.render_camera(frame)

    report = check_drift(counting, calibration_for(virtual), PROJECTOR)
    assert calls == PROBE_STEPS <= 4
    # And the short probe still produced an answer, so the frame count above is not
    # cheap because the probe gave up.
    assert report.confident is True
