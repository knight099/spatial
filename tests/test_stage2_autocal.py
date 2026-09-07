import numpy as np
import pytest

from core.desk_sense.autocal import (
    MIN_OBSERVATIONS,
    AutoCalibrationResult,
    AutoCalibrator,
    CalibrationFailed,
)
from core.desk_sense.patterns import BLOB_COUNT, build_sequence, pattern_frame
from core.simulation.desk import VirtualDesk

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)


def desk() -> VirtualDesk:
    return VirtualDesk(desk_size_m=DESK, camera_size=CAMERA, projector_size=PROJECTOR)


def test_ground_truth_maps_desk_corners_into_the_camera_image() -> None:
    virtual = desk()
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    seen = []
    for corner in ((0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])):
        x, y = desk_to_camera.apply(corner)
        assert 0 <= x <= CAMERA[0]
        assert 0 <= y <= CAMERA[1]
        seen.append((x, y))
    # The desk fills a real part of the frame rather than collapsing to a point,
    # which the bounds above would also accept.
    xs = [x for x, _ in seen]
    ys = [y for _, y in seen]
    assert max(xs) - min(xs) > CAMERA[0] * 0.5
    assert max(ys) - min(ys) > CAMERA[1] * 0.5


def test_rendered_camera_frame_has_expected_shape_and_type() -> None:
    frame = desk().render_camera(pattern_frame(PROJECTOR, step=0))
    assert frame.shape == (CAMERA[1], CAMERA[0])
    assert frame.dtype == np.uint8


def test_projected_blobs_appear_where_ground_truth_says_they_should() -> None:
    virtual = desk()
    sequence = build_sequence(PROJECTOR)
    frame = virtual.render_camera(pattern_frame(PROJECTOR, step=0))
    projector_to_camera = virtual.truth_desk_to_projector.inverse().then(
        virtual.truth_camera_to_desk.inverse()
    )
    lit = [
        centre for index, centre in enumerate(sequence.blob_centres) if sequence.codes[index][0]
    ]
    hits = 0
    for centre in lit:
        cx, cy = projector_to_camera.apply(centre)
        if 2 < cx < CAMERA[0] - 2 and 2 < cy < CAMERA[1] - 2:
            patch = frame[int(cy) - 2 : int(cy) + 3, int(cx) - 2 : int(cx) + 3]
            if patch.size and patch.max() > 150:
                hits += 1
    # Half the lit blobs is the floor because the projector's trapezoid extends past
    # the camera's; both sides, so a renderer that lit the whole frame fails too.
    assert len(lit) // 2 <= hits <= len(lit)


def test_physical_objects_darken_the_region_they_occupy() -> None:
    virtual = desk()
    blank = np.zeros((PROJECTOR[1], PROJECTOR[0]), dtype=np.uint8)
    clear = virtual.render_camera(blank)
    cluttered = virtual.render_camera(blank, objects=[(0.2, 0.2, 0.2, 0.2)])
    assert cluttered.mean() < clear.mean()
    # The darkening is local: the object covers part of the desk, not all of it.
    assert cluttered.mean() > clear.mean() * 0.5


def test_capture_sequence_returns_one_frame_per_step() -> None:
    sequence = build_sequence(PROJECTOR)
    frames = desk().capture_sequence(sequence)
    assert len(frames) == sequence.length
    assert not np.array_equal(frames[0], frames[1])


def test_rendering_is_reproducible_for_a_fixed_seed() -> None:
    frame_a = VirtualDesk(DESK, CAMERA, PROJECTOR, seed=5).render_camera(
        pattern_frame(PROJECTOR, step=2)
    )
    frame_b = VirtualDesk(DESK, CAMERA, PROJECTOR, seed=5).render_camera(
        pattern_frame(PROJECTOR, step=2)
    )
    assert np.array_equal(frame_a, frame_b)
    # A different seed gives a different frame, so the equality above is the seed
    # doing its job rather than the noise term being switched off.
    frame_c = VirtualDesk(DESK, CAMERA, PROJECTOR, seed=6).render_camera(
        pattern_frame(PROJECTOR, step=2)
    )
    assert not np.array_equal(frame_a, frame_c)


def test_shift_changes_the_ground_truth_homography() -> None:
    original = desk()
    moved = original.shift(dx_m=0.05, dy_m=0.0)
    assert not np.allclose(
        np.asarray(original.truth_camera_to_desk.as_list()),
        np.asarray(moved.truth_camera_to_desk.as_list()),
    )
    # The move is the size asked for: the camera pixel that used to sit on the desk
    # origin now reads 50 mm along, give or take a tenth of a millimetre, and has
    # not moved across.
    before = original.truth_camera_to_desk.inverse().apply((0.0, 0.0))
    after = moved.truth_camera_to_desk.apply(before)
    assert abs(after[0] - 0.05) < 1e-4
    assert abs(after[1]) < 1e-4


def run_against(virtual: VirtualDesk, **capture_kwargs) -> AutoCalibrationResult:
    def capture(projector_frame: np.ndarray) -> np.ndarray:
        return virtual.render_camera(projector_frame, **capture_kwargs)

    return AutoCalibrator().run(
        capture,
        calibration_id="cal-auto",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        projector_size=PROJECTOR,
        desk_size_m=DESK,
    )


def test_autocalibration_recovers_ground_truth_within_stated_accuracy() -> None:
    virtual = desk()
    result = run_against(virtual)
    recovered = result.calibration.camera_to_desk()
    truth = virtual.truth_camera_to_desk

    errors_mm = []
    for cx in range(60, CAMERA[0] - 60, 40):
        for cy in range(60, CAMERA[1] - 60, 40):
            got = recovered.apply((cx, cy))
            want = truth.apply((cx, cy))
            errors_mm.append(float(np.hypot(got[0] - want[0], got[1] - want[1]) * 1000.0))
    # Guard the guard: a homography that mapped everything to one point would give a
    # tiny spread here, so the sample must span the desk.
    assert len(errors_mm) > 50
    assert float(np.percentile(errors_mm, 95)) < 5.0


def test_reported_accuracy_is_not_optimistic() -> None:
    """The number we publish must bound the error we actually have."""
    virtual = desk()
    result = run_against(virtual)
    recovered = result.calibration.camera_to_desk()
    truth = virtual.truth_camera_to_desk
    worst_mm = max(
        float(np.hypot(*(np.subtract(recovered.apply(point), truth.apply(point))))) * 1000.0
        for point in ((100, 100), (500, 120), (520, 400), (110, 390))
    )
    assert worst_mm > 0.0, "a zero-error fit would make the bound below vacuous"
    assert result.accuracy.p95_mm >= worst_mm / 4.0, "reported accuracy is wildly optimistic"


def test_autocalibration_survives_a_cluttered_desk() -> None:
    result = run_against(desk(), objects=[(0.1, 0.1, 0.2, 0.15), (0.8, 0.4, 0.2, 0.2)])
    assert MIN_OBSERVATIONS <= result.observation_count <= BLOB_COUNT


def test_autocalibration_reports_how_many_blobs_it_rejected() -> None:
    # An occluder, not merely a dark object: a dark surface still modulates when the
    # projector blinks and its blobs still decode. Something that reflects nothing is
    # what makes a blob unobservable, and the count must say so rather than quietly
    # calibrating from whatever was left.
    result = run_against(desk(), occluders=[(0.1, 0.1, 0.5, 0.5)])
    assert result.rejected_count > 0
    assert result.observation_count + result.rejected_count == BLOB_COUNT
    # A clear desk rejects nothing, so the count above is the occluder's doing.
    assert run_against(desk()).rejected_count == 0


def test_autocalibration_fails_loudly_when_the_camera_sees_nothing() -> None:
    def blind(_: np.ndarray) -> np.ndarray:
        return np.zeros((CAMERA[1], CAMERA[0]), dtype=np.uint8)

    with pytest.raises(CalibrationFailed, match="could not see"):
        AutoCalibrator().run(
            blind,
            calibration_id="cal-blind",
            camera_id="cam-1",
            desk_id="virtual",
            projector_id="proj-1",
            projector_size=PROJECTOR,
            desk_size_m=DESK,
        )


def test_autocalibration_is_deterministic_for_a_fixed_virtual_desk() -> None:
    first = run_against(VirtualDesk(DESK, CAMERA, PROJECTOR, seed=9))
    second = run_against(VirtualDesk(DESK, CAMERA, PROJECTOR, seed=9))
    assert np.allclose(
        np.asarray(first.calibration.camera_to_desk_matrix),
        np.asarray(second.calibration.camera_to_desk_matrix),
    )
