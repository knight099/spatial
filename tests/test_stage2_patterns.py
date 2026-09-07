import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from core.desk_sense.decode import MIN_CORRELATION, decode_observations
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.patterns import (
    BLOB_COUNT,
    BLOB_GRID_COLS,
    BLOB_GRID_ROWS,
    CODE_LENGTH,
    MIN_CODE_DISTANCE,
    blob_grid,
    build_sequence,
    pattern_frame,
    temporal_code,
)

SIZE = (1280, 720)


def accuracy(p95_mm: float = 2.0) -> CalibrationAccuracy:
    return CalibrationAccuracy(rms_mm=p95_mm / 2, p95_mm=p95_mm, inlier_count=40, sample_count=48)


def test_accuracy_refuses_tolerances_it_cannot_support() -> None:
    """Stage 5.5 depends on this: a tight tolerance must not be silently accepted."""
    fit = accuracy(p95_mm=2.0)
    assert fit.is_sufficient_for(10.0) is True
    assert fit.is_sufficient_for(1.0) is False
    # The safety factor is exactly 2, so 4.0 passes and anything below it does not:
    # asserting both sides of the boundary is what pins the factor rather than the sign.
    assert fit.is_sufficient_for(4.0) is True
    assert fit.is_sufficient_for(3.9) is False
    # A nonsensical tolerance is refused rather than trivially satisfied.
    assert fit.is_sufficient_for(0.0) is False


def test_accuracy_rejects_negative_error() -> None:
    with pytest.raises(ValueError):
        CalibrationAccuracy(rms_mm=-1.0, p95_mm=2.0, inlier_count=4, sample_count=4)


def test_region_legibility_is_bounded() -> None:
    with pytest.raises(ValueError):
        SurfaceRegion(id="r1", bounds_m=(0.0, 0.0, 0.1, 0.1), legibility=1.5)
    with pytest.raises(ValueError):
        SurfaceRegion(id="r1", bounds_m=(0.0, 0.0, 0.1, 0.1), legibility=-0.1)


def test_unknown_is_neither_free_nor_occupied() -> None:
    state = DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=accuracy(),
        scale_source=ScaleSource.spoken_measurement,
        regions=(
            SurfaceRegion(id="a", bounds_m=(0.0, 0.0, 0.1, 0.1), occupancy=Occupancy.free),
            SurfaceRegion(id="b", bounds_m=(0.1, 0.0, 0.1, 0.1), occupancy=Occupancy.unknown),
            SurfaceRegion(id="c", bounds_m=(0.2, 0.0, 0.1, 0.1), occupancy=Occupancy.occupied),
        ),
    )
    # Exactly one region is free. A `free_regions` that returned everything not
    # occupied would return {"a", "b"} and fail here, which is the point.
    assert {region.id for region in state.free_regions()} == {"a"}
    # An unknown region is not usable either: `unknown` never stands in for `free`.
    assert state.is_usable_for((0.11, 0.01, 0.05, 0.05), min_legibility=0.0) is False


def test_is_usable_for_requires_free_and_legible() -> None:
    state = DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=accuracy(),
        scale_source=ScaleSource.charuco,
        regions=(
            SurfaceRegion(
                id="bright",
                bounds_m=(0.0, 0.0, 0.2, 0.2),
                occupancy=Occupancy.free,
                legibility=0.9,
            ),
            SurfaceRegion(
                id="washed",
                bounds_m=(0.2, 0.0, 0.2, 0.2),
                occupancy=Occupancy.free,
                legibility=0.2,
            ),
        ),
    )
    assert state.is_usable_for((0.01, 0.01, 0.05, 0.05), min_legibility=0.6) is True
    assert state.is_usable_for((0.21, 0.01, 0.05, 0.05), min_legibility=0.6) is False
    # Off the desk entirely: no region backs the request, so it is not usable. An
    # `all()` over an empty list would say True.
    assert state.is_usable_for((5.0, 5.0, 0.05, 0.05), min_legibility=0.0) is False


def test_state_is_immutable() -> None:
    state = DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=accuracy(),
        scale_source=ScaleSource.assumed,
    )
    with pytest.raises(ValidationError):
        state.desk_id = "other"
    assert state.desk_id == "desk-1"


def test_grid_has_expected_count_and_lies_inside_the_margin() -> None:
    centres = blob_grid(SIZE, margin_frac=0.08)
    assert len(centres) == BLOB_GRID_COLS * BLOB_GRID_ROWS
    assert all(0.08 * 1280 <= x <= 0.92 * 1280 for x, _ in centres)
    assert all(0.08 * 720 <= y <= 0.92 * 720 for _, y in centres)
    # The margin is a real inset, not a rounding artefact: the extreme blobs sit
    # on it. Without this a margin_frac of 0 would satisfy the bounds above.
    assert min(x for x, _ in centres) == pytest.approx(0.08 * 1280)
    assert max(x for x, _ in centres) == pytest.approx(0.92 * 1280)


def test_grid_is_not_collinear() -> None:
    """A collinear grid cannot fit a homography; from_correspondences rejects it."""
    centres = np.asarray(blob_grid(SIZE))
    assert len({round(x, 3) for x, _ in centres}) == BLOB_GRID_COLS
    assert len({round(y, 3) for _, y in centres}) == BLOB_GRID_ROWS


def test_codes_are_balanced() -> None:
    for index in range(BLOB_COUNT):
        code = temporal_code(index)
        assert len(code) == CODE_LENGTH
        assert sum(code) == CODE_LENGTH // 2


def test_codes_are_unique_per_blob() -> None:
    codes = {temporal_code(index) for index in range(BLOB_COUNT)}
    assert len(codes) == BLOB_COUNT


def test_cross_correlation_is_strictly_below_self_correlation() -> None:
    """This margin is what lets decoding reject ambient light and reflections."""

    def centred(index: int) -> np.ndarray:
        code = np.asarray(temporal_code(index), dtype=float)
        return code - code.mean()

    self_corr = float(centred(0) @ centred(0))
    worst = max(
        float(centred(a) @ centred(b))
        for a in range(BLOB_COUNT)
        for b in range(BLOB_COUNT)
        if a != b
    )
    # Both sides: a self-correlation of zero would satisfy "worst < self" only if
    # worst were negative, and a code set of all-identical codes would tie.
    assert self_corr == pytest.approx(CODE_LENGTH / 4.0)
    assert worst < self_corr
    # "Below self-correlation" is not the bar that matters. Decoding accepts a
    # candidate at MIN_CORRELATION, so any pair of codes correlating above that
    # threshold lets one blob's light answer for another. The plan's original code
    # selection sat at 0.67 here and did exactly that.
    assert 0.0 <= worst / self_corr < MIN_CORRELATION
    assert worst / self_corr == pytest.approx(1.0 - 2.0 * MIN_CODE_DISTANCE / CODE_LENGTH)


def test_codes_stay_at_the_minimum_distance_the_decoder_needs() -> None:
    codes = [temporal_code(index) for index in range(BLOB_COUNT)]
    distances = [
        sum(a != b for a, b in zip(left, right, strict=True))
        for index, left in enumerate(codes)
        for right in codes[index + 1 :]
    ]
    assert min(distances) == MIN_CODE_DISTANCE
    # Balanced codes of even length can only differ in an even number of places,
    # and cannot differ in all of them, so the span is bounded above too.
    assert max(distances) <= CODE_LENGTH


def test_pattern_frame_lights_only_blobs_whose_bit_is_set() -> None:
    frame = pattern_frame(SIZE, step=0, blob_radius_px=9)
    assert frame.shape == (720, 1280)
    assert frame.dtype == np.uint8
    centres = blob_grid(SIZE)
    lit = 0
    for index, (x, y) in enumerate(centres):
        bit = temporal_code(index)[0]
        value = int(frame[round(y), round(x)])
        assert (value > 200) is bool(bit)
        lit += bit
    # Some blobs are lit and some are not, so the assertion above bit both ways.
    assert 0 < lit < len(centres)


def test_sequence_yields_one_frame_per_code_bit() -> None:
    sequence = build_sequence(SIZE)
    frames = list(sequence.frames())
    assert sequence.length == CODE_LENGTH
    assert len(frames) == CODE_LENGTH
    assert not np.array_equal(frames[0], frames[1])


def test_every_blob_is_on_at_least_once_and_off_at_least_once() -> None:
    """Needed so both the lit and unlit reference are observable for each blob."""
    for index in range(BLOB_COUNT):
        code = temporal_code(index)
        assert 0 in code and 1 in code


CAMERA_SIZE = (640, 480)


def warp_point(point: tuple[float, float], offset_x: float = 20.0) -> tuple[float, float]:
    px, py = point
    return px * 0.4 + offset_x, py * 0.5 + 15.0


def synth_camera_frames(
    sequence,
    *,
    ambient: float = 20.0,
    add_static_lamp: bool = False,
    noise: float = 0.0,
    seed: int = 3,
    offset_x: float = 20.0,
) -> list[np.ndarray]:
    """Render what a camera would see: blobs mapped by a known affine warp.

    `offset_x` slides the whole grid sideways. Past about 300 px it pushes the
    right-hand columns off the sensor, which is how a blob becomes unobservable —
    the case where a decoder that trusts brightness reports the lamp instead.
    """
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []
    for step in range(sequence.length):
        frame = np.full((CAMERA_SIZE[1], CAMERA_SIZE[0]), ambient, dtype=np.float64)
        for index, centre in enumerate(sequence.blob_centres):
            if sequence.codes[index][step]:
                cx, cy = warp_point(centre, offset_x)
                cv2.circle(frame, (round(cx), round(cy)), 6, 230, -1)
        if add_static_lamp:
            cv2.circle(frame, (600, 440), 8, 250, -1)
        if noise:
            frame += rng.normal(0.0, noise, frame.shape)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    return frames


def test_decode_recovers_most_blobs_from_clean_frames() -> None:
    sequence = build_sequence(SIZE)
    observations = decode_observations(synth_camera_frames(sequence), sequence)
    # Both sides: more than the homography needs, and never more than there are blobs.
    assert 20 <= len(observations) <= BLOB_COUNT
    assert all(obs.correlation >= MIN_CORRELATION for obs in observations)
    assert max(obs.correlation for obs in observations) <= 1.0 + 1e-9


def test_decoded_camera_points_follow_the_known_warp() -> None:
    sequence = build_sequence(SIZE)
    observations = decode_observations(synth_camera_frames(sequence), sequence)
    assert len(observations) >= 20
    for obs in observations:
        px, py = obs.projector_point
        assert obs.camera_point[0] == pytest.approx(px * 0.4 + 20.0, abs=3.0)
        assert obs.camera_point[1] == pytest.approx(py * 0.5 + 15.0, abs=3.0)


def test_static_bright_source_is_rejected() -> None:
    """A lamp or reflection does not blink in our code and must not be accepted."""
    sequence = build_sequence(SIZE)
    observations = decode_observations(
        synth_camera_frames(sequence, add_static_lamp=True), sequence
    )
    # The lamp is the brightest thing in every frame; if brightness alone drove
    # detection it would be reported. Nothing may land on it.
    assert len(observations) >= 20
    assert all(
        not (595 < obs.camera_point[0] < 605 and 435 < obs.camera_point[1] < 445)
        for obs in observations
    )


def test_a_blob_the_camera_cannot_see_is_dropped_not_answered_with_a_lamp() -> None:
    """The case where brightness and correlation disagree.

    With the grid slid off the right of the sensor, some blobs have no light of
    their own anywhere in the image. A decoder that ranks candidates by brightness
    answers those blobs with the static lamp — the brightest thing left. Only
    correlation against the blob's own code rejects it, so this is the test that
    fails if the code or the frame stack stops being mean-centred.
    """
    sequence = build_sequence(SIZE)
    offset = 350.0
    visible = [
        index
        for index, centre in enumerate(sequence.blob_centres)
        if warp_point(centre, offset)[0] <= CAMERA_SIZE[0] - 8
    ]
    # Guard the guard: the setup must leave real blobs both visible and invisible,
    # or the assertions below hold vacuously.
    assert 8 <= len(visible) < BLOB_COUNT
    observations = decode_observations(
        synth_camera_frames(sequence, add_static_lamp=True, offset_x=offset), sequence
    )
    assert 8 <= len(observations) <= len(visible)
    assert all(
        not (595 < obs.camera_point[0] < 605 and 435 < obs.camera_point[1] < 445)
        for obs in observations
    )
    # Every accepted blob is one the camera could actually see.
    reported = {obs.projector_point for obs in observations}
    assert reported <= {sequence.blob_centres[index] for index in visible}


def test_decode_survives_moderate_sensor_noise() -> None:
    sequence = build_sequence(SIZE)
    observations = decode_observations(synth_camera_frames(sequence, noise=8.0), sequence)
    assert 12 <= len(observations) <= BLOB_COUNT


def test_frame_count_mismatch_is_an_error() -> None:
    sequence = build_sequence(SIZE)
    frames = synth_camera_frames(sequence)[:-1]
    with pytest.raises(ValueError, match="frame"):
        decode_observations(frames, sequence)


def test_inconsistent_frame_shapes_are_an_error() -> None:
    sequence = build_sequence(SIZE)
    frames = synth_camera_frames(sequence)
    frames[3] = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        decode_observations(frames, sequence)
