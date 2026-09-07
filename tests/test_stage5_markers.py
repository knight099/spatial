"""Stage 5 Task 6: a marked part is located in millimetres, and everything else says so."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.calibration.planar import PlanarCalibrationService
from core.desk_sense.normalize import NormalizedFrame, ProjectorNormalizer
from core.guidance.catalogue import PartCatalogue
from core.guidance.markers import (
    MarkerDetection,
    MarkerDetector,
    UnknownMarkerDictionary,
    UnlocalisedReason,
    localise_parts,
)
from core.guidance.models import Part
from core.simulation.desk import PrintedPatch, VirtualDesk

DESK = (1.2, 0.7)
CAMERA = (1280, 960)
PROJECTOR = (1280, 720)

MARKER_ID = 7
STRAY_MARKER_ID = 41
# 60 mm of ink inside an 84 mm printed square: ArUco needs a quiet zone, and a real
# printed label has one.
MARKER_MM = 60.0
QUIET_MM = 12.0
PATCH_MM = MARKER_MM + 2 * QUIET_MM
PATCH_ORIGIN_M = (0.30, 0.25)
EXPECTED_CENTRE_MM = (
    PATCH_ORIGIN_M[0] * 1000.0 + PATCH_MM / 2,
    PATCH_ORIGIN_M[1] * 1000.0 + PATCH_MM / 2,
)

MARKER_PART = Part(
    id="stem",
    number="A-1",
    name="Valve stem",
    outline_mm=((0.0, 0.0), (40.0, 0.0), (40.0, 25.0), (0.0, 25.0)),
    nominal_size_mm=(40.0, 25.0),
    marker_id=MARKER_ID,
)
PLAIN_PART = Part(
    id="gasket",
    number="A-2",
    name="Gasket",
    outline_mm=((0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)),
    nominal_size_mm=(30.0, 30.0),
)


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


DESK_CORNERS_M = [(0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])]
# The same four camera corners told they belong to a trapezoid: a calibration that has gone
# stale. Nothing physical moved, so the marker is exactly where it was — only our story
# about the desk frame is wrong, which is what `confidence` has to notice.
MILD_KEYSTONE_M = [(0.0, 0.0), (1.2, 0.0), (1.0, 0.7), (0.2, 0.7)]
BAD_KEYSTONE_M = [(0.0, 0.0), (1.2, 0.0), (0.75, 0.7), (0.45, 0.7)]


def calibration_for(
    virtual: VirtualDesk,
    desk_points: Sequence[tuple[float, float]] = tuple(DESK_CORNERS_M),
    *,
    calibration_id: str = "cal-markers",
) -> PlanarCalibration:
    """The camera and projector correspondences are always the truth; `desk_points` is the claim."""
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    return PlanarCalibrationService().create(
        calibration_id=calibration_id,
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        camera_points=[desk_to_camera.apply(point) for point in DESK_CORNERS_M],
        desk_points=list(desk_points),
        projector_points=[
            virtual.truth_desk_to_projector.apply(point) for point in DESK_CORNERS_M
        ],
    )


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    return calibration_for(virtual)


@pytest.fixture
def catalogue() -> PartCatalogue:
    return PartCatalogue({MARKER_PART.id: MARKER_PART, PLAIN_PART.id: PLAIN_PART})


def printed_marker(marker_id: int, *, pixels_per_mm: float = 4.0) -> NDArray[np.uint8]:
    """A marker with its quiet zone, as an albedo image of the printed label."""
    ink = round(MARKER_MM * pixels_per_mm)
    quiet = round(QUIET_MM * pixels_per_mm)
    marker = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, ink
    )
    padded: NDArray[np.uint8] = np.pad(marker, quiet, constant_values=255)
    return padded


def patch_at(origin_m: tuple[float, float], marker_id: int = MARKER_ID) -> PrintedPatch:
    size_m = PATCH_MM / 1000.0
    return ((origin_m[0], origin_m[1], size_m, size_m), printed_marker(marker_id))


def white(size: tuple[int, int]) -> NDArray[np.uint8]:
    return np.full((size[1], size[0]), 255, dtype=np.uint8)


def striped(size: tuple[int, int]) -> NDArray[np.uint8]:
    """What a projector actually does to a marker: paints structure across it.

    The dim stripes stay above the illumination floor, so this is a frame normalization can
    divide out rather than one it must call unreliable.
    """
    image = np.full((size[1], size[0]), 110, dtype=np.uint8)
    for offset in range(4):
        image[:, offset::8] = 255
    return image


def dark(size: tuple[int, int]) -> NDArray[np.uint8]:
    return np.zeros((size[1], size[0]), dtype=np.uint8)


def normalized(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    projector_image: NDArray[np.uint8],
    *,
    printed: Sequence[PrintedPatch] = (),
    hands: Sequence[tuple[float, float, float, float]] = (),
) -> NormalizedFrame:
    camera_frame = virtual.render_camera(projector_image, printed=printed, hands=hands)
    return ProjectorNormalizer(calibration, CAMERA).normalize(camera_frame, projector_image)


def test_marker_positions_are_reported_in_desk_millimetres(virtual, calibration) -> None:
    frame = normalized(virtual, calibration, white(PROJECTOR), printed=[patch_at(PATCH_ORIGIN_M)])
    detections = MarkerDetector(calibration).detect(frame)
    assert len(detections) == 1
    detection = detections[0]
    assert detection.marker_id == MARKER_ID
    error_mm = float(
        np.hypot(
            detection.centre_mm[0] - EXPECTED_CENTRE_MM[0],
            detection.centre_mm[1] - EXPECTED_CENTRE_MM[1],
        )
    )
    assert 0.0 <= error_mm < 3.0, detection.centre_mm
    # A flat marker maps to a square on the desk, so both factors of `confidence` are near
    # one. Bounded above as well: a confidence over 1.0 would mean the formula is not a
    # fraction of anything.
    assert 0.9 < detection.confidence <= 1.0
    # And the corners really are the marker's, not the printed patch's quiet zone.
    xs = [x for x, _ in detection.corners_mm]
    assert MARKER_MM - 3.0 < max(xs) - min(xs) < MARKER_MM + 3.0


def test_detection_runs_on_normalized_imagery(virtual, calibration) -> None:
    """Spec §4.4: what the projector is painting must not change where a marker is."""
    annotations = inspect.get_annotations(MarkerDetector.detect, eval_str=True)
    assert annotations["frame"] is NormalizedFrame

    printed = [patch_at(PATCH_ORIGIN_M)]
    detector = MarkerDetector(calibration)
    centres = []
    for projector_image in (white(PROJECTOR), striped(PROJECTOR)):
        found = detector.detect(normalized(virtual, calibration, projector_image, printed=printed))
        assert [item.marker_id for item in found] == [MARKER_ID], projector_image[0, 0]
        centres.append(found[0].centre_mm)
    # A marker under a projected panel is found at the same place as one on a bare desk.
    assert 0.0 <= abs(centres[0][0] - centres[1][0]) < 1.0
    assert 0.0 <= abs(centres[0][1] - centres[1][1]) < 1.0

    # And the two camera frames really do differ, so that agreement is normalization
    # working rather than two identical inputs.
    raw = [
        virtual.render_camera(image, printed=printed).astype(float)
        for image in (white(PROJECTOR), striped(PROJECTOR))
    ]
    assert float(np.percentile(np.abs(raw[0] - raw[1]), 95)) > 40.0


def test_an_unlit_marker_is_not_claimed(virtual, calibration) -> None:
    """Where the projector paints nothing there is nothing to divide by: unknown, not seen."""
    frame = normalized(virtual, calibration, dark(PROJECTOR), printed=[patch_at(PATCH_ORIGIN_M)])
    assert float(frame.reliable.mean()) < 0.01
    assert MarkerDetector(calibration).detect(frame) == ()


def test_confidence_falls_with_the_fraction_of_the_marker_we_can_trust(
    virtual, calibration
) -> None:
    """Half the marker on pixels normalization called unreliable is half a detection.

    The albedo is untouched, so the marker is still legible and still found — what changed
    is how much of it we are entitled to believe. Asserting the *drop* is what stops
    `confidence` from being a constant that happens to sit inside every bound.
    """
    frame = normalized(virtual, calibration, white(PROJECTOR), printed=[patch_at(PATCH_ORIGIN_M)])
    detector = MarkerDetector(calibration)
    trusted = detector.detect(frame)[0].confidence
    assert 0.9 < trusted <= 1.0

    camera_centre = virtual.truth_camera_to_desk.inverse().apply(
        (PATCH_ORIGIN_M[0] + PATCH_MM / 2000.0, PATCH_ORIGIN_M[1] + PATCH_MM / 2000.0)
    )
    mask = frame.reliable.copy()
    mask[: round(camera_centre[1]), :] = False
    halved = replace(frame, reliable=mask)

    detections = detector.detect(halved)
    assert [item.marker_id for item in detections] == [MARKER_ID]
    assert 0.4 < detections[0].confidence < 0.6
    # And the position is unchanged: reliability is a claim about trust, not about geometry.
    assert 0.0 <= abs(detections[0].centre_mm[0] - EXPECTED_CENTRE_MM[0]) < 3.0


def test_a_stale_calibration_lowers_confidence_until_the_part_is_dropped(
    virtual, calibration, catalogue
) -> None:
    """A flat marker maps to a square only if the desk frame is right.

    Nothing moves in these three renders. The marker is read through three calibrations, and
    the more wrong the calibration the less square the quad — so a badly stale calibration
    stops placing parts instead of placing them somewhere confident and wrong.
    """
    frame = normalized(virtual, calibration, white(PROJECTOR), printed=[patch_at(PATCH_ORIGIN_M)])

    mild = MarkerDetector(calibration_for(virtual, MILD_KEYSTONE_M, calibration_id="mild")).detect(
        frame
    )
    bad = MarkerDetector(calibration_for(virtual, BAD_KEYSTONE_M, calibration_id="bad")).detect(
        frame
    )
    assert [item.marker_id for item in mild] == [MARKER_ID]
    assert [item.marker_id for item in bad] == [MARKER_ID]
    assert 0.6 < mild[0].confidence < 0.9
    assert 0.3 < bad[0].confidence < 0.6

    # Still trusted enough to place, and no longer trusted enough to place.
    assert localise_parts(mild, catalogue).position("stem") is not None
    assert localise_parts(bad, catalogue).reason_for("stem") is UnlocalisedReason.low_confidence


def test_a_hand_over_the_marker_leaves_the_part_unlocalised(virtual, calibration, catalogue) -> None:
    covered = normalized(
        virtual,
        calibration,
        white(PROJECTOR),
        printed=[patch_at(PATCH_ORIGIN_M)],
        hands=[(PATCH_ORIGIN_M[0] - 0.01, PATCH_ORIGIN_M[1] - 0.01, 0.12, 0.12)],
    )
    detections = MarkerDetector(calibration).detect(covered)
    assert detections == ()
    result = localise_parts(detections, catalogue)
    assert result.position("stem") is None
    assert result.reason_for("stem") is UnlocalisedReason.not_detected


def test_a_part_with_no_marker_is_absent_not_zero(catalogue) -> None:
    """A `(0, 0)` default would draw the guidance in the corner and look deliberate."""
    result = localise_parts((), catalogue)
    assert "gasket" not in result.positions_mm
    assert result.position("gasket") is None
    assert result.reason_for("gasket") is UnlocalisedReason.no_marker


def test_unknown_marker_ids_are_ignored(catalogue, caplog: pytest.LogCaptureFixture) -> None:
    stray = MarkerDetection(
        marker_id=STRAY_MARKER_ID, centre_mm=(100.0, 100.0), corners_mm=(), confidence=1.0
    )
    mine = MarkerDetection(
        marker_id=MARKER_ID, centre_mm=(328.0, 278.0), corners_mm=(), confidence=1.0
    )
    with caplog.at_level(logging.DEBUG, logger="spatial.guidance"):
        result = localise_parts((stray, mine), catalogue)
    # The stray tag becomes no part at all, and the catalogued one still lands.
    assert dict(result.positions_mm) == {"stem": (328.0, 278.0)}
    # Ignored, and said so: another bench's tag is not an error, but a marker the desk saw
    # and dropped in silence is the kind of thing that gets debugged from the wrong end.
    ignored = [
        record.getMessage()
        for record in caplog.records
        if "no catalogued part" in record.getMessage()
    ]
    assert len(ignored) == 1
    assert str(STRAY_MARKER_ID) in ignored[0]
    assert f"marker {MARKER_ID} " not in ignored[0]


def test_two_markers_with_the_same_id_yield_no_localisation(
    catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    twins = tuple(
        MarkerDetection(marker_id=MARKER_ID, centre_mm=centre, corners_mm=(), confidence=1.0)
        for centre in ((100.0, 100.0), (400.0, 300.0))
    )
    with caplog.at_level(logging.WARNING, logger="spatial.guidance"):
        result = localise_parts(twins, catalogue)
    assert result.position("stem") is None
    assert result.reason_for("stem") is UnlocalisedReason.ambiguous
    assert "left unlocalised" in caplog.text
    # One of the two would have been placed, so ambiguity is what refused it.
    assert localise_parts(twins[:1], catalogue).position("stem") == (100.0, 100.0)


def test_low_confidence_detections_are_dropped(catalogue) -> None:
    def at(confidence: float) -> tuple[MarkerDetection, ...]:
        return (
            MarkerDetection(
                marker_id=MARKER_ID,
                centre_mm=(328.0, 278.0),
                corners_mm=(),
                confidence=confidence,
            ),
        )

    weak = localise_parts(at(0.4), catalogue, min_confidence=0.6)
    assert weak.position("stem") is None
    assert weak.reason_for("stem") is UnlocalisedReason.low_confidence
    strong = localise_parts(at(0.7), catalogue, min_confidence=0.6)
    assert strong.position("stem") == (328.0, 278.0)
    assert strong.reason_for("stem") is None


def test_only_the_named_parts_are_reported(catalogue) -> None:
    """A step names two parts out of a hundred; the rest are not its business."""
    result = localise_parts((), catalogue, part_ids=("gasket",))
    assert [item.part_id for item in result.unlocalised] == ["gasket"]


def test_an_unknown_dictionary_name_is_refused(calibration) -> None:
    """A detector reading the wrong dictionary finds nothing and looks like an empty desk."""
    for name in ("DICT_9X9_1000", "banana", ""):
        with pytest.raises(UnknownMarkerDictionary):
            MarkerDetector(calibration, dictionary=name)
    assert MarkerDetector(calibration, dictionary="DICT_5X5_100").dictionary_name == "DICT_5X5_100"


def test_detector_never_guesses_from_appearance() -> None:
    """Per-customer visual training is a Stage 6A pilot decision, not a silent default."""
    source = Path(inspect.getfile(MarkerDetector)).read_text(encoding="utf-8")
    for forbidden in (
        "torch",
        "ultralytics",
        "yolo",
        "sklearn",
        "tensorflow",
        "mediapipe",
        "providers",
        "predict(",
        "classify",
        "template",
    ):
        assert forbidden not in source.lower(), forbidden
    assert "cv2.aruco" in source
