"""Stage 5.9 Task 2: the Tasks-API hand adapter, over fabricated results.

No camera, no model bundle and no MediaPipe import: `hand_states_from_result` takes the
result object, so the whole of this adapter's semantics is testable from a handful of
dataclasses. That is why the mapping is a module-level function — the previous adapter's
equivalent logic sits inside `_detect_sync` behind `mp.solutions.hands.Hands`, and was
therefore only ever exercised by pointing a camera at a hand.

Three defects are pinned here:

* **Handedness on an unmirrored frame.** MediaPipe assigns left/right *assuming a mirrored
  image* and has no option to say otherwise, so a downward- or forward-facing camera gets
  every label inverted. `hand_camera_mirrored` says which, and `flip_handedness` acts on it.
* **`confidence` meaning two things.** It holds MediaPipe's score for the handedness
  *label*, and `MultiViewHandTriangulator` was ranking camera views by it — so a
  0.99-confident "Left" from a camera looking down the edge of a hand won over a camera
  seeing the whole thing. `detection_confidence` is the field a real presence score would go
  in, and it stays `None` because neither MediaPipe path produces one.
* **A gesture category with nothing behind it.** The bundle scores every hand against its
  whole label set and names the winner, `"None"` included. Reported as no gesture rather than
  as a gesture called `None`, and suppressed below `gesture_score_threshold`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from apps.spatial_server.vision_runtime import (
    GESTURE_BUNDLE,
    build_hand_detector,
    gesture_bundle_path,
)
from core.config import settings
from core.interaction.hand_triangulation import MultiViewHandTriangulator
from core.interaction.models import Handedness, HandState
from core.perception.fusion.triangulation import MultiViewTriangulator
from devices.sensors.base import Observation
from providers.vision.hands import MediaPipeHandDetector
from providers.vision.hands_tasks import (
    JOINT_NAMES,
    MediaPipeGestureHandDetector,
    flip_handedness,
    hand_states_from_result,
)

EPOCH = datetime(2026, 9, 4, 9, 0, tzinfo=UTC)


@dataclass(frozen=True)
class FakeCategory:
    """A MediaPipe `Category` as this adapter reads it."""

    category_name: str
    score: float


@dataclass(frozen=True)
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FakeResult:
    """A `GestureRecognizerResult` with the three members the adapter touches.

    The per-hand lists are parallel, exactly as MediaPipe returns them: index 0 of
    `handedness` describes the hand at index 0 of `hand_landmarks`.
    """

    hand_landmarks: list[list[FakeLandmark]]
    handedness: list[list[FakeCategory]] = field(default_factory=list)
    gestures: list[list[FakeCategory]] = field(default_factory=list)
    # Empty by default, so every test above says "this bundle returned no metric skeleton"
    # unless it fabricates one. `None` is what the API gives for a hand it had none for.
    hand_world_landmarks: list[list[FakeLandmark]] = field(default_factory=list)


def skeleton(*, offset: float = 0.0, span: float = 0.1) -> list[FakeLandmark]:
    """21 landmarks spread over `span` of the frame, so apparent size is a test input."""
    return [
        FakeLandmark(x=offset + span * index / (len(JOINT_NAMES) - 1), y=offset)
        for index in range(len(JOINT_NAMES))
    ]


def one_hand_result(
    *,
    handedness: str = "Left",
    label_score: float = 0.98,
    gesture: str = "Thumb_Up",
    gesture_score: float = 0.71,
) -> FakeResult:
    return FakeResult(
        hand_landmarks=[skeleton()],
        handedness=[[FakeCategory(handedness, label_score)]],
        gestures=[[FakeCategory(gesture, gesture_score)]],
    )


def test_a_mirrored_frame_keeps_mediapipes_own_label() -> None:
    (hand,) = hand_states_from_result(
        one_hand_result(handedness="Left"), mirrored=True, gesture_threshold=0.5
    )
    assert hand.handedness is Handedness.left
    # Paired with the flip below: the same result, read two ways, gives two answers, so
    # neither test is passing on a constant.
    assert hand.confidence == pytest.approx(0.98)


def test_an_unmirrored_frame_inverts_it() -> None:
    """The defect: a camera that never mirrored called every left hand a right one."""
    (hand,) = hand_states_from_result(
        one_hand_result(handedness="Left"), mirrored=False, gesture_threshold=0.5
    )
    assert hand.handedness is Handedness.right
    # The score belongs to the label, so flipping the label does not change how sure the
    # model was — only which hand it was sure about.
    assert hand.confidence == pytest.approx(0.98)


def test_flipping_leaves_an_unknown_hand_unknown() -> None:
    assert flip_handedness(Handedness.left) is Handedness.right
    assert flip_handedness(Handedness.right) is Handedness.left
    assert flip_handedness(Handedness.unknown) is Handedness.unknown


def test_a_label_from_an_unrecognised_bundle_is_unknown_and_scores_nothing() -> None:
    """`unknown` with a 0.0 score, not `left` with the score of a word we cannot read."""
    (hand,) = hand_states_from_result(
        one_hand_result(handedness="Palmar", label_score=0.99),
        mirrored=True,
        gesture_threshold=0.5,
    )
    assert hand.handedness is Handedness.unknown
    assert hand.confidence == 0.0


def test_no_mediapipe_path_claims_to_know_a_hand_is_there() -> None:
    """`detection_confidence` is `None`, and the handedness score is not copied into it."""
    (hand,) = hand_states_from_result(
        one_hand_result(label_score=0.98), mirrored=True, gesture_threshold=0.5
    )
    assert hand.detection_confidence is None
    assert hand.confidence == pytest.approx(0.98)


def test_a_gesture_over_the_threshold_reaches_the_hand() -> None:
    (hand,) = hand_states_from_result(
        one_hand_result(gesture="Thumb_Up", gesture_score=0.71),
        mirrored=True,
        gesture_threshold=0.5,
    )
    assert hand.gesture_category == "Thumb_Up"
    assert hand.gesture_category_score == pytest.approx(0.71)


def test_a_gesture_under_the_threshold_reaches_nothing() -> None:
    """And the *score* goes with it: a rejected category leaves no number to read."""
    (hand,) = hand_states_from_result(
        one_hand_result(gesture="Thumb_Up", gesture_score=0.49),
        mirrored=True,
        gesture_threshold=0.5,
    )
    assert hand.gesture_category is None
    assert hand.gesture_category_score is None
    # Paired positive: this hand was mapped, so the absence above is suppression and not an
    # empty result.
    assert hand.handedness is Handedness.left


def test_the_bundles_own_none_category_is_not_a_gesture() -> None:
    """Scored 0.93 and still no gesture — `"None"` is what the label set calls idle."""
    (hand,) = hand_states_from_result(
        one_hand_result(gesture="None", gesture_score=0.93),
        mirrored=True,
        gesture_threshold=0.5,
    )
    assert hand.gesture_category is None
    assert hand.gesture_category_score is None


def test_two_hands_keep_their_own_labels_and_gestures() -> None:
    """The lists are parallel; reading index 1's gesture onto index 0 is the easy defect."""
    result = FakeResult(
        hand_landmarks=[skeleton(), skeleton(offset=0.4)],
        handedness=[[FakeCategory("Left", 0.9)], [FakeCategory("Right", 0.8)]],
        gestures=[[FakeCategory("None", 0.9)], [FakeCategory("Open_Palm", 0.77)]],
    )
    first, second = hand_states_from_result(result, mirrored=True, gesture_threshold=0.5)
    assert (first.id, first.handedness, first.gesture_category) == (
        "hand_001",
        Handedness.left,
        None,
    )
    assert (second.id, second.handedness, second.gesture_category) == (
        "hand_002",
        Handedness.right,
        "Open_Palm",
    )
    assert second.gesture_category_score == pytest.approx(0.77)


def test_a_hand_with_no_handedness_or_gesture_entry_still_maps() -> None:
    """MediaPipe keeps the lists matched; this adapter does not depend on it."""
    (hand,) = hand_states_from_result(
        FakeResult(hand_landmarks=[skeleton()]), mirrored=True, gesture_threshold=0.5
    )
    assert hand.handedness is Handedness.unknown
    assert hand.confidence == 0.0
    assert hand.gesture_category is None
    assert set(hand.landmarks_2d) == set(JOINT_NAMES)


def test_no_hands_is_an_empty_list_not_a_hand_with_no_landmarks() -> None:
    assert hand_states_from_result(FakeResult(hand_landmarks=[]), mirrored=True, gesture_threshold=0.5) == []


# --- The `VIDEO`-mode clock this instance keeps. --------------------------------


def observation_at(millisecond: int) -> Observation:
    stamp = datetime(2026, 9, 4, 9, 0, 0, millisecond * 1000, tzinfo=UTC)
    return Observation(sensor_id="camera", timestamp=stamp, capture_timestamp=stamp)


def tasks_detector() -> MediaPipeGestureHandDetector:
    """No bundle is read: nothing here calls `_load`."""
    return MediaPipeGestureHandDetector(Path("models/absent.task"))


def test_advancing_frames_need_no_nudge() -> None:
    """The private `_timestamp_ms` directly, because it *is* the stateful rule.

    Going through `detect` would import MediaPipe and load a bundle to test arithmetic.
    """
    detector = tasks_detector()
    stamps = [detector._timestamp_ms(observation_at(index * 33)) for index in range(4)]
    base = int(datetime(2026, 9, 4, 9, 0, tzinfo=UTC).timestamp() * 1000.0)
    assert stamps == [base, base + 33, base + 66, base + 99]
    assert detector.timestamp_nudges == 0


def test_a_repeated_capture_time_is_nudged_forward_and_counted() -> None:
    """`VIDEO` mode raises on a timestamp that does not advance, so this one must.

    A camera stamping frames from a coarse clock is a real desk, not a broken one — but a
    silent nudge would hide a camera whose clock cannot tell two frames apart at all, so the
    count is what says how often it happened.
    """
    detector = tasks_detector()
    first = detector._timestamp_ms(observation_at(100))
    second = detector._timestamp_ms(observation_at(100))
    third = detector._timestamp_ms(observation_at(99))
    assert (second, third) == (first + 1, first + 2)
    assert detector.timestamp_nudges == 2


def test_a_frame_with_no_capture_time_falls_back_to_the_observation_clock() -> None:
    detector = tasks_detector()
    stamp = detector._timestamp_ms(Observation(sensor_id="camera", timestamp=EPOCH))
    assert stamp == int(EPOCH.timestamp() * 1000.0)


# --- Which backend a desk actually gets. ---------------------------------------


def test_the_tasks_backend_falls_back_to_legacy_when_the_bundle_is_absent() -> None:
    """Asked for gestures, no bundle: hands still work, and the desk says why they do not."""
    previous = settings.hands_backend, settings.models_directory
    settings.hands_backend = "tasks"
    settings.models_directory = Path("/nonexistent-models-directory")
    try:
        assert not gesture_bundle_path().is_file()
        assert isinstance(build_hand_detector(), MediaPipeHandDetector)
    finally:
        settings.hands_backend, settings.models_directory = previous


def test_the_tasks_backend_is_selected_when_the_bundle_is_there(tmp_path: Path) -> None:
    """A file at the path is enough to select it — nothing loads until the first frame."""
    (tmp_path / GESTURE_BUNDLE).write_bytes(b"not a real bundle")
    previous = (
        settings.hands_backend,
        settings.models_directory,
        settings.hand_camera_mirrored,
        settings.gesture_score_threshold,
        settings.hand_max_hands,
    )
    settings.hands_backend = "tasks"
    settings.models_directory = tmp_path
    settings.hand_camera_mirrored = False
    settings.gesture_score_threshold = 0.62
    settings.hand_max_hands = 3
    try:
        detector = build_hand_detector()
        assert isinstance(detector, MediaPipeGestureHandDetector)
        # Every setting reached the instance: a detector built with the defaults would pass an
        # `isinstance` check and mirror the wrong way for a whole shift.
        assert detector.bundle_path == tmp_path / GESTURE_BUNDLE
        assert detector.mirrored is False
        assert detector.gesture_threshold == pytest.approx(0.62)
        assert detector.max_hands == 3
    finally:
        (
            settings.hands_backend,
            settings.models_directory,
            settings.hand_camera_mirrored,
            settings.gesture_score_threshold,
            settings.hand_max_hands,
        ) = previous


def test_the_legacy_backend_is_the_default_on_every_desk_here() -> None:
    assert settings.hands_backend == "legacy"
    assert isinstance(build_hand_detector(), MediaPipeHandDetector)


# --- Which view a triangulated hand inherits from. -----------------------------


def hand_seen_over(width_fraction: float, *, handedness: Handedness, label_score: float, gesture: str) -> HandState:
    points = {
        name: (0.2 + width_fraction * index / (len(JOINT_NAMES) - 1), 0.5)
        for index, name in enumerate(JOINT_NAMES)
    }
    return HandState(
        id="hand_001",
        landmarks_2d=points,
        palm_position_2d=points["wrist"],
        handedness=handedness,
        confidence=label_score,
        gesture_category=gesture,
        gesture_category_score=0.8,
    )


def test_the_triangulated_hand_inherits_from_the_camera_that_saw_it_largest() -> None:
    """The defect: the winning view was the one most sure of a *label*.

    `edge` fills a twentieth of its frame and is 0.99 sure the hand is a left one. `full`
    fills a third of its and is only 0.55 sure. Everything non-geometric on the result — the
    handedness the desk acts on, and now the gesture category — comes from `full`.
    """
    edge = hand_seen_over(0.05, handedness=Handedness.left, label_score=0.99, gesture="Thumb_Up")
    full = hand_seen_over(0.33, handedness=Handedness.right, label_score=0.55, gesture="Open_Palm")
    triangulator = MultiViewHandTriangulator(
        MultiViewTriangulator({}, {}), {"edge": (1280, 720), "full": (1280, 720)}
    )
    best = triangulator._best_view({"edge": edge, "full": full})
    assert best.handedness is Handedness.right
    assert best.gesture_category == "Open_Palm"


def test_apparent_size_is_measured_in_each_cameras_own_pixels() -> None:
    """Two resolutions, the same normalized hand: the wider sensor saw more of it.

    In normalized units the low-resolution view sees *more* hand — half its frame against a
    fifth — and would win. In pixels it saw 320 of them against 768, which is what decides
    how much of a hand a model had to work with.
    """
    wide_fraction = hand_seen_over(0.5, handedness=Handedness.left, label_score=0.5, gesture="None")
    many_pixels = hand_seen_over(0.2, handedness=Handedness.right, label_score=0.5, gesture="None")
    triangulator = MultiViewHandTriangulator(
        MultiViewTriangulator({}, {}), {"small": (640, 360), "large": (3840, 2160)}
    )
    assert triangulator._apparent_span_px("small", wide_fraction) == pytest.approx(0.5 * 640)
    assert triangulator._apparent_span_px("large", many_pixels) == pytest.approx(0.2 * 3840)
    best = triangulator._best_view({"small": wide_fraction, "large": many_pixels})
    assert best is many_pixels
