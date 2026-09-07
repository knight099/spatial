"""Hands on the MediaPipe Tasks API, behind the same port the legacy adapter satisfies.

Measured on identical frames, this is neither faster nor more accurate than
`providers.vision.hands.MediaPipeHandDetector`: in `VIDEO` mode the two agree to 0.0 px.
What it buys is outputs the legacy graph cannot produce at all — hand-local *metric* world
landmarks, and a canned gesture category from the same inference — and the two defects the
legacy adapter has no way to fix: a handedness label that is wrong whenever the frame is not
mirrored, and a `confidence` field holding that label's score rather than anything about
whether a hand is there.

`RunningMode.VIDEO`, never `LIVE_STREAM`: `LIVE_STREAM` drops frames under load and *which*
frames it drops depends on wall-clock timing, so a replay would not reproduce. `VIDEO` is
synchronous, ordered and replayable, and it is why this object is per camera — see
`apps/spatial_server/vision_runtime.py`.

The mapping is a module-level function taking the result object, so it is testable over
fabricated values with no camera, no bundle and no MediaPipe import at all.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from core.interaction.models import Handedness, HandState
from core.world.models import Vector3
from devices.sensors.base import Observation

# The bundle's landmark order, which is the legacy graph's order too — the same 21 joints in
# the same sequence, so a caller cannot tell the two adapters apart by joint naming.
JOINT_NAMES = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


class _GestureResult(Protocol):
    """`GestureRecognizerResult` as this module reads it, so a test can fabricate one.

    `Any` on the three members rather than nested structural types: mypy's strict flags
    cover `apps.*` and `core.*`, this is a `providers.*` adapter over an untyped
    third-party result, and pinning the element types here would only be a claim about a
    library that does not publish them. The per-hand lists are parallel and MediaPipe
    keeps their lengths matched; `_gesture_of` and `_handedness_of` do not assume it.

    Read-only properties rather than attributes: this module only reads them, and a
    settable protocol member refuses any frozen stand-in — which is what the tests build.
    """

    @property
    def gestures(self) -> Any: ...

    @property
    def handedness(self) -> Any: ...

    @property
    def hand_landmarks(self) -> Any: ...

    @property
    def hand_world_landmarks(self) -> Any: ...


def flip_handedness(handedness: Handedness) -> Handedness:
    """left↔right, and `unknown` unchanged."""
    if handedness is Handedness.left:
        return Handedness.right
    if handedness is Handedness.right:
        return Handedness.left
    return Handedness.unknown


def _handedness_of(result: _GestureResult, index: int) -> tuple[Handedness, float]:
    categories = list(result.handedness)
    if index >= len(categories) or not categories[index]:
        return Handedness.unknown, 0.0
    category = categories[index][0]
    try:
        label = Handedness(str(category.category_name).lower())
    except ValueError:
        # A bundle whose label set we do not recognise. `unknown` is the honest answer, and
        # the score goes with the label it scored — not onto an unrelated one.
        return Handedness.unknown, 0.0
    return label, float(category.score)


def _metric_of(result: _GestureResult, index: int) -> dict[str, Vector3] | None:
    """This hand's shape in hand-local metres, or `None` when the bundle returned none.

    `hand_world_landmarks` is MediaPipe's own name for it: metres, origin at the hand's
    approximate geometric centre, axes aligned to the image. It is a shape and not a
    position, which is why it lands on `HandState.landmarks_metric` and never on
    `landmarks_3d` — see the field comments, and `core/interaction/models.py`.

    `None` rather than an empty dict when the bundle returned nothing for this hand: a caller
    asking "did one camera give me a metric skeleton" must not get a yes with no joints in it.
    """
    worlds = list(result.hand_world_landmarks or [])
    if index >= len(worlds) or not worlds[index]:
        return None
    return {
        name: Vector3(x=float(point.x), y=float(point.y), z=float(point.z))
        for name, point in zip(JOINT_NAMES, worlds[index], strict=False)
    }


def _gesture_of(result: _GestureResult, index: int, threshold: float) -> tuple[str | None, float | None]:
    categories = list(result.gestures)
    if index >= len(categories) or not categories[index]:
        return None, None
    category = categories[index][0]
    score = float(category.score)
    name = str(category.category_name)
    # The bundle's own name for "this hand is doing nothing in particular". Reported as no
    # gesture rather than as a gesture called None, so a caller cannot dispatch on it.
    if name in ("None", "") or score < threshold:
        return None, None
    return name, score


def hand_states_from_result(
    result: _GestureResult,
    *,
    mirrored: bool,
    gesture_threshold: float,
) -> list[HandState]:
    """One `HandState` per detected hand. Pure, and the whole of this adapter's semantics.

    `mirrored` says whether the frame handed to the recogniser was mirrored. MediaPipe
    assigns handedness *assuming it was* and offers no option to say otherwise, so a
    forward- or downward-facing camera that never mirrors gets every label inverted until
    this flips it back.

    `landmarks_metric` carries the hand-local metric skeleton and `landmarks_3d` stays
    `None`: one camera cannot produce a world-frame hand, so `has_3d` is still False here and
    triangulation is the only thing that changes it.

    `detection_confidence` stays `None` on purpose: the result carries no per-hand detection
    or presence score, only suppression below `min_hand_detection_confidence`. Writing the
    handedness score there would be the same defect under a better name.
    """
    hands: list[HandState] = []
    for index, landmarks in enumerate(result.hand_landmarks):
        points = {
            name: (float(point.x), float(point.y))
            for name, point in zip(JOINT_NAMES, landmarks, strict=False)
        }
        handedness, label_score = _handedness_of(result, index)
        metric = _metric_of(result, index)
        gesture, gesture_score = _gesture_of(result, index, gesture_threshold)
        hands.append(
            HandState(
                id=f"hand_{index + 1:03d}",
                landmarks_2d=points,
                landmarks_metric=metric,
                palm_position_2d=points["wrist"],
                handedness=handedness if mirrored else flip_handedness(handedness),
                confidence=label_score,
                gesture_category=gesture,
                gesture_category_score=gesture_score,
            )
        )
    return hands


class MediaPipeGestureHandDetector:
    """The Tasks-API hand provider: landmarks and a canned gesture from one inference.

    One instance per camera, and it holds the last timestamp it was given because `VIDEO`
    mode requires each frame's to be strictly greater. Two cameras' frames through one
    instance is `ValueError: Input timestamp must be monotonically increasing`.
    """

    def __init__(
        self,
        bundle_path: Path,
        *,
        max_hands: int = 2,
        confidence: float = 0.5,
        mirrored: bool = True,
        gesture_threshold: float = 0.5,
    ) -> None:
        self.bundle_path = bundle_path
        self.max_hands = max_hands
        self.confidence = confidence
        self.mirrored = mirrored
        self.gesture_threshold = gesture_threshold
        self._recognizer: Any = None
        self._last_ms = -1
        # Frames whose capture time did not advance a whole millisecond on the previous one,
        # so this adapter nudged the timestamp forward to keep `VIDEO` mode fed. Counted
        # rather than silent: at 30 Hz it should stay at zero, and a rising number means the
        # camera is stamping frames from a clock with worse resolution than the frame rate.
        self.timestamp_nudges = 0

    def _load(self) -> Any:
        if self._recognizer is None:
            # Imported here, not at module scope: this pulls in the whole MediaPipe runtime,
            # and a desk on the legacy backend must not pay for it at import.
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.bundle_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.confidence,
                min_hand_presence_confidence=self.confidence,
                min_tracking_confidence=self.confidence,
            )
            self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)
        return self._recognizer

    def _timestamp_ms(self, observation: Observation) -> int:
        stamp = observation.capture_timestamp or observation.timestamp
        candidate = int(stamp.timestamp() * 1000.0)
        if candidate <= self._last_ms:
            self.timestamp_nudges += 1
            candidate = self._last_ms + 1
        self._last_ms = candidate
        return candidate

    async def detect(self, observation: Observation) -> Sequence[HandState]:
        if observation.rgb is None:
            return []
        return await asyncio.to_thread(
            self._detect_sync, observation.rgb, self._timestamp_ms(observation)
        )

    def _detect_sync(self, frame: Any, timestamp_ms: int) -> list[HandState]:
        import cv2
        import mediapipe as mp

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        result = self._load().recognize_for_video(image, timestamp_ms)
        return hand_states_from_result(
            result, mirrored=self.mirrored, gesture_threshold=self.gesture_threshold
        )


__all__ = [
    "JOINT_NAMES",
    "MediaPipeGestureHandDetector",
    "flip_handedness",
    "hand_states_from_result",
]
