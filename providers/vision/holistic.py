"""Pose, decimated: the operator's body, never at camera rate.

MediaPipe's `HolisticLandmarker` runs pose, face and both hands in one graph. It is
**single-person** by construction — its result fields are flat, with no `num_poses` — which is
the right shape for this desk, because a station has one operator (`core/world/bodies.py` says
why).

Two things this adapter is careful about.

**It is decimated here, not by its caller.** Holistic and the gesture recogniser run 37.6 ms
back to back on the machine this was measured on, against a 33.3 ms perception period, so
running both every cycle does not fit and never will. `every_n_cycles` lives on the provider so
the decision cannot be forgotten at one call site, and a skipped cycle returns `None` rather
than an empty result: "we did not look this cycle" and "nobody is there" are different answers
and only one of them should clear the body from the world.

**It is off by default and its hands are ignored.** Hands come from
`providers.vision.hands_tasks` through one detector per camera, which is what triangulation,
association and the pointer are all built on; a second source of hands from a second graph
would be a rival for the same question. Only the pose landmarks are read here.

`RunningMode.VIDEO`, for the reason every model in this repository runs in `VIDEO`: it is
synchronous, ordered and replayable, and `LIVE_STREAM` drops frames by wall-clock timing.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol

from core.world.bodies import OPERATOR_ID, BodyState
from devices.sensors.base import Observation

# The bundle's pose landmark order — MediaPipe's 33-point pose topology, whose names are the
# ones `core.world.bodies.POSE_WRISTS` reads.
POSE_LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)


class _HolisticResult(Protocol):
    """`HolisticLandmarkerResult` as this module reads it, so a test can fabricate one.

    `Any` for the same reason `providers.vision.hands_tasks._GestureResult` uses it: mypy's
    strict flags cover `apps.*` and `core.*`, this is a `providers.*` adapter over an untyped
    third-party result, and pinning element types would be a claim about a library that
    publishes none.
    """

    @property
    def pose_landmarks(self) -> Any: ...


def body_state_from_result(result: _HolisticResult, *, confidence: float) -> BodyState | None:
    """The operator's pose, or `None` because the graph found no body.

    Pure, so the whole of this adapter's semantics is testable with no camera and no bundle.

    `landmarks_3d` is left `None` and there is nowhere here to write it: one camera's pose has
    an estimated depth, not a world-frame one, and `BodyState.has_3d` means the same thing
    `HandState.has_3d` does. Triangulating the pose across two calibrated cameras is what earns
    it, exactly as for a hand.
    """
    landmarks = list(result.pose_landmarks or [])
    if not landmarks:
        return None
    # Single-person: the result may nest the one person's landmarks in a list of one, which is
    # how the Tasks API spells a flat field, and a bare list is accepted too.
    points = landmarks[0] if landmarks and isinstance(landmarks[0], list) else landmarks
    if not points:
        return None
    return BodyState(
        id=OPERATOR_ID,
        landmarks_2d={
            name: (float(point.x), float(point.y))
            for name, point in zip(POSE_LANDMARK_NAMES, points, strict=False)
        },
        confidence=confidence,
    )


class MediaPipeHolisticProvider:
    """The pose provider: one instance, `VIDEO` mode, every `every_n_cycles` cycles.

    One instance because there is one operator and one primary camera. It holds the last
    timestamp it was given, because `VIDEO` mode requires each frame's to be strictly greater —
    the same statefulness that makes hand detectors one-per-camera.
    """

    def __init__(
        self,
        bundle_path: Path,
        *,
        every_n_cycles: int = 10,
        confidence: float = 0.5,
    ) -> None:
        if every_n_cycles < 1:
            raise ValueError("Holistic decimation must run at least once every cycle")
        self.bundle_path = bundle_path
        self.every_n_cycles = every_n_cycles
        self.confidence = confidence
        self._landmarker: Any = None
        self._last_ms = -1
        #: Cycles offered since this provider was built, and cycles it actually ran. Both
        #: counted: a desk whose pose never updates cannot otherwise be told from a desk
        #: whose operator is out of frame, and the ratio is the decimation, observable.
        self.cycles_offered = 0
        self.cycles_run = 0
        self.timestamp_nudges = 0

    def due(self) -> bool:
        """Whether the *next* offered cycle would run. Does not advance the counter."""
        return self.cycles_offered % self.every_n_cycles == 0

    async def detect(self, observation: Observation) -> BodyState | None:
        """The operator's pose, `None` on a skipped cycle, and `None` when nobody is there.

        The two `None`s are not distinguished here on purpose — a caller must treat both the
        same way, which is to leave the last known body alone. Clearing the body on a cycle
        this provider did not run would make the pose flicker at the decimation rate.
        """
        due = self.due()
        self.cycles_offered += 1
        if not due or observation.rgb is None:
            return None
        self.cycles_run += 1
        return await asyncio.to_thread(
            self._detect_sync, observation.rgb, self._timestamp_ms(observation)
        )

    def _timestamp_ms(self, observation: Observation) -> int:
        stamp = observation.capture_timestamp or observation.timestamp
        candidate = int(stamp.timestamp() * 1000.0)
        if candidate <= self._last_ms:
            self.timestamp_nudges += 1
            candidate = self._last_ms + 1
        self._last_ms = candidate
        return candidate

    def _load(self) -> Any:
        if self._landmarker is None:
            # Imported here, not at module scope: this pulls in the whole MediaPipe runtime,
            # and holistic is off by default, so no desk pays for it at import.
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.HolisticLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.bundle_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                min_pose_detection_confidence=self.confidence,
                min_pose_presence_confidence=self.confidence,
                min_tracking_confidence=self.confidence,
            )
            self._landmarker = mp_vision.HolisticLandmarker.create_from_options(options)
        return self._landmarker

    def _detect_sync(self, frame: Any, timestamp_ms: int) -> BodyState | None:
        import cv2
        import mediapipe as mp

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        result = self._load().detect_for_video(image, timestamp_ms)
        return body_state_from_result(result, confidence=self.confidence)


__all__ = ["POSE_LANDMARK_NAMES", "MediaPipeHolisticProvider", "body_state_from_result"]
