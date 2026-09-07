import asyncio
from collections.abc import Sequence
from typing import Any

from core.interaction.models import Handedness, HandState
from devices.sensors.base import Observation


class MediaPipeHandDetector:
    """MediaPipe hand landmark provider normalized into Spatial HandState."""

    _joint_names = (
        "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
        "index_mcp", "index_pip", "index_dip", "index_tip",
        "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
        "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
        "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
    )

    def __init__(self, max_num_hands: int = 2, confidence: float = 0.5) -> None:
        self.max_num_hands = max_num_hands
        self.confidence = confidence
        self._hands: Any = None

    def _load(self) -> Any:
        if self._hands is None:
            import mediapipe as mp

            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_num_hands,
                min_detection_confidence=self.confidence,
                min_tracking_confidence=self.confidence,
            )
        return self._hands

    async def detect(self, observation: Observation) -> Sequence[HandState]:
        if observation.rgb is None:
            return []
        return await asyncio.to_thread(self._detect_sync, observation.rgb)

    def _detect_sync(self, frame: Any) -> list[HandState]:
        import cv2

        result = self._load().process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands: list[HandState] = []
        for index, landmarks in enumerate(result.multi_hand_landmarks or []):
            points = {name: (float(point.x), float(point.y)) for name, point in zip(self._joint_names, landmarks.landmark)}
            handedness = Handedness.unknown
            confidence = 0.0
            if result.multi_handedness and index < len(result.multi_handedness):
                classification = result.multi_handedness[index].classification[0]
                handedness = Handedness(classification.label.lower())
                confidence = float(classification.score)
            palm = points["wrist"]
            hands.append(HandState(id=f"hand_{index + 1:03d}", landmarks_2d=points, palm_position_2d=palm, handedness=handedness, confidence=confidence))
        return hands
