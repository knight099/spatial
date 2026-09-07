from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from core.perception.base import PerceptionResult
from core.world.models import WorldObject
from devices.sensors.base import Observation


class Detection2D:
    def __init__(self, label: str, confidence: float, center: tuple[float, float], bounds: tuple[float, float, float, float]) -> None:
        self.label = label
        self.confidence = confidence
        self.center = center
        self.bounds = bounds


class ObjectDetectionProvider(Protocol):
    async def detect(self, observation: Observation) -> Sequence[Detection2D]: ...


@dataclass
class _Track:
    label: str
    center: tuple[float, float]
    bounds: tuple[float, float, float, float]
    missed_frames: int = 0


class BasicRGBPerception:
    """Provider-agnostic 2D perception with bounded one-to-one tracking."""

    def __init__(self, detector: ObjectDetectionProvider, max_missed_frames: int = 8, max_match_distance: float = 0.15) -> None:
        self.detector = detector
        self._tracks: dict[str, _Track] = {}
        self._next_id = 1
        self.max_missed_frames = max_missed_frames
        self.max_match_distance = max_match_distance

    async def process(self, observation: Observation) -> PerceptionResult:
        detections = self._deduplicate(await self.detector.detect(observation))
        objects: list[WorldObject] = []
        available_tracks = set(self._tracks)
        for detection in detections:
            best_id: str | None = None
            best_distance = float("inf")
            best_iou = 0.0
            for object_id in available_tracks:
                track = self._tracks[object_id]
                if track.label != detection.label:
                    continue
                distance = ((track.center[0] - detection.center[0]) ** 2 + (track.center[1] - detection.center[1]) ** 2) ** 0.5
                iou = self._iou(track.bounds, detection.bounds)
                if (iou > best_iou and iou > 0.05) or (iou == best_iou and distance < best_distance):
                    best_id, best_distance = object_id, distance
                    best_iou = iou
            if best_id is None:
                for object_id in available_tracks:
                    track = self._tracks[object_id]
                    if track.label != detection.label:
                        continue
                    distance = ((track.center[0] - detection.center[0]) ** 2 + (track.center[1] - detection.center[1]) ** 2) ** 0.5
                    if distance < best_distance:
                        best_id, best_distance = object_id, distance
            if best_id is not None and best_distance > self.max_match_distance and best_iou <= 0.05:
                best_id = None
            if best_id is None:
                best_id = f"object_{self._next_id:03d}"
                self._next_id += 1
            available_tracks.discard(best_id)
            self._tracks[best_id] = _Track(detection.label, detection.center, detection.bounds)
            objects.append(
                WorldObject(
                    id=best_id,
                    label=detection.label,
                    confidence=detection.confidence,
                    position_2d=detection.center,
                    bounding_box=detection.bounds,
                    updated_at=observation.timestamp,
                    observation_sources=[observation.sensor_id],
                    last_seen=observation.timestamp,
                )
            )
        for object_id in available_tracks:
            self._tracks[object_id].missed_frames += 1
            if self._tracks[object_id].missed_frames > self.max_missed_frames:
                del self._tracks[object_id]
        return PerceptionResult(objects=objects, sensor_id=observation.sensor_id)

    def _deduplicate(self, detections: Sequence[Detection2D]) -> list[Detection2D]:
        """Remove overlapping/near-identical same-class detections before tracking."""
        kept: list[Detection2D] = []
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            duplicate = any(
                existing.label == detection.label
                and (self._iou(existing.bounds, detection.bounds) >= 0.25 or self._distance(existing.center, detection.center) <= (0.18 if detection.label == "person" else 0.08))
                for existing in kept
            )
            if not duplicate:
                kept.append(detection)
        return kept

    @staticmethod
    def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
        return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5

    @staticmethod
    def _iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
        first_x, first_y, first_w, first_h = first
        second_x, second_y, second_w, second_h = second
        left = max(first_x, second_x)
        top = max(first_y, second_y)
        right = min(first_x + first_w, second_x + second_w)
        bottom = min(first_y + first_h, second_y + second_h)
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        union = first_w * first_h + second_w * second_h - intersection
        return intersection / union if union > 0 else 0.0
