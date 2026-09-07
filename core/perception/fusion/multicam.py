from collections import defaultdict
from datetime import UTC, datetime, timedelta
from math import sqrt

from core.interaction.models import Handedness, HandState
from core.perception.base import PerceptionResult
from core.world.models import Vector3, WorldObject
from devices.sensors.base import Observation


class MultiCameraSynchronizer:
    """Groups observations whose capture times fall within a bounded skew window."""

    def __init__(self, max_skew_ms: float = 50.0, time_offsets_ms: dict[str, float] | None = None) -> None:
        if max_skew_ms <= 0:
            raise ValueError("max_skew_ms must be positive")
        self.max_skew_ms = max_skew_ms
        self.time_offsets_ms = dict(time_offsets_ms or {})

    def group(self, observations: list[Observation]) -> list[list[Observation]]:
        ordered = sorted(observations, key=self.adjusted_timestamp)
        groups: list[list[Observation]] = []
        for observation in ordered:
            if not groups or self.skew_ms(groups[-1][0], observation) > self.max_skew_ms:
                groups.append([observation])
            else:
                groups[-1].append(observation)
        return groups

    def adjusted_timestamp(self, observation: Observation) -> datetime:
        timestamp = observation.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        return timestamp + timedelta(milliseconds=self.time_offsets_ms.get(observation.sensor_id, 0.0))

    def skew_ms(self, first: Observation, second: Observation) -> float:
        return self._skew_ms(self.adjusted_timestamp(first), self.adjusted_timestamp(second))

    @staticmethod
    def _skew_ms(first: datetime, second: datetime) -> float:
        return abs((second - first).total_seconds() * 1000)


class MultiCameraObjectFusion:
    """Associates synchronized camera candidates into bounded stable world IDs."""

    def __init__(self, max_world_distance_m: float = 0.35) -> None:
        if max_world_distance_m <= 0:
            raise ValueError("max_world_distance_m must be positive")
        self.max_world_distance_m = max_world_distance_m
        self._tracks: dict[str, WorldObject] = {}
        self._source_tracks: dict[tuple[str, str], str] = {}
        self._next_id = 1

    def fuse(self, results: list[PerceptionResult]) -> PerceptionResult:
        candidates = [item for result in results for item in result.objects]
        by_label: dict[str, list[WorldObject]] = defaultdict(list)
        for candidate in candidates:
            by_label[candidate.label].append(candidate)
        fused = [
            self._fuse_cluster(label, cluster)
            for label, items in sorted(by_label.items())
            for cluster in self._clusters(items)
        ]
        return PerceptionResult(objects=fused, sensor_id="multi-camera-fusion")

    def _clusters(self, candidates: list[WorldObject]) -> list[list[WorldObject]]:
        """Merge only candidates with common-world positions close enough to associate."""
        clusters: list[list[WorldObject]] = []
        for candidate in sorted(candidates, key=self._candidate_sort_key):
            if candidate.position_3d is None:
                clusters.append([candidate])
                continue
            cluster = next((item for item in clusters if self._can_join_cluster(item, candidate)), None)
            if cluster is None:
                clusters.append([candidate])
            else:
                cluster.append(candidate)
        return clusters

    def _fuse_cluster(self, label: str, candidates: list[WorldObject]) -> WorldObject:
        existing = self._matching_track(label, candidates)
        object_id = existing.id if existing is not None else self._new_id()
        best = max(candidates, key=lambda item: item.confidence)
        confidence = 1.0
        for candidate in candidates:
            confidence *= 1 - candidate.confidence
        position_3d = self._mean_position_3d(candidates)
        sources = sorted({source for candidate in candidates for source in candidate.observation_sources})
        fused = best.model_copy(
            update={
                "id": object_id,
                "confidence": 1 - confidence,
                "position_3d": position_3d,
                "observation_sources": sources,
            }
        )
        self._tracks[object_id] = fused
        for candidate in candidates:
            for source_key in self._source_keys(candidate):
                self._source_tracks[source_key] = object_id
        return fused

    def _can_join_cluster(self, cluster: list[WorldObject], candidate: WorldObject) -> bool:
        position = self._mean_position_3d(cluster)
        candidate_position = candidate.position_3d
        return position is not None and candidate_position is not None and self._distance(position, candidate_position) <= self.max_world_distance_m

    def _matching_track(self, label: str, candidates: list[WorldObject]) -> WorldObject | None:
        position = self._mean_position_3d(candidates)
        if position is None:
            return self._matching_source_track(label, candidates[0])
        matching_tracks = [
            (track, track.position_3d)
            for track in self._tracks.values()
            if track.label == label
            and track.position_3d is not None
            and self._distance(track.position_3d, position) <= self.max_world_distance_m
        ]
        match = min(matching_tracks, key=lambda item: self._distance(item[1], position), default=None)
        return None if match is None else match[0]

    def _matching_source_track(self, label: str, candidate: WorldObject) -> WorldObject | None:
        for source_key in self._source_keys(candidate):
            track_id = self._source_tracks.get(source_key)
            track = None if track_id is None else self._tracks.get(track_id)
            if track is not None and track.label == label:
                return track
        return None

    @staticmethod
    def _source_keys(candidate: WorldObject) -> list[tuple[str, str]]:
        sources = candidate.observation_sources or [""]
        return [(source, candidate.id) for source in sources]

    @staticmethod
    def _candidate_sort_key(candidate: WorldObject) -> tuple[float, float, float, str, str]:
        position = candidate.position_3d
        return (
            float("inf") if position is None else position.x,
            float("inf") if position is None else position.y,
            float("inf") if position is None else position.z,
            ",".join(sorted(candidate.observation_sources)),
            candidate.id,
        )

    def _new_id(self) -> str:
        object_id = f"fused_{self._next_id:03d}"
        self._next_id += 1
        return object_id

    @staticmethod
    def _mean_position_3d(candidates: list[WorldObject]) -> Vector3 | None:
        points = [item.position_3d for item in candidates if item.position_3d is not None]
        if not points:
            return None
        return Vector3(
            x=sum(point.x for point in points) / len(points),
            y=sum(point.y for point in points) / len(points),
            z=sum(point.z for point in points) / len(points),
        )

    @staticmethod
    def _distance(first: Vector3, second: Vector3) -> float:
        return sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)


class MultiCameraHandFusion:
    """Fuses only common-world 3D hand candidates; 2D-only hands stay per-camera."""

    def __init__(self, max_wrist_distance_m: float = 0.20) -> None:
        if max_wrist_distance_m <= 0:
            raise ValueError("max_wrist_distance_m must be positive")
        self.max_wrist_distance_m = max_wrist_distance_m
        self._tracks: dict[str, HandState] = {}
        self._next_id = 1

    def fuse(self, candidates: list[HandState]) -> list[HandState]:
        eligible = [hand for hand in candidates if hand.wrist_position_3d is not None and hand.landmarks_3d is not None]
        groups: list[list[HandState]] = []
        for hand in sorted(eligible, key=lambda item: item.id):
            group = next((item for item in groups if self._matches(item[0], hand)), None)
            if group is None:
                groups.append([hand])
            else:
                group.append(hand)
        return [self._fuse_group(group) for group in groups]

    def _matches(self, first: HandState, second: HandState) -> bool:
        if first.handedness != Handedness.unknown and second.handedness != Handedness.unknown and first.handedness != second.handedness:
            return False
        return self._distance(first.wrist_position_3d, second.wrist_position_3d) <= self.max_wrist_distance_m

    def _fuse_group(self, group: list[HandState]) -> HandState:
        best = max(group, key=lambda item: item.confidence)
        wrist = self._mean_vector([item.wrist_position_3d for item in group])
        existing = self._matching_track(best.handedness, wrist)
        hand_id = existing.id if existing is not None else self._new_id()
        fused = best.model_copy(
            update={
                "id": hand_id,
                "confidence": sum(item.confidence for item in group) / len(group),
                "wrist_position_3d": wrist,
                "palm_position_3d": self._mean_vector([item.palm_position_3d for item in group]),
                "landmarks_3d": self._mean_landmarks(group),
            }
        )
        self._tracks[hand_id] = fused
        return fused

    def _matching_track(self, handedness: Handedness, wrist: Vector3 | None) -> HandState | None:
        if wrist is None:
            return None
        matches = [
            track
            for track in self._tracks.values()
            if track.wrist_position_3d is not None
            and (handedness == Handedness.unknown or track.handedness in (Handedness.unknown, handedness))
            and self._distance(track.wrist_position_3d, wrist) <= self.max_wrist_distance_m
        ]
        return min(matches, key=lambda track: self._distance(track.wrist_position_3d, wrist), default=None)

    def _new_id(self) -> str:
        hand_id = f"fused_hand_{self._next_id:03d}"
        self._next_id += 1
        return hand_id

    @staticmethod
    def _mean_vector(points: list[Vector3 | None]) -> Vector3 | None:
        available = [point for point in points if point is not None]
        if not available:
            return None
        return Vector3(
            x=sum(point.x for point in available) / len(available),
            y=sum(point.y for point in available) / len(available),
            z=sum(point.z for point in available) / len(available),
        )

    @classmethod
    def _mean_landmarks(cls, hands: list[HandState]) -> dict[str, Vector3]:
        landmark_names = hands[0].landmarks_3d.keys() if hands[0].landmarks_3d is not None else ()
        landmarks: dict[str, Vector3] = {}
        for landmark in landmark_names:
            average = cls._mean_vector([hand.landmarks_3d[landmark] for hand in hands if hand.landmarks_3d is not None])
            if average is not None:
                landmarks[landmark] = average
        return landmarks

    @staticmethod
    def _distance(first: Vector3 | None, second: Vector3 | None) -> float:
        if first is None or second is None:
            return float("inf")
        return sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)


class MultiCameraFusionDiagnostics:
    def __init__(self, max_skew_ms: float) -> None:
        self.max_skew_ms = max_skew_ms
        self.last_skew_ms = 0.0
        self.fused_groups = 0
        self.degraded_groups = 0
        self.rejected_observations = 0

    def snapshot(self) -> dict[str, float | int]:
        return {
            "max_skew_ms": self.max_skew_ms,
            "last_skew_ms": self.last_skew_ms,
            "fused_groups": self.fused_groups,
            "degraded_groups": self.degraded_groups,
            "rejected_observations": self.rejected_observations,
        }
