import math
from collections.abc import Mapping

from core.interaction.models import HandState
from core.perception.fusion.triangulation import ImagePointObservation, MultiViewTriangulator
from core.world.models import Vector3


class MultiViewHandTriangulator:
    """Triangulates an already-associated 2D hand skeleton into common-world 3D."""

    def __init__(self, triangulator: MultiViewTriangulator, resolutions: Mapping[str, tuple[int, int]]) -> None:
        self.triangulator = triangulator
        self.resolutions = dict(resolutions)

    def triangulate(self, hands_by_camera: Mapping[str, HandState]) -> HandState:
        if len(hands_by_camera) < 2:
            raise ValueError("Hand triangulation requires at least two calibrated camera views")
        missing = set(hands_by_camera) - self.resolutions.keys()
        if missing:
            raise ValueError(f"Missing camera resolutions for: {sorted(missing)}")
        best = self._best_view(hands_by_camera)
        landmarks = {
            joint: self.triangulate_joint(joint, hands_by_camera)
            for joint in best.landmarks_2d
        }
        wrist = landmarks["wrist"]
        palm = self._mean([landmarks["wrist"], landmarks["index_mcp"], landmarks["middle_mcp"], landmarks["pinky_mcp"]])
        return best.model_copy(
            update={
                "id": f"triangulated_{best.id}",
                "landmarks_3d": landmarks,
                "wrist_position_3d": wrist,
                "palm_position_3d": palm,
            }
        )

    def triangulate_joint(self, joint: str, hands_by_camera: Mapping[str, HandState]) -> Vector3:
        """One joint's world position from every view that has it.

        Public because association needs the same arithmetic to ask whether a candidate
        pairing triangulates to a plausible hand at all, and two ways to turn a normalized
        landmark into a triangulated point would be two things to keep in step.
        """
        observations = [
            ImagePointObservation(camera_id=camera_id, point=self.pixel_of(camera_id, hand, joint))
            for camera_id, hand in hands_by_camera.items()
        ]
        return self.triangulator.triangulate(observations)

    def pixel_of(self, camera_id: str, hand: HandState, joint: str) -> tuple[float, float]:
        """A normalized landmark in this camera's pixels — the one place that multiplies."""
        width, height = self.resolutions[camera_id]
        point = hand.landmarks_2d[joint]
        return point[0] * width, point[1] * height

    def _best_view(self, hands_by_camera: Mapping[str, HandState]) -> HandState:
        """The view whose non-geometric fields the triangulated hand inherits.

        Chosen by how large the hand *appears*, in pixels. It used to be chosen by
        `HandState.confidence`, which is MediaPipe's score for the left/right **label** and
        says nothing about how well this camera saw the hand: a 0.99-confident "Left" from a
        camera looking down the hand's edge won every time, and its handedness and (now) its
        gesture category were the ones that reached the world.

        Pixels rather than normalized units, because two cameras on one desk need not have
        the same resolution, and it is apparent size that decides how much of a hand a model
        had to work with — the ~60-90 px minimum is the framing finding this stage began with.
        """
        return max(
            hands_by_camera.items(), key=lambda item: self._apparent_span_px(*item)
        )[1]

    def _apparent_span_px(self, camera_id: str, hand: HandState) -> float:
        """The diagonal of this hand's bounding box in this camera's pixels."""
        width, height = self.resolutions[camera_id]
        xs = [point[0] * width for point in hand.landmarks_2d.values()]
        ys = [point[1] * height for point in hand.landmarks_2d.values()]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    @staticmethod
    def _mean(points: list[Vector3]) -> Vector3:
        return Vector3(
            x=sum(point.x for point in points) / len(points),
            y=sum(point.y for point in points) / len(points),
            z=sum(point.z for point in points) / len(points),
        )
