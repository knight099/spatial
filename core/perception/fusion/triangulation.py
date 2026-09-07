from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from core.calibration.models import CameraExtrinsics, CameraIntrinsics
from core.world.models import Vector3


class ImagePointObservation(BaseModel):
    """A pixel coordinate observed by a camera with known world extrinsics."""

    camera_id: str
    point: tuple[float, float]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CameraPixelProjector:
    """One camera's `project_to_pixel`, with the camera id already bound.

    Exists so a consumer that only ever asks about a single camera — the planar pointer asks
    about the primary one — takes a one-argument port instead of a triangulator and a camera
    id it would have to keep matched. Satisfies `core.interaction.planar.WorldPixelProjector`.
    """

    def __init__(self, triangulator: "MultiViewTriangulator", camera_id: str) -> None:
        self.triangulator = triangulator
        self.camera_id = camera_id

    def project_to_pixel(self, point: Vector3) -> tuple[float, float]:
        return self.triangulator.project_to_pixel(self.camera_id, point)


class MultiViewTriangulator:
    """Triangulates common image points using calibrated RGB cameras only."""

    def __init__(
        self,
        intrinsics: Mapping[str, CameraIntrinsics],
        extrinsics: Mapping[str, CameraExtrinsics],
    ) -> None:
        self.intrinsics = dict(intrinsics)
        self.extrinsics = dict(extrinsics)

    def triangulate(self, observations: list[ImagePointObservation]) -> Vector3:
        views = self._validated_views(observations)
        system = np.vstack(
            [
                row
                for observation in views
                for row in self._triangulation_rows(observation)
            ]
        )
        _, _, right_vectors = np.linalg.svd(system)
        homogeneous = right_vectors[-1]
        if abs(homogeneous[3]) < 1e-12:
            raise ValueError("Triangulation produced a point at infinity")
        point = homogeneous[:3] / homogeneous[3]
        if not np.isfinite(point).all():
            raise ValueError("Triangulation produced a non-finite world point")
        return Vector3(x=float(point[0]), y=float(point[1]), z=float(point[2]))

    def project_to_pixel(self, camera_id: str, point: Vector3) -> tuple[float, float]:
        """Where a world point lands in one camera's image, in pixels.

        The inverse direction of `triangulate`, through the *same* projection matrix, which
        is why it lives here rather than beside either caller: two ways to build `K @ [R|t]`
        that agree with each other can both be wrong about the same camera.

        Two callers, both of which need it to be exact rather than approximate. The pointer
        reprojects a triangulated fingertip into the primary camera so the desk homography
        can place it, and association measures how far a candidate pairing's triangulated
        wrist lands from the pixels it was triangulated from.

        A point behind the camera, or on its focal plane, has no image: that is a
        `ValueError` and never a coordinate, because a negative depth divides through to a
        pixel inside the frame and looks like a hand in the wrong place.
        """
        if camera_id not in self.intrinsics:
            raise ValueError(f"Missing camera intrinsics for: {camera_id}")
        if camera_id not in self.extrinsics:
            raise ValueError(f"Missing camera extrinsics for: {camera_id}")
        projection = self._projection_matrix(camera_id)
        homogeneous = projection @ np.array([point.x, point.y, point.z, 1.0], dtype=float)
        depth = float(homogeneous[2])
        if depth <= 1e-9:
            raise ValueError("World point is not in front of the camera")
        pixel = homogeneous[:2] / depth
        if not np.isfinite(pixel).all():
            raise ValueError("Projection produced a non-finite pixel")
        return float(pixel[0]), float(pixel[1])

    def _validated_views(self, observations: list[ImagePointObservation]) -> list[ImagePointObservation]:
        views = sorted(observations, key=lambda item: item.camera_id)
        camera_ids = {item.camera_id for item in views}
        if len(camera_ids) < 2:
            raise ValueError("Triangulation requires observations from at least two distinct cameras")
        missing = camera_ids - self.intrinsics.keys()
        if missing:
            raise ValueError(f"Missing camera intrinsics for: {sorted(missing)}")
        missing = camera_ids - self.extrinsics.keys()
        if missing:
            raise ValueError(f"Missing camera extrinsics for: {sorted(missing)}")
        world_frames = {self.extrinsics[camera_id].world_frame for camera_id in camera_ids}
        if len(world_frames) != 1:
            raise ValueError("Triangulation cameras must share one world frame")
        return views

    def _triangulation_rows(self, observation: ImagePointObservation) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        projection = self._projection_matrix(observation.camera_id)
        x, y = observation.point
        return x * projection[2] - projection[0], y * projection[2] - projection[1]

    def _projection_matrix(self, camera_id: str) -> NDArray[np.float64]:
        intrinsic = np.asarray(self.intrinsics[camera_id].matrix, dtype=float)
        world_to_camera = self.extrinsics[camera_id].world_to_camera().matrix[:3, :]
        return intrinsic @ world_to_camera
