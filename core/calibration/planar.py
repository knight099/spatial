from collections.abc import Sequence
from datetime import datetime

from core.calibration.models import CameraIntrinsics, PlanarCalibration
from core.geometry.homography import PlanarHomography, Point2D


class PlanarCalibrationService:
    """Creates the camera-pixel → desk → projector-pixel calibration chain."""

    def create(
        self,
        calibration_id: str,
        camera_id: str,
        desk_id: str,
        projector_id: str,
        camera_points: Sequence[Point2D],
        desk_points: Sequence[Point2D],
        projector_points: Sequence[Point2D],
        intrinsics: CameraIntrinsics | None = None,
        created_at: datetime | None = None,
    ) -> PlanarCalibration:
        camera_to_desk = PlanarHomography.from_correspondences(
            camera_points,
            desk_points,
            "CAMERA_PIXEL",
            f"DESK:{desk_id}",
            inlier_threshold=0.01,
        )
        desk_to_projector = PlanarHomography.from_correspondences(
            desk_points,
            projector_points,
            f"DESK:{desk_id}",
            "PROJECTOR_PIXEL",
            inlier_threshold=3.0,
        )
        calibration = PlanarCalibration(
            id=calibration_id,
            camera_id=camera_id,
            desk_id=desk_id,
            projector_id=projector_id,
            camera_to_desk_matrix=camera_to_desk.as_list(),
            desk_to_projector_matrix=desk_to_projector.as_list(),
            camera_to_desk_error=camera_to_desk.reprojection_error(
                camera_points,
                desk_points,
                inliers_only=True,
            ),
            desk_to_projector_error_px=desk_to_projector.reprojection_error(
                desk_points,
                projector_points,
                inliers_only=True,
            ),
            camera_to_desk_inlier_count=camera_to_desk.inlier_count or len(camera_points),
            desk_to_projector_inlier_count=desk_to_projector.inlier_count or len(desk_points),
            intrinsics=intrinsics,
            metadata={"desk_bounds_m": self._desk_bounds(desk_points)},
        )
        return calibration if created_at is None else calibration.model_copy(update={"created_at": created_at})

    @staticmethod
    def _desk_bounds(points: Sequence[Point2D]) -> dict[str, float]:
        return {
            "min_x": float(min(point[0] for point in points)),
            "min_y": float(min(point[1] for point in points)),
            "max_x": float(max(point[0] for point in points)),
            "max_y": float(max(point[1] for point in points)),
        }
