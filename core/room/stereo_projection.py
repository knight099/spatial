from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from core.calibration.models import CameraIntrinsics
from core.geometry.transforms import Transform
from core.room.point_cloud import RoomPointCloudFrame
from core.world.models import Vector3


class StereoDisparityFrame(BaseModel):
    """Bounded rectified left-image disparity samples from a calibrated stereo pair."""

    left_sensor_id: str = Field(min_length=1, max_length=96)
    right_sensor_id: str = Field(min_length=1, max_length=96)
    frame_id: str = Field(min_length=1, max_length=96)
    disparity_px: list[list[float]]
    sample_stride_px: int = Field(default=1, ge=1, le=64)
    rectified: bool = False
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("disparity_px")
    @classmethod
    def disparity_grid_must_be_bounded_and_rectangular(
        cls,
        disparity_px: list[list[float]],
    ) -> list[list[float]]:
        if not disparity_px or not disparity_px[0]:
            raise ValueError("Stereo disparity frame must contain at least one pixel")
        height = len(disparity_px)
        width = len(disparity_px[0])
        if height > 1_080 or width > 1_920 or height * width > 500_000:
            raise ValueError("Stereo disparity frame exceeds the safe pixel limit")
        if any(len(row) != width for row in disparity_px):
            raise ValueError("Stereo disparity frame rows must have a consistent width")
        if not np.isfinite(np.asarray(disparity_px, dtype=float)).all():
            raise ValueError("Stereo disparity values must be finite")
        return disparity_px

    @model_validator(mode="after")
    def stereo_sensors_must_be_distinct(self) -> "StereoDisparityFrame":
        if self.left_sensor_id == self.right_sensor_id:
            raise ValueError("Stereo disparity requires distinct left and right sensors")
        return self

    @property
    def image_size(self) -> tuple[int, int]:
        return (len(self.disparity_px[0]), len(self.disparity_px))


class StereoProjectionDiagnostics(BaseModel):
    rectified: bool
    baseline_m: float
    input_pixel_count: int
    sampled_pixel_count: int
    accepted_point_count: int
    non_positive_disparity_count: int
    below_min_depth_count: int
    above_max_depth_count: int


class StereoProjectionResult(BaseModel):
    point_cloud: RoomPointCloudFrame
    diagnostics: StereoProjectionDiagnostics


class StereoDisparityProjector:
    """Projects rectified stereo disparity into bounded WORLD point clouds."""

    def __init__(
        self,
        min_depth_m: float = 0.05,
        max_depth_m: float = 20.0,
        max_points: int = 50_000,
        alignment_tolerance: float = 1e-3,
    ) -> None:
        if min_depth_m <= 0 or max_depth_m <= min_depth_m or max_points <= 0 or alignment_tolerance <= 0:
            raise ValueError("Stereo projection limits are invalid")
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.max_points = max_points
        self.alignment_tolerance = alignment_tolerance

    def project(
        self,
        frame: StereoDisparityFrame,
        left_intrinsics: CameraIntrinsics,
        right_intrinsics: CameraIntrinsics,
        left_camera_to_world: Transform,
        right_camera_to_world: Transform,
    ) -> RoomPointCloudFrame:
        return self.project_with_diagnostics(
            frame,
            left_intrinsics,
            right_intrinsics,
            left_camera_to_world,
            right_camera_to_world,
        ).point_cloud

    def project_with_diagnostics(
        self,
        frame: StereoDisparityFrame,
        left_intrinsics: CameraIntrinsics,
        right_intrinsics: CameraIntrinsics,
        left_camera_to_world: Transform,
        right_camera_to_world: Transform,
    ) -> StereoProjectionResult:
        self._validate_calibration(
            frame,
            left_intrinsics,
            right_intrinsics,
            left_camera_to_world,
            right_camera_to_world,
        )
        left_matrix = np.asarray(left_intrinsics.matrix, dtype=float)
        focal_x, focal_y = float(left_matrix[0, 0]), float(left_matrix[1, 1])
        principal_x, principal_y = float(left_matrix[0, 2]), float(left_matrix[1, 2])
        if focal_x <= 0 or focal_y <= 0:
            raise ValueError("Stereo camera focal lengths must be positive")
        baseline_m = self._rectified_baseline_m(left_camera_to_world, right_camera_to_world)
        points: list[Vector3] = []
        sampled_pixel_count = 0
        non_positive_disparity_count = 0
        below_min_depth_count = 0
        above_max_depth_count = 0
        for row, values in enumerate(frame.disparity_px[:: frame.sample_stride_px]):
            pixel_y = row * frame.sample_stride_px
            for column, disparity in enumerate(values[:: frame.sample_stride_px]):
                sampled_pixel_count += 1
                if disparity <= 0:
                    non_positive_disparity_count += 1
                    continue
                depth = focal_x * baseline_m / disparity
                if depth < self.min_depth_m:
                    below_min_depth_count += 1
                    continue
                if depth > self.max_depth_m:
                    above_max_depth_count += 1
                    continue
                pixel_x = column * frame.sample_stride_px
                camera_point = np.asarray(
                    [
                        (pixel_x - principal_x) * depth / focal_x,
                        (pixel_y - principal_y) * depth / focal_y,
                        depth,
                    ],
                    dtype=float,
                )
                world_point = left_camera_to_world.apply(camera_point)
                points.append(
                    Vector3(
                        x=float(world_point[0]),
                        y=float(world_point[1]),
                        z=float(world_point[2]),
                    )
                )
                if len(points) > self.max_points:
                    raise ValueError("Stereo disparity frame exceeds the maximum projected point limit")
        if not points:
            raise ValueError("Stereo disparity frame contains no samples within the accepted range")
        return StereoProjectionResult(
            point_cloud=RoomPointCloudFrame(
                sensor_id=frame.left_sensor_id,
                frame_id=frame.frame_id,
                coordinate_frame="WORLD",
                source_coordinate_frame=f"CAMERA:{frame.left_sensor_id}",
                captured_at=frame.captured_at,
                points=points,
            ),
            diagnostics=StereoProjectionDiagnostics(
                rectified=frame.rectified,
                baseline_m=baseline_m,
                input_pixel_count=frame.image_size[0] * frame.image_size[1],
                sampled_pixel_count=sampled_pixel_count,
                accepted_point_count=len(points),
                non_positive_disparity_count=non_positive_disparity_count,
                below_min_depth_count=below_min_depth_count,
                above_max_depth_count=above_max_depth_count,
            ),
        )

    def _validate_calibration(
        self,
        frame: StereoDisparityFrame,
        left_intrinsics: CameraIntrinsics,
        right_intrinsics: CameraIntrinsics,
        left_camera_to_world: Transform,
        right_camera_to_world: Transform,
    ) -> None:
        if not frame.rectified:
            raise ValueError("Stereo disparity frame must be rectified")
        if left_intrinsics.camera_id != frame.left_sensor_id or right_intrinsics.camera_id != frame.right_sensor_id:
            raise ValueError("Stereo disparity sensor IDs must match camera intrinsics")
        if left_intrinsics.image_size != frame.image_size or right_intrinsics.image_size != frame.image_size:
            raise ValueError("Stereo disparity frame size must match both camera intrinsics")
        coefficients = left_intrinsics.distortion_coefficients + right_intrinsics.distortion_coefficients
        if any(abs(value) > 1e-12 for value in coefficients):
            raise ValueError("Stereo projection requires rectified intrinsics with zero distortion coefficients")
        expected_left_frame = f"CAMERA:{frame.left_sensor_id}"
        expected_right_frame = f"CAMERA:{frame.right_sensor_id}"
        if left_camera_to_world.source != expected_left_frame or left_camera_to_world.target != "WORLD":
            raise ValueError("Stereo projection requires a left CAMERA-to-WORLD transform")
        if right_camera_to_world.source != expected_right_frame or right_camera_to_world.target != "WORLD":
            raise ValueError("Stereo projection requires a right CAMERA-to-WORLD transform")
        self._rectified_baseline_m(left_camera_to_world, right_camera_to_world)

    def _rectified_baseline_m(
        self,
        left_camera_to_world: Transform,
        right_camera_to_world: Transform,
    ) -> float:
        left_rotation = left_camera_to_world.matrix[:3, :3]
        right_rotation = right_camera_to_world.matrix[:3, :3]
        if not np.allclose(left_rotation, right_rotation, atol=self.alignment_tolerance):
            raise ValueError("Stereo cameras must have aligned rectified orientations")
        world_translation = right_camera_to_world.matrix[:3, 3] - left_camera_to_world.matrix[:3, 3]
        left_camera_translation = left_rotation.T @ world_translation
        baseline_m = abs(float(left_camera_translation[0]))
        lateral_error_m = float(np.linalg.norm(left_camera_translation[1:]))
        if baseline_m <= 1e-9:
            raise ValueError("Stereo cameras require a non-zero horizontal baseline")
        if lateral_error_m > baseline_m * self.alignment_tolerance:
            raise ValueError("Stereo cameras must have a horizontal rectified baseline")
        return baseline_m
