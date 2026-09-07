from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, Field, field_validator

from core.calibration.models import CameraIntrinsics
from core.geometry.transforms import Transform
from core.room.point_cloud import RoomPointCloudFrame
from core.world.models import Vector3


class DepthFrame(BaseModel):
    """Bounded metric depth samples in the calibrated camera pixel grid."""

    sensor_id: str = Field(min_length=1, max_length=96)
    frame_id: str = Field(min_length=1, max_length=96)
    depth_m: list[list[float]]
    sample_stride_px: int = Field(default=1, ge=1, le=64)
    rectified: bool = False
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("depth_m")
    @classmethod
    def depth_grid_must_be_bounded_and_rectangular(
        cls,
        depth_m: list[list[float]],
    ) -> list[list[float]]:
        if not depth_m or not depth_m[0]:
            raise ValueError("Depth frame must contain at least one pixel")
        height = len(depth_m)
        width = len(depth_m[0])
        if height > 1_080 or width > 1_920 or height * width > 500_000:
            raise ValueError("Depth frame exceeds the safe pixel limit")
        if any(len(row) != width for row in depth_m):
            raise ValueError("Depth frame rows must have a consistent width")
        values = np.asarray(depth_m, dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Depth values must be finite and non-negative")
        return depth_m

    @property
    def image_size(self) -> tuple[int, int]:
        return (len(self.depth_m[0]), len(self.depth_m))


class DepthProjectionDiagnostics(BaseModel):
    rectified: bool
    input_pixel_count: int
    sampled_pixel_count: int
    accepted_point_count: int
    below_min_depth_count: int
    above_max_depth_count: int


class DepthProjectionResult(BaseModel):
    point_cloud: RoomPointCloudFrame
    diagnostics: DepthProjectionDiagnostics


class DepthFrameProjector:
    """Projects calibrated metric depth samples into bounded WORLD point clouds."""

    def __init__(
        self,
        min_depth_m: float = 0.05,
        max_depth_m: float = 20.0,
        max_points: int = 50_000,
    ) -> None:
        if min_depth_m <= 0 or max_depth_m <= min_depth_m or max_points <= 0:
            raise ValueError("Depth projection limits are invalid")
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.max_points = max_points

    def project(
        self,
        frame: DepthFrame,
        intrinsics: CameraIntrinsics,
        camera_to_world: Transform,
    ) -> RoomPointCloudFrame:
        return self.project_with_diagnostics(frame, intrinsics, camera_to_world).point_cloud

    def project_with_diagnostics(
        self,
        frame: DepthFrame,
        intrinsics: CameraIntrinsics,
        camera_to_world: Transform,
    ) -> DepthProjectionResult:
        if intrinsics.camera_id != frame.sensor_id:
            raise ValueError("Depth frame sensor ID must match camera intrinsics")
        if intrinsics.image_size != frame.image_size:
            raise ValueError("Depth frame size must match camera intrinsics")
        if any(abs(value) > 1e-12 for value in intrinsics.distortion_coefficients) and not frame.rectified:
            raise ValueError("Depth frame must be rectified when camera distortion is non-zero")
        expected_camera_frame = f"CAMERA:{frame.sensor_id}"
        if camera_to_world.source != expected_camera_frame or camera_to_world.target != "WORLD":
            raise ValueError("Depth projection requires a CAMERA-to-WORLD transform")
        matrix = np.asarray(intrinsics.matrix, dtype=float)
        focal_x, focal_y = float(matrix[0, 0]), float(matrix[1, 1])
        principal_x, principal_y = float(matrix[0, 2]), float(matrix[1, 2])
        if focal_x <= 0 or focal_y <= 0:
            raise ValueError("Camera focal lengths must be positive")
        points: list[Vector3] = []
        sampled_pixel_count = 0
        below_min_depth_count = 0
        above_max_depth_count = 0
        for row, values in enumerate(frame.depth_m[:: frame.sample_stride_px]):
            pixel_y = row * frame.sample_stride_px
            for column, depth in enumerate(values[:: frame.sample_stride_px]):
                sampled_pixel_count += 1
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
                world_point = camera_to_world.apply(camera_point)
                points.append(
                    Vector3(
                        x=float(world_point[0]),
                        y=float(world_point[1]),
                        z=float(world_point[2]),
                    )
                )
                if len(points) > self.max_points:
                    raise ValueError("Depth frame exceeds the maximum projected point limit")
        if not points:
            raise ValueError("Depth frame contains no samples within the accepted range")
        return DepthProjectionResult(
            point_cloud=RoomPointCloudFrame(
                sensor_id=frame.sensor_id,
                frame_id=frame.frame_id,
                coordinate_frame="WORLD",
                source_coordinate_frame=expected_camera_frame,
                captured_at=frame.captured_at,
                points=points,
            ),
            diagnostics=DepthProjectionDiagnostics(
                rectified=frame.rectified,
                input_pixel_count=frame.image_size[0] * frame.image_size[1],
                sampled_pixel_count=sampled_pixel_count,
                accepted_point_count=len(points),
                below_min_depth_count=below_min_depth_count,
                above_max_depth_count=above_max_depth_count,
            ),
        )
