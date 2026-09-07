from datetime import UTC, datetime
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from core.geometry.homography import PlanarHomography, Point2D
from core.geometry.transforms import Transform


class CameraIntrinsics(BaseModel):
    camera_id: str
    image_size: tuple[int, int]
    matrix: list[list[float]]
    distortion_coefficients: list[float] = Field(default_factory=list)
    reprojection_error_px: float = Field(ge=0)

    @field_validator("matrix")
    @classmethod
    def camera_matrix_must_be_three_by_three(cls, matrix: list[list[float]]) -> list[list[float]]:
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError("Camera intrinsic matrix must be 3x3")
        values = np.asarray(matrix, dtype=float)
        if not np.isfinite(values).all() or abs(np.linalg.det(values)) < 1e-12:
            raise ValueError("Camera intrinsic matrix must be finite and invertible")
        return matrix

    @field_validator("image_size")
    @classmethod
    def image_size_must_be_positive(cls, image_size: tuple[int, int]) -> tuple[int, int]:
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("Camera image size must contain positive width and height")
        return image_size

    @field_validator("distortion_coefficients")
    @classmethod
    def distortion_must_be_finite(cls, coefficients: list[float]) -> list[float]:
        if not np.isfinite(np.asarray(coefficients, dtype=float)).all():
            raise ValueError("Camera distortion coefficients must be finite")
        return coefficients


class CameraExtrinsics(BaseModel):
    """Calibrated rigid transform from a camera coordinate frame into the common world."""

    camera_id: str
    world_frame: str = "WORLD"
    camera_to_world_matrix: list[list[float]]
    reprojection_error_px: float = Field(default=0.0, ge=0)

    @field_validator("camera_to_world_matrix")
    @classmethod
    def camera_to_world_matrix_must_be_rigid(cls, matrix: list[list[float]]) -> list[list[float]]:
        values = np.asarray(matrix, dtype=float)
        if values.shape != (4, 4) or not np.isfinite(values).all():
            raise ValueError("Camera extrinsic matrix must be finite and 4x4")
        if not np.allclose(values[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
            raise ValueError("Camera extrinsic matrix must use homogeneous rigid-transform form")
        rotation = values[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("Camera extrinsic rotation must be orthonormal with determinant one")
        return matrix

    def camera_to_world(self) -> Transform:
        return Transform(np.asarray(self.camera_to_world_matrix, dtype=float), f"CAMERA:{self.camera_id}", self.world_frame)

    def world_to_camera(self) -> Transform:
        return self.camera_to_world().inverse()


class SensorExtrinsics(BaseModel):
    """Calibrated rigid transform from a native non-camera sensor frame into WORLD."""

    sensor_id: str = Field(min_length=1, max_length=96)
    coordinate_frame: str = Field(min_length=1, max_length=128)
    world_frame: str = "WORLD"
    sensor_to_world_matrix: list[list[float]]
    registration_error_m: float = Field(default=0.0, ge=0)

    @field_validator("sensor_to_world_matrix")
    @classmethod
    def sensor_to_world_matrix_must_be_rigid(cls, matrix: list[list[float]]) -> list[list[float]]:
        values = np.asarray(matrix, dtype=float)
        if values.shape != (4, 4) or not np.isfinite(values).all():
            raise ValueError("Sensor extrinsic matrix must be finite and 4x4")
        if not np.allclose(values[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
            raise ValueError("Sensor extrinsic matrix must use homogeneous rigid-transform form")
        rotation = values[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("Sensor extrinsic rotation must be orthonormal with determinant one")
        return matrix

    @model_validator(mode="after")
    def sensor_frame_must_be_distinct_from_world(self) -> "SensorExtrinsics":
        if self.coordinate_frame == self.world_frame:
            raise ValueError("Sensor coordinate frame must differ from the world frame")
        return self

    def sensor_to_world(self) -> Transform:
        return Transform(np.asarray(self.sensor_to_world_matrix, dtype=float), self.coordinate_frame, self.world_frame)


class PlanarCalibration(BaseModel):
    id: str
    camera_id: str
    desk_id: str
    projector_id: str
    camera_to_desk_matrix: list[list[float]]
    desk_to_projector_matrix: list[list[float]]
    camera_to_desk_error: float = Field(ge=0)
    desk_to_projector_error_px: float = Field(ge=0)
    camera_to_desk_inlier_count: int = Field(ge=4, default=4)
    desk_to_projector_inlier_count: int = Field(ge=4, default=4)
    intrinsics: CameraIntrinsics | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Wire boundary: arbitrary operator-supplied metadata from calibration requests
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("camera_to_desk_matrix", "desk_to_projector_matrix")
    @classmethod
    def homography_matrix_must_be_three_by_three(cls, matrix: list[list[float]]) -> list[list[float]]:
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError("Planar homography matrix must be 3x3")
        return matrix

    @model_validator(mode="after")
    def homographies_must_be_valid(self) -> "PlanarCalibration":
        self.camera_to_desk()
        self.desk_to_projector()
        return self

    def camera_to_desk(self) -> PlanarHomography:
        return PlanarHomography(self.camera_to_desk_matrix, "CAMERA_PIXEL", f"DESK:{self.desk_id}")

    def desk_to_projector(self) -> PlanarHomography:
        return PlanarHomography(self.desk_to_projector_matrix, f"DESK:{self.desk_id}", "PROJECTOR_PIXEL")

    def camera_pixel_to_projector_pixel(self, point: Point2D) -> Point2D:
        return self.camera_to_desk().then(self.desk_to_projector()).apply(point)


class PlanarCalibrationRequest(BaseModel):
    calibration_id: str
    desk_id: str
    projector_id: str
    camera_id: str | None = None
    camera_points: list[Point2D]
    desk_points: list[Point2D]
    projector_points: list[Point2D]

    @model_validator(mode="after")
    def correspondence_sets_must_match(self) -> "PlanarCalibrationRequest":
        point_counts = {len(self.camera_points), len(self.desk_points), len(self.projector_points)}
        if len(point_counts) != 1 or len(self.camera_points) < 4:
            raise ValueError("Camera, desk, and projector correspondence sets must contain the same four or more points")
        return self
