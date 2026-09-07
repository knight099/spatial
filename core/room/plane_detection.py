from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from core.room.point_cloud_fusion import RoomFusedPointCloud
from core.world.models import Vector3


class DominantPlaneCandidate(BaseModel):
    origin: Vector3
    normal: Vector3
    inlier_count: int
    inlier_ratio: float = Field(ge=0, le=1)
    rms_error_m: float = Field(ge=0)


class RoomPlaneDiagnostics(BaseModel):
    """Diagnostic dominant-plane estimate from an already fused point cloud."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    input_point_count: int = 0
    sampled_point_count: int = 0
    candidate: DominantPlaneCandidate | None = None


class DominantPlaneEstimator:
    """Estimates one plane deterministically; it does not segment or label surfaces."""

    def __init__(self, distance_tolerance_m: float = 0.02, max_samples: int = 10_000) -> None:
        if distance_tolerance_m <= 0:
            raise ValueError("Plane distance tolerance must be positive")
        if max_samples < 3:
            raise ValueError("Maximum plane samples must be at least three")
        self.distance_tolerance_m = distance_tolerance_m
        self.max_samples = max_samples

    def estimate(self, point_cloud: RoomFusedPointCloud) -> RoomPlaneDiagnostics:
        if point_cloud.status != "ready" or len(point_cloud.points) < 3:
            return RoomPlaneDiagnostics(
                room_id=point_cloud.room_id,
                input_point_count=len(point_cloud.points),
            )
        values = np.asarray([[point.x, point.y, point.z] for point in point_cloud.points], dtype=float)
        sampled = self._sample(values)
        centered = sampled - sampled.mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            return RoomPlaneDiagnostics(
                room_id=point_cloud.room_id,
                input_point_count=len(point_cloud.points),
                sampled_point_count=len(sampled),
            )
        _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
        normal = self._canonicalize_normal(right_vectors[-1])
        distances = np.abs((values - sampled.mean(axis=0)) @ normal)
        inliers = values[distances <= self.distance_tolerance_m]
        if len(inliers) < 3:
            return RoomPlaneDiagnostics(
                room_id=point_cloud.room_id,
                input_point_count=len(point_cloud.points),
                sampled_point_count=len(sampled),
            )
        origin = inliers.mean(axis=0)
        inlier_distances = np.abs((inliers - origin) @ normal)
        return RoomPlaneDiagnostics(
            room_id=point_cloud.room_id,
            status="ready",
            input_point_count=len(values),
            sampled_point_count=len(sampled),
            candidate=DominantPlaneCandidate(
                origin=Vector3(x=float(origin[0]), y=float(origin[1]), z=float(origin[2])),
                normal=Vector3(x=float(normal[0]), y=float(normal[1]), z=float(normal[2])),
                inlier_count=len(inliers),
                inlier_ratio=len(inliers) / len(values),
                rms_error_m=sqrt(float(np.mean(inlier_distances**2))),
            ),
        )

    def _sample(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(values) <= self.max_samples:
            return values
        indices = np.linspace(0, len(values) - 1, self.max_samples, dtype=int)
        return values[indices]

    @staticmethod
    def _canonicalize_normal(normal: NDArray[np.float64]) -> NDArray[np.float64]:
        normalized = normal / np.linalg.norm(normal)
        for component in normalized:
            if abs(component) > 1e-12:
                return normalized if component > 0 else -normalized
        return normalized
