from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from core.room.plane_detection import DominantPlaneCandidate
from core.room.plane_patch import DominantPlanePatchExtractor, PlanePatchCandidate
from core.room.point_cloud_fusion import RoomFusedPointCloud
from core.world.models import Vector3


class SegmentedPlaneCandidate(BaseModel):
    """One unlabelled plane footprint extracted from an already aligned cloud."""

    index: int = Field(ge=1)
    plane: DominantPlaneCandidate
    patch: PlanePatchCandidate


class RoomPlaneSegmentationDiagnostics(BaseModel):
    """Bounded iterative plane candidates; no candidate changes room semantics."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    input_point_count: int = 0
    remaining_point_count: int = 0
    candidates: list[SegmentedPlaneCandidate] = Field(default_factory=list)


class IterativePlaneSegmenter:
    """Extracts a small set of consensus-fitted planes from a fused WORLD point cloud."""

    def __init__(
        self,
        distance_tolerance_m: float = 0.02,
        max_planes: int = 6,
        min_inlier_ratio: float = 0.05,
        max_rms_error_m: float = 0.01,
        min_patch_area_m2: float = 0.01,
        max_hypotheses: int = 512,
        max_hypothesis_points: int = 256,
    ) -> None:
        if distance_tolerance_m <= 0:
            raise ValueError("Plane distance tolerance must be positive")
        if max_planes <= 0:
            raise ValueError("Maximum plane count must be positive")
        if not 0 < min_inlier_ratio <= 1:
            raise ValueError("Minimum inlier ratio must be between zero and one")
        if max_rms_error_m <= 0 or min_patch_area_m2 <= 0:
            raise ValueError("Plane quality thresholds must be positive")
        if max_hypotheses <= 0 or max_hypothesis_points < 3:
            raise ValueError("Plane hypothesis limits must be positive")
        self.distance_tolerance_m = distance_tolerance_m
        self.max_planes = max_planes
        self.min_inlier_ratio = min_inlier_ratio
        self.max_rms_error_m = max_rms_error_m
        self.min_patch_area_m2 = min_patch_area_m2
        self.max_hypotheses = max_hypotheses
        self.max_hypothesis_points = max_hypothesis_points

    def segment(self, point_cloud: RoomFusedPointCloud) -> RoomPlaneSegmentationDiagnostics:
        input_point_count = len(point_cloud.points)
        if point_cloud.status != "ready" or input_point_count < 3:
            return RoomPlaneSegmentationDiagnostics(
                room_id=point_cloud.room_id,
                input_point_count=input_point_count,
                remaining_point_count=input_point_count,
            )
        remaining = np.asarray(
            [[point.x, point.y, point.z] for point in point_cloud.points],
            dtype=float,
        )
        candidates: list[SegmentedPlaneCandidate] = []
        for index in range(1, self.max_planes + 1):
            if len(remaining) < 3:
                break
            segment_cloud = self._cloud_from_values(point_cloud, remaining)
            plane = self._best_plane(remaining)
            if plane is None:
                break
            patch = DominantPlanePatchExtractor(
                distance_tolerance_m=self.distance_tolerance_m,
            ).extract_for_plane(segment_cloud, plane).patch
            if plane is None or patch is None or not self._meets_quality_thresholds(plane, patch):
                break
            candidates.append(SegmentedPlaneCandidate(index=index, plane=plane, patch=patch))
            remaining = remaining[~self._inlier_mask(remaining, plane)]
        return RoomPlaneSegmentationDiagnostics(
            room_id=point_cloud.room_id,
            status="ready" if candidates else "unavailable",
            input_point_count=input_point_count,
            remaining_point_count=len(remaining),
            candidates=candidates,
        )

    def _cloud_from_values(
        self,
        point_cloud: RoomFusedPointCloud,
        values: NDArray[np.float64],
    ) -> RoomFusedPointCloud:
        points = [
            Vector3(x=float(point[0]), y=float(point[1]), z=float(point[2]))
            for point in values
        ]
        return RoomFusedPointCloud(
            room_id=point_cloud.room_id,
            status="ready",
            voxel_size_m=point_cloud.voxel_size_m,
            input_source_count=point_cloud.input_source_count,
            input_point_count=len(points),
            fused_point_count=len(points),
            points=points,
        )

    def _best_plane(self, values: NDArray[np.float64]) -> DominantPlaneCandidate | None:
        sampled = self._sample_hypothesis_points(values)
        random = np.random.default_rng(0)
        best: DominantPlaneCandidate | None = None
        for _ in range(self.max_hypotheses):
            indices = random.choice(len(sampled), size=3, replace=False)
            candidate = self._fit_plane(values, sampled[indices])
            if candidate is None:
                continue
            if best is None or candidate.inlier_count > best.inlier_count or (
                candidate.inlier_count == best.inlier_count
                and candidate.rms_error_m < best.rms_error_m
            ):
                best = candidate
        return best

    def _fit_plane(
        self,
        values: NDArray[np.float64],
        hypothesis: NDArray[np.float64],
    ) -> DominantPlaneCandidate | None:
        normal = np.cross(hypothesis[1] - hypothesis[0], hypothesis[2] - hypothesis[0])
        if np.linalg.norm(normal) <= 1e-12:
            return None
        normal = self._canonicalize_normal(normal)
        origin = hypothesis.mean(axis=0)
        inliers = values[np.abs((values - origin) @ normal) <= self.distance_tolerance_m]
        if len(inliers) < 3:
            return None
        centered = inliers - inliers.mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            return None
        _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
        normal = self._canonicalize_normal(right_vectors[-1])
        origin = inliers.mean(axis=0)
        inliers = values[np.abs((values - origin) @ normal) <= self.distance_tolerance_m]
        if len(inliers) < 3:
            return None
        origin = inliers.mean(axis=0)
        distances = np.abs((inliers - origin) @ normal)
        return DominantPlaneCandidate(
            origin=Vector3(x=float(origin[0]), y=float(origin[1]), z=float(origin[2])),
            normal=Vector3(x=float(normal[0]), y=float(normal[1]), z=float(normal[2])),
            inlier_count=len(inliers),
            inlier_ratio=len(inliers) / len(values),
            rms_error_m=sqrt(float(np.mean(distances**2))),
        )

    def _meets_quality_thresholds(
        self,
        plane: DominantPlaneCandidate,
        patch: PlanePatchCandidate,
    ) -> bool:
        return (
            plane.inlier_ratio >= self.min_inlier_ratio
            and plane.rms_error_m <= self.max_rms_error_m
            and patch.area_m2 >= self.min_patch_area_m2
        )

    def _inlier_mask(
        self, values: NDArray[np.float64], plane: DominantPlaneCandidate
    ) -> NDArray[np.bool_]:
        origin = np.asarray([plane.origin.x, plane.origin.y, plane.origin.z], dtype=float)
        normal = np.asarray([plane.normal.x, plane.normal.y, plane.normal.z], dtype=float)
        return np.abs((values - origin) @ normal) <= self.distance_tolerance_m

    def _sample_hypothesis_points(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(values) <= self.max_hypothesis_points:
            return values
        indices = np.linspace(0, len(values) - 1, self.max_hypothesis_points, dtype=int)
        return values[indices]

    @staticmethod
    def _canonicalize_normal(normal: NDArray[np.float64]) -> NDArray[np.float64]:
        normalized = normal / np.linalg.norm(normal)
        for component in normalized:
            if abs(component) > 1e-12:
                return normalized if component > 0 else -normalized
        return normalized
