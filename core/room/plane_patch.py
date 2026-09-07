from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from core.room.plane_detection import DominantPlaneCandidate, DominantPlaneEstimator
from core.room.point_cloud_fusion import RoomFusedPointCloud
from core.world.models import Surface, Vector3

PlanePatchSurfaceType = Literal[
    "desk",
    "floor",
    "ceiling",
    "wall",
    "door",
    "window",
    "table",
    "obstacle",
    "paper",
    "unknown",
]


class PlanePatchCandidate(BaseModel):
    polygon: list[Vector3] = Field(min_length=3)
    area_m2: float = Field(gt=0)
    inlier_count: int = Field(ge=3)


class RoomPlanePatchDiagnostics(BaseModel):
    """Suggested footprint for the diagnostic dominant plane; no semantic label is assigned."""

    room_id: str | None = None
    status: Literal["ready", "unavailable"] = "unavailable"
    sampled_point_count: int = 0
    patch: PlanePatchCandidate | None = None


class PlanePatchPromotionReadiness(BaseModel):
    ready: bool
    reasons: list[str] = Field(default_factory=list)


class DominantPlanePatchExtractor:
    """Extracts a convex footprint from dominant-plane inliers without mutating the room."""

    def __init__(
        self,
        distance_tolerance_m: float = 0.02,
        max_samples: int = 20_000,
    ) -> None:
        if distance_tolerance_m <= 0:
            raise ValueError("Plane distance tolerance must be positive")
        if max_samples < 3:
            raise ValueError("Maximum patch samples must be at least three")
        self.distance_tolerance_m = distance_tolerance_m
        self.max_samples = max_samples

    def extract(self, point_cloud: RoomFusedPointCloud) -> RoomPlanePatchDiagnostics:
        plane = DominantPlaneEstimator(
            distance_tolerance_m=self.distance_tolerance_m,
            max_samples=self.max_samples,
        ).estimate(point_cloud)
        if plane.candidate is None:
            return RoomPlanePatchDiagnostics(
                room_id=point_cloud.room_id,
                sampled_point_count=plane.sampled_point_count,
            )
        return self.extract_for_plane(point_cloud, plane.candidate)

    def extract_for_plane(
        self,
        point_cloud: RoomFusedPointCloud,
        plane: DominantPlaneCandidate,
    ) -> RoomPlanePatchDiagnostics:
        """Extracts a footprint for an already fitted plane without refitting it."""
        values = np.asarray(
            [[point.x, point.y, point.z] for point in point_cloud.points],
            dtype=float,
        )
        values = self._sample(values)
        origin = np.asarray(
            [plane.origin.x, plane.origin.y, plane.origin.z],
            dtype=float,
        )
        normal = np.asarray(
            [plane.normal.x, plane.normal.y, plane.normal.z],
            dtype=float,
        )
        inliers = values[np.abs((values - origin) @ normal) <= self.distance_tolerance_m]
        if len(inliers) < 3:
            return RoomPlanePatchDiagnostics(
                room_id=point_cloud.room_id,
                sampled_point_count=len(values),
            )
        first_basis, second_basis = self._basis(normal)
        projected = np.column_stack(((inliers - origin) @ first_basis, (inliers - origin) @ second_basis))
        hull = self._convex_hull(projected)
        if len(hull) < 3:
            return RoomPlanePatchDiagnostics(
                room_id=point_cloud.room_id,
                sampled_point_count=len(values),
            )
        area_m2 = self._area(hull)
        if area_m2 <= 1e-9:
            return RoomPlanePatchDiagnostics(
                room_id=point_cloud.room_id,
                sampled_point_count=len(values),
            )
        polygon = [
            origin + first_basis * point[0] + second_basis * point[1]
            for point in hull
        ]
        return RoomPlanePatchDiagnostics(
            room_id=point_cloud.room_id,
            status="ready",
            sampled_point_count=len(values),
            patch=PlanePatchCandidate(
                polygon=[
                    Vector3(x=float(point[0]), y=float(point[1]), z=float(point[2]))
                    for point in polygon
                ],
                area_m2=area_m2,
                inlier_count=len(inliers),
            ),
        )

    def _sample(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(values) <= self.max_samples:
            return values
        indices = np.linspace(0, len(values) - 1, self.max_samples, dtype=int)
        return values[indices]

    @staticmethod
    def _basis(normal: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        reference = np.asarray([0.0, 0.0, 1.0])
        if abs(float(normal @ reference)) > 0.9:
            reference = np.asarray([1.0, 0.0, 0.0])
        first_basis = np.asarray(np.cross(reference, normal), dtype=np.float64)
        first_basis /= np.linalg.norm(first_basis)
        second_basis = np.asarray(np.cross(normal, first_basis), dtype=np.float64)
        second_basis /= np.linalg.norm(second_basis)
        return first_basis, second_basis

    @staticmethod
    def _convex_hull(points: NDArray[np.float64]) -> list[NDArray[np.float64]]:
        unique = sorted({(float(point[0]), float(point[1])) for point in points})
        if len(unique) < 3:
            return [np.asarray(point) for point in unique]

        def cross(origin: tuple[float, float], first: tuple[float, float], second: tuple[float, float]) -> float:
            return (
                (first[0] - origin[0]) * (second[1] - origin[1])
                - (first[1] - origin[1]) * (second[0] - origin[0])
            )

        lower: list[tuple[float, float]] = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        upper: list[tuple[float, float]] = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        return [np.asarray(point) for point in [*lower[:-1], *upper[:-1]]]

    @staticmethod
    def _area(points: list[NDArray[np.float64]]) -> float:
        return abs(
            sum(
                points[index][0] * points[(index + 1) % len(points)][1]
                - points[(index + 1) % len(points)][0] * points[index][1]
                for index in range(len(points))
            )
        ) / 2


class PlanePatchPromoter:
    """Creates a semantic surface only from an explicitly reviewed patch candidate."""

    def __init__(
        self,
        min_inlier_ratio: float = 0.7,
        max_rms_error_m: float = 0.01,
        min_area_m2: float = 0.01,
    ) -> None:
        if not 0 < min_inlier_ratio <= 1:
            raise ValueError("Minimum inlier ratio must be between zero and one")
        if max_rms_error_m <= 0 or min_area_m2 <= 0:
            raise ValueError("Promotion thresholds must be positive")
        self.min_inlier_ratio = min_inlier_ratio
        self.max_rms_error_m = max_rms_error_m
        self.min_area_m2 = min_area_m2

    def readiness(self, point_cloud: RoomFusedPointCloud) -> PlanePatchPromotionReadiness:
        plane = DominantPlaneEstimator().estimate(point_cloud)
        patch_diagnostics = DominantPlanePatchExtractor().extract(point_cloud)
        return self.readiness_for_candidate(plane.candidate, patch_diagnostics.patch)

    def readiness_for_candidate(
        self,
        plane: DominantPlaneCandidate | None,
        patch: PlanePatchCandidate | None,
    ) -> PlanePatchPromotionReadiness:
        """Applies promotion quality gates to an explicitly selected plane candidate."""
        reasons: list[str] = []
        if plane is None:
            reasons.append("No stable plane candidate is available")
        if patch is None:
            reasons.append("No stable convex plane footprint is available")
        if plane is not None:
            if plane.inlier_ratio < self.min_inlier_ratio:
                reasons.append("Plane inlier ratio is below the promotion threshold")
            if plane.rms_error_m > self.max_rms_error_m:
                reasons.append("Plane RMS error exceeds the promotion threshold")
        if patch is not None and patch.area_m2 < self.min_area_m2:
            reasons.append("Plane patch area is below the promotion threshold")
        return PlanePatchPromotionReadiness(ready=not reasons, reasons=reasons)

    def promote(
        self,
        point_cloud: RoomFusedPointCloud,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        readiness = self.readiness(point_cloud)
        if not readiness.ready:
            raise ValueError("; ".join(readiness.reasons))
        plane = DominantPlaneEstimator().estimate(point_cloud)
        patch_diagnostics = DominantPlanePatchExtractor().extract(point_cloud)
        if plane.candidate is None or patch_diagnostics.patch is None:
            raise ValueError("A stable dominant-plane patch is required before promotion")
        return self.promote_candidate(
            plane.candidate,
            patch_diagnostics.patch,
            surface_id,
            surface_type,
        )

    def promote_candidate(
        self,
        plane: DominantPlaneCandidate,
        patch: PlanePatchCandidate,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        """Creates a surface from an operator-selected, quality-gated plane candidate."""
        readiness = self.readiness_for_candidate(plane, patch)
        if not readiness.ready:
            raise ValueError("; ".join(readiness.reasons))
        polygon = patch.polygon
        origin = Vector3(
            x=sum(point.x for point in polygon) / len(polygon),
            y=sum(point.y for point in polygon) / len(polygon),
            z=sum(point.z for point in polygon) / len(polygon),
        )
        return Surface(
            id=surface_id,
            type=surface_type,
            origin=origin,
            normal=plane.normal,
            polygon=polygon,
            confidence=plane.inlier_ratio,
            area_m2=patch.area_m2,
        )
