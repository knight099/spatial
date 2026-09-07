from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Point2D = tuple[float, float]


class PlanarHomography:
    """Validated mapping between two named planar coordinate systems."""

    def __init__(
        self,
        matrix: Sequence[Sequence[float]],
        source: str,
        target: str,
        inlier_mask: Sequence[bool] | None = None,
    ) -> None:
        values = np.asarray(matrix, dtype=float)
        if values.shape != (3, 3):
            raise ValueError("Homography matrix must be 3x3")
        if not np.isfinite(values).all() or abs(np.linalg.det(values)) < 1e-12:
            raise ValueError("Homography matrix must be finite and invertible")
        self.matrix = values
        self.source = source
        self.target = target
        self.inlier_mask = None if inlier_mask is None else tuple(inlier_mask)

    @classmethod
    def from_correspondences(
        cls,
        source_points: Sequence[Point2D],
        target_points: Sequence[Point2D],
        source: str,
        target: str,
        inlier_threshold: float | None = None,
    ) -> "PlanarHomography":
        source_values = np.asarray(source_points, dtype=float)
        target_values = np.asarray(target_points, dtype=float)
        if len(source_values) != len(target_values) or len(source_values) < 4:
            raise ValueError("At least four matching planar points are required")
        if source_values.shape[1:] != (2,) or target_values.shape[1:] != (2,):
            raise ValueError("Planar correspondence points must have two coordinates")
        if cls._is_collinear(source_values) or cls._is_collinear(target_values):
            raise ValueError("Planar correspondence points must not be collinear")

        if inlier_threshold is None:
            matrix = cls._solve(source_values, target_values)
            return cls(cls._matrix_values(matrix), source, target)
        if inlier_threshold <= 0:
            raise ValueError("Inlier threshold must be positive")
        # Its own name, not a rebinding of `matrix`: OpenCV's stubs type their result
        # loosely, and the analytic branch above returns float64.
        fitted, mask = cv2.findHomography(
            source_values.astype(np.float64),
            target_values.astype(np.float64),
            method=cv2.RANSAC,
            ransacReprojThreshold=inlier_threshold,
        )
        if fitted is None or mask is None:
            raise ValueError("Unable to fit planar homography")
        inliers = tuple(bool(value) for value in mask.reshape(-1))
        if sum(inliers) < 4:
            raise ValueError("Planar correspondences contain fewer than four inliers")
        return cls(cls._matrix_values(np.asarray(fitted, dtype=np.float64)), source, target, inliers)

    def apply(self, point: Point2D) -> Point2D:
        source_x, source_y = point
        mapped = self.matrix @ np.array([source_x, source_y, 1.0])
        if abs(mapped[2]) < 1e-12:
            raise ValueError("Point maps to infinity")
        return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])

    def apply_many(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """`apply` over an `(N, 2)` array of points, mapped with the same matrix.

        For callers whose input is a pixel count rather than a corner: mapping a blob of
        deviating pixels into desk millimetres one `apply` at a time is the same arithmetic
        thousands of times over.
        """
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("Points must be an (N, 2) array")
        homogeneous = np.hstack([values, np.ones((values.shape[0], 1), dtype=np.float64)])
        mapped = homogeneous @ self.matrix.T
        scale = mapped[:, 2]
        if np.any(np.abs(scale) < 1e-12):
            raise ValueError("Point maps to infinity")
        return np.asarray(mapped[:, :2] / scale[:, None], dtype=np.float64)

    def inverse(self) -> "PlanarHomography":
        return PlanarHomography(
            self._matrix_values(np.linalg.inv(self.matrix)),
            self.target,
            self.source,
        )

    def then(self, next_homography: "PlanarHomography") -> "PlanarHomography":
        if self.target != next_homography.source:
            raise ValueError(
                f"Cannot compose {self.source}→{self.target} with "
                f"{next_homography.source}→{next_homography.target}"
            )
        return PlanarHomography(
            self._matrix_values(next_homography.matrix @ self.matrix),
            self.source,
            next_homography.target,
        )

    def reprojection_error(
        self,
        source_points: Sequence[Point2D],
        target_points: Sequence[Point2D],
        inliers_only: bool = False,
    ) -> float:
        if len(source_points) != len(target_points) or not source_points:
            raise ValueError("Source and target point sets must be non-empty and equal in length")
        projected = np.asarray([self.apply(point) for point in source_points])
        targets = np.asarray(target_points, dtype=float)
        if inliers_only and self.inlier_mask is not None:
            if len(self.inlier_mask) != len(source_points):
                raise ValueError("Inlier mask does not match correspondence count")
            projected = projected[np.asarray(self.inlier_mask)]
            targets = targets[np.asarray(self.inlier_mask)]
        distances = np.linalg.norm(projected - targets, axis=1)
        return float(np.sqrt(np.mean(distances ** 2)))

    @property
    def inlier_count(self) -> int | None:
        return None if self.inlier_mask is None else sum(self.inlier_mask)

    def as_list(self) -> list[list[float]]:
        return [[float(value) for value in row] for row in self.matrix]

    @staticmethod
    def _is_collinear(points: NDArray[np.float64]) -> bool:
        centered = points - points.mean(axis=0)
        return np.linalg.matrix_rank(centered) < 2

    @staticmethod
    def _matrix_values(matrix: object) -> list[list[float]]:
        return [[float(value) for value in row] for row in np.asarray(matrix, dtype=float)]

    @staticmethod
    def _solve(source_values: NDArray[np.float64], target_values: NDArray[np.float64]) -> NDArray[np.float64]:
        system: list[list[float]] = []
        observations: list[float] = []
        for (source_x, source_y), (target_x, target_y) in zip(source_values, target_values, strict=True):
            system.append([source_x, source_y, 1.0, 0.0, 0.0, 0.0, -target_x * source_x, -target_x * source_y])
            system.append([0.0, 0.0, 0.0, source_x, source_y, 1.0, -target_y * source_x, -target_y * source_y])
            observations.extend([target_x, target_y])
        coefficients, _, rank, _ = np.linalg.lstsq(np.asarray(system), np.asarray(observations), rcond=None)
        if rank < 8:
            raise ValueError("Planar correspondences do not define a unique homography")
        return np.array(
            [
                [coefficients[0], coefficients[1], coefficients[2]],
                [coefficients[3], coefficients[4], coefficients[5]],
                [coefficients[6], coefficients[7], 1.0],
            ]
        )
