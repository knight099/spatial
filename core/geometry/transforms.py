import numpy as np
from numpy.typing import NDArray

from core.geometry.frames import CoordinateFrame


class Transform:
    """Explicit rigid transform between named coordinate frames."""

    def __init__(self, matrix: NDArray[np.float64], source: str | CoordinateFrame, target: str | CoordinateFrame) -> None:
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError("Transform matrix must be 4x4")
        self.matrix, self.source, self.target = matrix, str(source), str(target)

    @classmethod
    def identity(cls, frame: str) -> "Transform":
        return cls(np.eye(4), frame, frame)

    def apply(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(point, dtype=float)
        homogeneous = np.r_[values, 1.0]
        return (self.matrix @ homogeneous)[:3]

    def inverse(self) -> "Transform":
        inverted = np.asarray(np.linalg.inv(self.matrix), dtype=np.float64)
        return Transform(inverted, self.target, self.source)

    def then(self, next_transform: "Transform") -> "Transform":
        if self.target != next_transform.source:
            raise ValueError(f"Cannot compose {self.source}→{self.target} with {next_transform.source}→{next_transform.target}")
        return Transform(next_transform.matrix @ self.matrix, self.source, next_transform.target)
