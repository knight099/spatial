"""Metric scale.

A homography fitted from projector pixels alone is correct up to an unknown
overall scale: the geometry is right, the metres are a guess. One real measurement
fixes it — "the long edge of the desk is one point two metres" — which is the
smallest possible ask of a user and the honest limit of this design. ChArUco is
offered for customers who need traceable accuracy.

An unscaled desk reports `ScaleSource.assumed` with a large error, so no tolerance
check can pass against it. That is deliberate: guessing silently is how a
verification system produces a confident wrong answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.calibration.models import PlanarCalibration
from core.desk_sense.models import CalibrationAccuracy, ScaleSource

MIN_MEASUREMENT_M = 0.05
MAX_MEASUREMENT_M = 5.0
ASSUMED_ERROR_MM = 250.0


@dataclass(frozen=True)
class ScaleResult:
    scale_factor: float
    source: ScaleSource
    accuracy: CalibrationAccuracy
    desk_size_m: tuple[float, float]


def _check_measurement(observed_span_m: float) -> None:
    if not MIN_MEASUREMENT_M <= observed_span_m <= MAX_MEASUREMENT_M:
        raise ValueError(
            f"measurement must be between {MIN_MEASUREMENT_M} m and {MAX_MEASUREMENT_M} m"
        )


def _desk_extent(calibration: PlanarCalibration, factor: float) -> tuple[float, float]:
    bounds = calibration.metadata.get("desk_bounds_m", {})
    width = float(bounds.get("max_x", 1.0) - bounds.get("min_x", 0.0)) * factor
    height = float(bounds.get("max_y", 1.0) - bounds.get("min_y", 0.0)) * factor
    return width, height


def apply_scale(calibration: PlanarCalibration, scale_factor: float) -> PlanarCalibration:
    """Rescale the desk frame, compensating the projector homography.

    camera→desk is post-multiplied by S and desk→projector pre-multiplied by
    S⁻¹, so camera→projector is unchanged and projected content does not move.
    """
    if scale_factor <= 0.0:
        raise ValueError("scale_factor must be positive")
    scaling = np.diag([scale_factor, scale_factor, 1.0])
    camera_to_desk = scaling @ np.asarray(calibration.camera_to_desk_matrix, dtype=float)
    desk_to_projector = np.asarray(
        calibration.desk_to_projector_matrix, dtype=float
    ) @ np.linalg.inv(scaling)
    # The recorded desk extent is in the frame we just rescaled, so it scales too;
    # leaving it behind would make `desk_size_m` disagree with the homographies.
    metadata = dict(calibration.metadata)
    bounds = metadata.get("desk_bounds_m")
    if isinstance(bounds, dict):
        metadata["desk_bounds_m"] = {
            key: float(value) * scale_factor for key, value in bounds.items()
        }
    return calibration.model_copy(
        update={
            "camera_to_desk_matrix": [list(map(float, row)) for row in camera_to_desk],
            "desk_to_projector_matrix": [list(map(float, row)) for row in desk_to_projector],
            "metadata": metadata,
        }
    )


def scale_from_measurement(
    calibration: PlanarCalibration,
    *,
    observed_span_m: float,
    reference_points_camera: tuple[tuple[float, float], tuple[float, float]],
) -> ScaleResult:
    _check_measurement(observed_span_m)
    first, second = reference_points_camera
    if np.allclose(first, second):
        raise ValueError("reference points must be distinct")

    homography = calibration.camera_to_desk()
    current_span = float(np.hypot(*np.subtract(homography.apply(second), homography.apply(first))))
    if current_span < 1e-9:
        raise ValueError("reference points must be distinct in the desk frame")

    factor = observed_span_m / current_span

    # A spoken measurement is good to a few millimetres at best; carry that
    # forward instead of inheriting the homography's optimistic residual.
    spoken_error_mm = max(3.0, observed_span_m * 1000.0 * 0.005)
    return ScaleResult(
        scale_factor=factor,
        source=ScaleSource.spoken_measurement,
        accuracy=CalibrationAccuracy(
            rms_mm=spoken_error_mm / 2,
            p95_mm=spoken_error_mm,
            inlier_count=2,
            sample_count=2,
        ),
        desk_size_m=_desk_extent(calibration, factor),
    )


def scale_from_charuco(
    calibration: PlanarCalibration,
    *,
    square_size_m: float,
    detected_corners_camera: Sequence[tuple[float, float]],
    grid_shape: tuple[int, int],
) -> ScaleResult:
    _check_measurement(square_size_m * max(grid_shape))
    columns, rows = grid_shape
    if len(detected_corners_camera) < columns * rows:
        raise ValueError("not enough ChArUco corners detected to establish scale")

    homography = calibration.camera_to_desk()
    desk_corners = np.asarray([homography.apply(point) for point in detected_corners_camera])
    spans: list[float] = []
    for row in range(rows):
        offset = row * columns
        for column in range(columns - 1):
            spans.append(
                float(
                    np.linalg.norm(
                        desk_corners[offset + column + 1] - desk_corners[offset + column]
                    )
                )
            )
    measured = float(np.median(spans))
    if measured < 1e-9:
        raise ValueError("ChArUco corners are degenerate in the desk frame")

    factor = square_size_m / measured
    residual_mm = float(np.std(spans) * factor * 1000.0)
    return ScaleResult(
        scale_factor=factor,
        source=ScaleSource.charuco,
        accuracy=CalibrationAccuracy(
            rms_mm=max(0.5, residual_mm),
            p95_mm=max(1.0, residual_mm * 2),
            inlier_count=len(detected_corners_camera),
            sample_count=len(spans),
        ),
        desk_size_m=_desk_extent(calibration, factor),
    )


def assumed_scale(desk_size_m: tuple[float, float]) -> ScaleResult:
    """No measurement taken. Reports an error large enough to fail every tolerance."""
    return ScaleResult(
        scale_factor=1.0,
        source=ScaleSource.assumed,
        accuracy=CalibrationAccuracy(
            rms_mm=ASSUMED_ERROR_MM, p95_mm=ASSUMED_ERROR_MM, inlier_count=0, sample_count=0
        ),
        desk_size_m=desk_size_m,
    )
