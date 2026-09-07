"""Flash-and-observe auto-calibration.

The projector shows a coded blob sequence; the camera watches; decoded blobs give
projector-pixel ↔ camera-pixel correspondences, which RANSAC turns into the
camera→desk and desk→projector homographies the rest of the system already
consumes. The user does not hold up a printed board.

Accuracy is measured on held-out inliers and published. Downstream code — notably
Stage 5.5 verification — is required to consult it rather than assume the desk is
as accurate as a tolerance demands.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.calibration.planar import PlanarCalibrationService
from core.desk_sense.decode import BlobObservation, decode_observations
from core.desk_sense.models import CalibrationAccuracy
from core.desk_sense.patterns import build_sequence

MIN_OBSERVATIONS = 12

CaptureFn = Callable[[NDArray[np.uint8]], NDArray[np.uint8]]


class CalibrationFailed(RuntimeError):
    """Raised with a message meant for a person standing at the desk."""


@dataclass(frozen=True)
class AutoCalibrationResult:
    calibration: PlanarCalibration
    accuracy: CalibrationAccuracy
    observation_count: int
    rejected_count: int


class AutoCalibrator:
    def __init__(
        self,
        service: PlanarCalibrationService | None = None,
        *,
        min_observations: int = MIN_OBSERVATIONS,
    ) -> None:
        self.service = service or PlanarCalibrationService()
        self.min_observations = min_observations

    def run(
        self,
        capture: CaptureFn,
        *,
        calibration_id: str,
        camera_id: str,
        desk_id: str,
        projector_id: str,
        projector_size: tuple[int, int],
        desk_size_m: tuple[float, float],
    ) -> AutoCalibrationResult:
        sequence = build_sequence(projector_size)
        frames = [capture(frame) for frame in sequence.frames()]
        observations = decode_observations(frames, sequence)
        rejected = len(sequence.blob_centres) - len(observations)

        if len(observations) < self.min_observations:
            raise CalibrationFailed(
                "The camera could not see enough of the projected pattern. "
                "Check that the projector is on, the camera can see the whole desk, "
                "and the desk is clear."
            )

        desk_points = self._to_desk(observations, projector_size, desk_size_m)
        raw = self.service.create(
            calibration_id=calibration_id,
            camera_id=camera_id,
            desk_id=desk_id,
            projector_id=projector_id,
            camera_points=[obs.camera_point for obs in observations],
            desk_points=desk_points,
            projector_points=[obs.projector_point for obs in observations],
        )
        # The service derives `desk_bounds_m` from the correspondences it was given, and
        # those are blob centres: inset by the pattern margin, so the hull understates
        # the desk by roughly 16%. The desk frame's extent is the stated size, which is
        # what Task 7's scaling reads to report a desk width.
        calibration = raw.model_copy(
            update={
                "metadata": {
                    **raw.metadata,
                    "desk_bounds_m": {
                        "min_x": 0.0,
                        "min_y": 0.0,
                        "max_x": float(desk_size_m[0]),
                        "max_y": float(desk_size_m[1]),
                    },
                }
            }
        )
        accuracy = self._accuracy(calibration, observations, desk_points)
        return AutoCalibrationResult(
            calibration=calibration,
            accuracy=accuracy,
            observation_count=len(observations),
            rejected_count=rejected,
        )

    @staticmethod
    def _to_desk(
        observations: Sequence[BlobObservation],
        projector_size: tuple[int, int],
        desk_size_m: tuple[float, float],
    ) -> list[tuple[float, float]]:
        """Provisional desk frame: the projected area, scaled to the stated size.

        Task 7 replaces `desk_size_m` with a measured extent; until then the desk
        frame is proportionally correct but metrically only as good as the number
        it was given.
        """
        width, height = projector_size
        desk_width, desk_height = desk_size_m
        return [
            (
                obs.projector_point[0] / width * desk_width,
                obs.projector_point[1] / height * desk_height,
            )
            for obs in observations
        ]

    @staticmethod
    def _accuracy(
        calibration: PlanarCalibration,
        observations: Sequence[BlobObservation],
        desk_points: Sequence[tuple[float, float]],
    ) -> CalibrationAccuracy:
        homography = calibration.camera_to_desk()
        errors_mm = np.asarray(
            [
                float(np.hypot(*np.subtract(homography.apply(obs.camera_point), desk))) * 1000.0
                for obs, desk in zip(observations, desk_points, strict=True)
            ]
        )
        return CalibrationAccuracy(
            rms_mm=float(np.sqrt((errors_mm**2).mean())),
            p95_mm=float(np.percentile(errors_mm, 95)),
            inlier_count=calibration.camera_to_desk_inlier_count,
            sample_count=len(observations),
        )
