"""Projector-normalized imagery — spec §4.4, and a mandatory input to every
camera-based inference in this stage.

The camera sees `ambient + albedo * illumination`, where `illumination` is
whatever the projector is currently painting. Differencing raw frames therefore
measures our own UI as if it were the world: draw a white panel on the desk and a
naive detector reports a new object there. Here we warp the projector image we
just sent into camera space, and divide it out, leaving surface albedo — a
property of the desk and the things on it, independent of what we are displaying.

Where predicted illumination is too low to divide by, the answer is *unknown*, not
zero. Callers must propagate that as `Occupancy.unknown`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration

MIN_ILLUMINATION = 0.12
DEFAULT_AMBIENT_FLOOR = 24.0

# The surface response model, shared with `core/simulation/desk.py`: a quarter of the
# reflected light is ambient and present even where the projector is dark.
AMBIENT_RESPONSE = 0.25
PROJECTED_RESPONSE = 0.75


@dataclass(frozen=True)
class NormalizedFrame:
    albedo: NDArray[np.float64]
    reliable: NDArray[np.bool_]
    illumination: NDArray[np.float64]


class ProjectorNormalizer:
    def __init__(
        self,
        calibration: PlanarCalibration,
        camera_size: tuple[int, int],
        *,
        ambient_floor: float = DEFAULT_AMBIENT_FLOOR,
        min_illumination: float = MIN_ILLUMINATION,
    ) -> None:
        self.calibration = calibration
        self.camera_size = camera_size
        self.ambient_floor = ambient_floor
        self.min_illumination = min_illumination
        projector_to_camera = (
            calibration.desk_to_projector().inverse().then(calibration.camera_to_desk().inverse())
        )
        self._projector_to_camera = np.asarray(projector_to_camera.as_list(), dtype=np.float64)

    def normalize(
        self, camera_frame: NDArray[np.uint8], projector_image: NDArray[np.uint8]
    ) -> NormalizedFrame:
        expected = (self.camera_size[1], self.camera_size[0])
        if camera_frame.shape[:2] != expected:
            raise ValueError(
                f"camera frame shape {camera_frame.shape[:2]} does not match {expected}"
            )

        illumination = np.asarray(
            cv2.warpPerspective(
                projector_image.astype(np.float64) / 255.0,
                self._projector_to_camera,
                self.camera_size,
                flags=cv2.INTER_LINEAR,
                borderValue=0.0,
            ),
            dtype=np.float64,
        )
        response = AMBIENT_RESPONSE + PROJECTED_RESPONSE * illumination
        reliable = response >= self.min_illumination + AMBIENT_RESPONSE

        observed = np.maximum(camera_frame.astype(np.float64) - self.ambient_floor, 0.0)
        albedo = np.zeros_like(observed)
        np.divide(observed, response * 255.0, out=albedo, where=reliable)
        albedo = np.clip(albedo, 0.0, 1.0)
        albedo[~reliable] = 0.0
        return NormalizedFrame(albedo=albedo, reliable=reliable, illumination=illumination)

    @staticmethod
    def reliable_fraction(frame: NormalizedFrame) -> float:
        return float(frame.reliable.mean())


def reliable_coverage(frame: NormalizedFrame, camera_polygon: NDArray[np.float64]) -> float:
    """How much of a camera-space polygon fell on pixels normalization trusts.

    `0.0` when the polygon covers no pixel at all — a region outside the frame is not
    reliably observed, and reporting a fraction over an empty mask would be an average of
    nothing. Marker confidence and the verification occlusion invariant both ask this
    question, so it is answered here rather than twice.
    """
    mask = np.zeros(frame.reliable.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [camera_polygon.round().astype(np.int32)], 1)
    covered = mask.astype(bool)
    if not covered.any():
        return 0.0
    return float(frame.reliable[covered].mean())
