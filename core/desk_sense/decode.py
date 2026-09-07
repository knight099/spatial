"""Decode temporally coded blobs out of a camera frame stack.

For every pixel, build the time series of its brightness across the sequence and
correlate it against each blob's known code. A pixel lit by our projector's blob
matches that blob's code and nothing else; ambient light is constant and
correlates to ~0 once the series is mean-centred.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from core.desk_sense.patterns import PatternSequence

MIN_CORRELATION = 0.55

# Pixels within this fraction of the correlation peak form the blob's footprint for
# the sub-pixel centroid. Tighter and a single noisy pixel decides the centre.
PEAK_FOOTPRINT_FRAC = 0.85


@dataclass(frozen=True)
class BlobObservation:
    projector_point: tuple[float, float]
    camera_point: tuple[float, float]
    correlation: float


def _stack(
    frames: Sequence[NDArray[np.uint8]], sequence: PatternSequence
) -> NDArray[np.float64]:
    if len(frames) != sequence.length:
        raise ValueError(f"expected {sequence.length} camera frames, received {len(frames)}")
    first = frames[0].shape
    if any(frame.shape != first for frame in frames):
        raise ValueError("all camera frames must share one shape")
    stack = np.stack([frame.astype(np.float64) for frame in frames], axis=0)
    centred: NDArray[np.float64] = stack - stack.mean(axis=0, keepdims=True)
    return centred


def decode_observations(
    frames: Sequence[NDArray[np.uint8]],
    sequence: PatternSequence,
    *,
    min_correlation: float = MIN_CORRELATION,
) -> tuple[BlobObservation, ...]:
    centred = _stack(frames, sequence)
    norms = np.linalg.norm(centred, axis=0)
    norms[norms < 1e-6] = np.inf  # constant pixels can never correlate

    observations: list[BlobObservation] = []
    for index, projector_point in enumerate(sequence.blob_centres):
        code = np.asarray(sequence.codes[index], dtype=np.float64)
        code -= code.mean()
        code_norm = float(np.linalg.norm(code))
        if code_norm < 1e-9:
            continue
        correlation = np.tensordot(code, centred, axes=(0, 0)) / (code_norm * norms)
        correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)

        peak = float(correlation.max())
        if peak < min_correlation:
            continue
        # Sub-pixel centre: intensity-weighted centroid over the correlated region.
        mask = (correlation >= peak * PEAK_FOOTPRINT_FRAC).astype(np.uint8)
        moments = cv2.moments(mask * correlation.clip(min=0.0))
        if moments["m00"] <= 0.0:
            continue
        camera_point = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        observations.append(
            BlobObservation(
                projector_point=projector_point,
                camera_point=camera_point,
                correlation=peak,
            )
        )
    return tuple(observations)
