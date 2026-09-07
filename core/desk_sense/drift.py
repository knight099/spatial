"""Has the desk, camera or projector moved?

A short coded probe — four frames, cheap enough to run every few minutes — is
compared against where the current calibration says those blobs should land. The
discrepancy in desk millimetres is the drift.

Confidence matters more than the number. If too few blobs decode, the honest
answer is "I could not tell", not "the desk moved". A hand resting over the desk
would otherwise trigger a recalibration in the middle of someone's work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.calibration.models import PlanarCalibration
from core.desk_sense.autocal import CaptureFn
from core.desk_sense.decode import decode_observations
from core.desk_sense.patterns import PatternSequence, balanced_codes, blob_grid

DRIFT_WARN_MM = 3.0
DRIFT_RECALIBRATE_MM = 8.0
PROBE_STEPS = 4
MIN_CONFIDENT_BLOBS = 4

# A four-step code admits only six balanced patterns, so the probe uses six blobs
# spread across the grid and gives each one of those six. Truncating the twelve-step
# codes instead — the plan's first shape for this — collides: 35 blobs share 16
# possible four-bit prefixes, so several blobs blink identically and the decoder
# cannot say which one it is looking at. Six mutually distinct balanced four-codes
# differ in exactly two places, which centres to a correlation of zero: as clean a
# separation as the long sequence gets.
PROBE_MIN_CORRELATION = 0.4


@dataclass(frozen=True)
class DriftReport:
    drift_mm: float
    needs_recalibration: bool
    observed_count: int
    confident: bool


def _probe_sequence(projector_size: tuple[int, int], probe_steps: int) -> PatternSequence:
    codes = balanced_codes(probe_steps)
    if not codes:
        raise ValueError("probe_steps must allow at least one balanced code")
    centres = blob_grid(projector_size)
    # Evenly spaced across the grid, so the probe samples the whole desk rather than
    # one corner of it: drift is usually a rotation, which a clustered probe misses.
    stride = max(1, len(centres) // len(codes))
    chosen = tuple(centres[index * stride] for index in range(len(codes)))
    return PatternSequence(
        projector_size=projector_size,
        blob_centres=chosen,
        codes=codes,
    )


def check_drift(
    capture: CaptureFn,
    calibration: PlanarCalibration,
    projector_size: tuple[int, int],
    *,
    probe_steps: int = PROBE_STEPS,
    recalibrate_above_mm: float = DRIFT_RECALIBRATE_MM,
) -> DriftReport:
    sequence = _probe_sequence(projector_size, probe_steps)
    frames = [capture(frame) for frame in sequence.frames()]
    # A short code has a weaker correlation margin; relax the acceptance
    # threshold accordingly rather than silently reporting zero observations.
    observations = decode_observations(frames, sequence, min_correlation=PROBE_MIN_CORRELATION)

    if len(observations) < MIN_CONFIDENT_BLOBS:
        return DriftReport(
            drift_mm=0.0,
            needs_recalibration=False,
            observed_count=len(observations),
            confident=False,
        )

    camera_to_desk = calibration.camera_to_desk()
    projector_to_desk = calibration.desk_to_projector().inverse()
    errors_mm = [
        float(
            np.hypot(
                *np.subtract(
                    camera_to_desk.apply(obs.camera_point),
                    projector_to_desk.apply(obs.projector_point),
                )
            )
        )
        * 1000.0
        for obs in observations
    ]
    drift_mm = float(np.median(errors_mm))
    return DriftReport(
        drift_mm=drift_mm,
        needs_recalibration=drift_mm > recalibrate_above_mm,
        observed_count=len(observations),
        confident=True,
    )
