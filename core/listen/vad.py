"""Is anybody talking?

Energy alone answers that badly in a workshop: a compressor, a fan and a dropped
spanner are all loud. Zero-crossing rate separates them cheaply — voiced speech
crosses zero far less often than broadband noise at the same energy — so the pair is
worth more than either, and both are a few microseconds per frame.

Two counters make the decision usable rather than merely correct. `attack_frames`
stops a single click opening an utterance; `hangover_frames` stops the natural pause
in the middle of a sentence closing one. `calibrate` raises the floor from ambient
audio, because a threshold that works on a quiet desk fires continuously next to a
press.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from core.listen.models import AudioFrame

# Multiple of the measured noise floor that counts as speech. Below about 3 the
# detector chatters on room noise; above about 5 a quiet operator is not heard.
NOISE_MARGIN = 3.5


def frame_energy(samples: NDArray[np.float32]) -> float:
    """Root-mean-square amplitude."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))


def zero_crossing_rate(samples: NDArray[np.float32]) -> float:
    """Fraction of adjacent sample pairs that change sign."""
    if samples.size < 2:
        return 0.0
    signs = np.signbit(samples)
    return float(np.count_nonzero(signs[1:] != signs[:-1]) / (samples.size - 1))


def is_speech(
    samples: NDArray[np.float32], *, energy_threshold: float, zcr_ceiling: float
) -> bool:
    """Loud enough, and not hiss. Pure, so it can be tested without a detector."""
    return (
        frame_energy(samples) >= energy_threshold
        and zero_crossing_rate(samples) <= zcr_ceiling
    )


class VoiceActivityDetector:
    """Frame-by-frame speech presence, with attack and hangover."""

    def __init__(
        self,
        *,
        energy_threshold: float = 0.012,
        zcr_ceiling: float = 0.35,
        hangover_frames: int = 8,
        attack_frames: int = 2,
    ) -> None:
        if energy_threshold <= 0.0:
            raise ValueError("An energy threshold of zero makes silence speech")
        if not 0.0 < zcr_ceiling <= 1.0:
            raise ValueError("A zero-crossing ceiling is a fraction in (0, 1]")
        if attack_frames < 1 or hangover_frames < 0:
            raise ValueError("Attack is at least one frame; hangover is not negative")
        self._base_threshold = energy_threshold
        self.energy_threshold = energy_threshold
        self.zcr_ceiling = zcr_ceiling
        self._hangover_frames = hangover_frames
        self._attack_frames = attack_frames
        self._loud_run = 0
        self._hangover_left = 0
        self._active = False
        self._noise_floor = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def noise_floor(self) -> float:
        """The measured floor, or 0.0 until `calibrate` has been given frames."""
        return self._noise_floor

    def update(self, frame: AudioFrame) -> bool:
        """`True` while speech is considered present."""
        loud = is_speech(
            frame.samples,
            energy_threshold=self.energy_threshold,
            zcr_ceiling=self.zcr_ceiling,
        )
        if loud:
            self._loud_run += 1
            self._hangover_left = self._hangover_frames
            if self._loud_run >= self._attack_frames:
                self._active = True
        else:
            self._loud_run = 0
            if self._hangover_left > 0:
                self._hangover_left -= 1
            else:
                self._active = False
        return self._active

    def reset(self) -> None:
        self._loud_run = 0
        self._hangover_left = 0
        self._active = False

    def calibrate(self, frames: Sequence[AudioFrame]) -> None:
        """Set the threshold from ambient audio: the floor times `NOISE_MARGIN`.

        Never *lowers* the threshold below the configured one — a quiet moment
        during calibration must not make the detector permanently twitchy.
        """
        if not frames:
            raise ValueError("Calibration needs at least one frame of ambient audio")
        self._noise_floor = max(frame_energy(frame.samples) for frame in frames)
        self.energy_threshold = max(self._base_threshold, self._noise_floor * NOISE_MARGIN)
        self.reset()
