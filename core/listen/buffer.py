"""A bounded, overwriting audio buffer with no path to disk.

The desk listens continuously and remembers about a second. That is enough for an
STT engine to transcribe an utterance and far too little to be a recording. The
guarantee is structural rather than a policy: this class has no method that writes
anywhere, `snapshot` returns a copy, and `clear` zero-fills the storage instead of
setting a flag over samples that are still there.

`tests/test_stage4_architecture.py` asserts nothing in `core/listen/` opens a file
or imports `wave`, `soundfile` or `pickle`, so a later convenience method cannot
quietly turn the desk into a microphone that keeps things.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from core.listen.models import BUFFER_SECONDS, SAMPLE_RATE_HZ, AudioFrame


class RingBuffer:
    """The last `seconds` of audio, and nothing older."""

    def __init__(
        self, seconds: float = BUFFER_SECONDS, sample_rate_hz: int = SAMPLE_RATE_HZ
    ) -> None:
        if seconds <= 0.0:
            raise ValueError("A buffer that holds no audio cannot be transcribed")
        if sample_rate_hz <= 0:
            raise ValueError("A sample rate must be positive")
        self._capacity = round(seconds * sample_rate_hz)
        self._sample_rate_hz = sample_rate_hz
        self._storage: NDArray[np.float32] = np.zeros(self._capacity, dtype=np.float32)
        self._write = 0
        self._filled = 0

    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def filled_samples(self) -> int:
        return self._filled

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    def push(self, frame: AudioFrame) -> None:
        """Append a frame, overwriting the oldest audio when full."""
        samples = frame.samples
        count = samples.shape[0]
        if count >= self._capacity:
            # A frame longer than the whole buffer keeps only its tail, which is what
            # "the last second" means when the frame is the last second.
            self._storage[:] = samples[-self._capacity :]
            self._write = 0
            self._filled = self._capacity
            return
        end = self._write + count
        if end <= self._capacity:
            self._storage[self._write : end] = samples
        else:
            split = self._capacity - self._write
            self._storage[self._write :] = samples[:split]
            self._storage[: count - split] = samples[split:]
        self._write = end % self._capacity
        self._filled = min(self._capacity, self._filled + count)

    def snapshot(self) -> NDArray[np.float32]:
        """A copy of what is held, oldest first. The only way audio leaves here."""
        if self._filled < self._capacity:
            return np.array(self._storage[: self._filled], dtype=np.float32)
        return np.concatenate(
            (
                np.array(self._storage[self._write :], dtype=np.float32),
                np.array(self._storage[: self._write], dtype=np.float32),
            )
        )

    def clear(self) -> None:
        """Zero the storage in place, so nothing survives as stale samples."""
        self._storage[:] = 0.0
        self._write = 0
        self._filled = 0
