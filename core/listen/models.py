"""What the listener passes around.

Two frozen models and a state enum. `AudioFrame` validates hard — dtype, shape and
range — because every downstream stage assumes mono float32 at one rate, and a
silently resampled or clipped frame is a bug that only shows up as "the wake word
stopped working in the afternoon".

`Utterance.text` is `UntrustedText`. Speech is the least trustworthy input on a
factory floor: anybody near the bench can produce it, and `UntrustedSource` already
has a name for it. Typing it `str` would let a transcript be interpolated into a
prompt or a decision by accident, which is the whole failure `core.do.untrusted`
exists to make impossible.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.do.untrusted import UntrustedText

SAMPLE_RATE_HZ = 16_000
FRAME_MS = 20
BUFFER_SECONDS = 1.0

FRAME_SAMPLES = SAMPLE_RATE_HZ * FRAME_MS // 1000


class ListenState(StrEnum):
    """Where a turn is. `muted` is not `idle`: a hardware mute is a state an
    operator chose, and coming back from it needs a deliberate phrase."""

    idle = "idle"
    armed = "armed"
    capturing = "capturing"
    thinking = "thinking"
    speaking = "speaking"
    muted = "muted"


class AudioFrame(BaseModel):
    """One 20 ms frame of mono float32 audio, in `[-1, 1]`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    samples: NDArray[np.float32]
    t_s: float

    @field_validator("samples")
    @classmethod
    def _check_samples(cls, value: NDArray[np.float32]) -> NDArray[np.float32]:
        if value.dtype != np.float32:
            raise ValueError(f"Audio frames are float32, not {value.dtype}")
        if value.ndim != 1:
            raise ValueError(f"Audio frames are mono, so one-dimensional, not {value.ndim}")
        if value.shape[0] != FRAME_SAMPLES:
            raise ValueError(
                f"A {FRAME_MS} ms frame at {SAMPLE_RATE_HZ} Hz is "
                f"{FRAME_SAMPLES} samples, not {value.shape[0]}"
            )
        if value.size and (float(np.max(np.abs(value))) > 1.0):
            raise ValueError("Audio samples are normalised to [-1, 1]")
        return value


class Utterance(BaseModel):
    """A transcript, with the engine that produced it and the window it covers."""

    model_config = ConfigDict(frozen=True)

    text: UntrustedText
    confidence: float = Field(ge=0.0, le=1.0)
    started_at_s: float
    ended_at_s: float
    engine: str = Field(min_length=1)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.ended_at_s - self.started_at_s)
