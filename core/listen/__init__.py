"""Listening without recording.

Audio enters a bounded ring buffer that overwrites itself and never reaches disk.
Text leaves it: a transcript, and only ever as `UntrustedText` — a person speaking
in a workshop is an input to the desk, not an authority over it.

Nothing here decides anything. A phrase either matches a fixed table, in which case
the request goes to `DoGateway` like any other, or it does not, in which case a
bounded model turn may propose a request the gateway is still free to refuse.
"""

from __future__ import annotations

from core.listen.buffer import RingBuffer
from core.listen.models import (
    BUFFER_SECONDS,
    FRAME_MS,
    SAMPLE_RATE_HZ,
    AudioFrame,
    ListenState,
    Utterance,
)

__all__ = [
    "BUFFER_SECONDS",
    "FRAME_MS",
    "SAMPLE_RATE_HZ",
    "AudioFrame",
    "ListenState",
    "RingBuffer",
    "Utterance",
]
