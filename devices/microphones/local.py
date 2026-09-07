"""A local microphone, framed the way the listen pipeline expects.

Three rules shape this module.

Audio is never persisted (spec §9), so the only place a sample lives is a bounded
deque that overwrites itself — the same discipline `core.listen.buffer.RingBuffer`
applies one layer up, and `tests/test_stage5_95_microphone.py` walks this package with
`ast` to assert it, exactly as `tests/test_stage4_architecture.py` walks `core/listen/`.

The capture callback runs on the audio driver's thread, so `submit` does the least
possible work: validate, split into 20 ms frames, count what would not fit, return. It
never blocks, never allocates unboundedly and never calls back into the pipeline —
draining is the perception loop's job, on its own thread, at its own rate.

The engine is imported inside `start`, so importing this module on a machine with no
`voice` extra works. That is what makes the arithmetic above testable with no
microphone attached, which is where every bug in a framing adapter actually lives.
"""

from __future__ import annotations

from collections import deque
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from core.listen.models import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE_HZ, AudioFrame

_FRAME_S = FRAME_MS / 1000.0


class MicrophoneUnavailable(RuntimeError):
    """No capture device or no engine, and the message says which."""


class LocalMicrophone:
    """Frames from a capture device, bounded, drained by the perception loop.

    `dropped` and `accepted` are the two numbers that make a silent desk diagnosable:
    accepted rising with dropped at zero is a working microphone, both rising is a
    drain that cannot keep up, and both at zero is a device nobody is speaking into.
    """

    def __init__(self, capacity_frames: int, device: str | None = None) -> None:
        if capacity_frames <= 0:
            raise ValueError("A queue that holds no frames cannot hear anything")
        self._frames: deque[AudioFrame] = deque(maxlen=capacity_frames)
        self._device = device
        self._pending: list[NDArray[np.float32]] = []
        self._pending_count = 0
        # The arrival time of the *first* sample still held. A frame is stamped from
        # when its first sample arrived, not its last: a wake word is looked for at the
        # start of a frame, and stamping from the end would place every utterance 20 ms
        # later than it happened.
        self._pending_t_s: float | None = None
        self._stream: object | None = None
        self.accepted = 0
        self.dropped = 0

    @property
    def name(self) -> str:
        return f"local:{self._device}" if self._device is not None else "local:default"

    @property
    def capacity_frames(self) -> int:
        maxlen = self._frames.maxlen
        # `maxlen` is `int | None` on a `deque`, but never `None` on this one: the
        # constructor refuses a non-positive capacity and passes it unconditionally.
        return 0 if maxlen is None else maxlen

    def submit(self, samples: NDArray[np.float32], t_s: float) -> int:
        """Take a chunk of mono float32 audio. Returns whole frames produced.

        Validation happens before any state is touched, so a misconfigured driver
        leaves the queue and both counters exactly as they were — a rejected chunk
        must not read as accepted audio that happened to be dropped.
        """
        if samples.dtype != np.float32:
            raise ValueError(f"Capture is float32, not {samples.dtype}")
        if samples.ndim != 1:
            raise ValueError(f"Capture is mono, so one-dimensional, not {samples.ndim}")
        if samples.size and float(np.max(np.abs(samples))) > 1.0:
            raise ValueError("Capture is clipping; a scaled sample is a changed measurement")

        if self._pending_t_s is None:
            self._pending_t_s = t_s
        self._pending.append(samples)
        self._pending_count += int(samples.shape[0])

        produced = 0
        while self._pending_count >= FRAME_SAMPLES:
            joined = np.concatenate(self._pending) if len(self._pending) > 1 else self._pending[0]
            remainder = joined[FRAME_SAMPLES:]
            if len(self._frames) == self.capacity_frames:
                # The deque overwrites in place; count it, because a drain that cannot
                # keep up must be visible as lost audio rather than as latency.
                self.dropped += 1
            self._frames.append(
                AudioFrame(samples=joined[:FRAME_SAMPLES].copy(), t_s=self._pending_t_s)
            )
            self._pending = [remainder] if remainder.size else []
            self._pending_count = int(remainder.shape[0])
            self._pending_t_s += _FRAME_S
            produced += 1

        if self._pending_count == 0:
            self._pending_t_s = None
        self.accepted += produced
        return produced

    def drain(self) -> list[AudioFrame]:
        """Everything held, oldest first, and nothing twice."""
        drained = list(self._frames)
        self._frames.clear()
        return drained

    def start(self) -> None:
        """Open the capture stream, or say why there is none."""
        try:
            import sounddevice  # deliberately not at module scope
        except ImportError as error:  # pragma: no cover - depends on the extra
            raise MicrophoneUnavailable(
                "No microphone engine: install the 'voice' extra for sounddevice"
            ) from error

        def _callback(
            indata: NDArray[np.float32], frames: int, time_info: object, status: object
        ) -> None:  # pragma: no cover - driver thread, exercised on the bench
            self.submit(np.asarray(indata[:, 0], dtype=np.float32), t_s=monotonic())

        try:
            stream = sounddevice.InputStream(
                samplerate=SAMPLE_RATE_HZ,
                channels=1,
                dtype="float32",
                blocksize=FRAME_SAMPLES,
                device=self._device,
                callback=_callback,
            )
            stream.start()
        except Exception as error:  # pragma: no cover - hardware
            raise MicrophoneUnavailable(f"Could not open {self.name}: {error}") from error
        self._stream = stream

    def stop(self) -> None:
        """Close the stream if one was opened. Safe to call twice."""
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        for method in ("stop", "close"):  # pragma: no cover - hardware
            action = getattr(stream, method, None)
            if callable(action):
                action()


__all__ = ["LocalMicrophone", "MicrophoneUnavailable"]
