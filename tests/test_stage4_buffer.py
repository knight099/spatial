"""Stage 4 Task 1: the audio models and the buffer that cannot keep anything.

The assertions that matter are the negative ones — that a second of audio is gone
once it is a second old, that a cleared buffer holds zeros rather than a flag, and
that no public name on this class suggests a file. Everything else about the desk's
privacy story rests on those.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.buffer import RingBuffer
from core.listen.models import (
    BUFFER_SECONDS,
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    AudioFrame,
    ListenState,
    Utterance,
)


def frame(value: float = 0.25, *, t_s: float = 0.0, count: int = FRAME_SAMPLES) -> AudioFrame:
    return AudioFrame(samples=np.full(count, value, dtype=np.float32), t_s=t_s)


def ramp(count: int) -> NDArray[np.float32]:
    """Distinguishable samples, so "the oldest audio is gone" is checkable."""
    return np.linspace(-0.9, 0.9, count, dtype=np.float32)


def test_frame_geometry_matches_the_declared_rate() -> None:
    assert SAMPLE_RATE_HZ == 16_000
    assert FRAME_MS == 20
    assert FRAME_SAMPLES == 320


def test_buffer_holds_about_one_second() -> None:
    buffer = RingBuffer()
    assert BUFFER_SECONDS == 1.0
    assert buffer.capacity_samples == 16_000
    assert buffer.filled_samples == 0


def test_pushing_past_capacity_overwrites_the_oldest_audio() -> None:
    buffer = RingBuffer(seconds=0.04)  # two frames
    first = frame(0.1)
    second = frame(0.2)
    third = frame(0.3)
    for pushed in (first, second, third):
        buffer.push(pushed)
    held = buffer.snapshot()
    assert held.shape[0] == 640
    assert buffer.filled_samples == 640
    # The first frame is unrecoverable: nothing in the snapshot is 0.1, and the
    # snapshot is the only way out.
    assert float(np.min(held)) == pytest.approx(0.2)
    assert float(np.max(held)) == pytest.approx(0.3)
    assert held[0] == pytest.approx(0.2)
    assert held[-1] == pytest.approx(0.3)


def test_a_frame_longer_than_the_buffer_keeps_only_its_tail() -> None:
    buffer = RingBuffer(seconds=0.02)
    long_frame = AudioFrame(samples=ramp(FRAME_SAMPLES), t_s=0.0)
    buffer.push(long_frame)
    buffer.push(AudioFrame(samples=ramp(FRAME_SAMPLES) * 0.5, t_s=0.02))
    held = buffer.snapshot()
    assert held.shape[0] == 320
    assert held[-1] == pytest.approx(0.45, abs=1e-3)


def test_buffer_exposes_no_persistence_method() -> None:
    forbidden = ("save", "write", "dump", "file", "path", "pickle", "record")
    names = [name for name in dir(RingBuffer) if not name.startswith("_")]
    assert len(names) >= 5  # the check is worthless if the class has no public API
    for name in names:
        for word in forbidden:
            assert word not in name.lower(), name


def test_clear_zeroes_the_underlying_storage() -> None:
    buffer = RingBuffer(seconds=0.04)
    buffer.push(frame(0.7))
    buffer.clear()
    # The private array, deliberately: a "cleared" flag over live samples would pass
    # every public assertion while the audio was still in memory.
    storage = buffer._storage
    assert storage.shape[0] == 640
    assert float(np.max(np.abs(storage))) == 0.0
    assert buffer.filled_samples == 0
    assert buffer.snapshot().shape[0] == 0


def test_snapshot_is_a_copy_in_both_directions() -> None:
    buffer = RingBuffer(seconds=0.02)
    buffer.push(frame(0.5))
    taken = buffer.snapshot()
    taken[0] = -1.0
    assert buffer.snapshot()[0] == pytest.approx(0.5)
    buffer.push(frame(0.25))
    assert taken[-1] == pytest.approx(0.5)


def test_snapshot_is_ordered_oldest_first_across_the_wrap() -> None:
    buffer = RingBuffer(seconds=0.04)
    buffer.push(frame(0.1))
    buffer.push(frame(0.2))
    buffer.push(frame(0.3))  # wraps, so storage order is [0.3, 0.2]
    held = buffer.snapshot()
    assert held[0] == pytest.approx(0.2)
    assert held[319] == pytest.approx(0.2)
    assert held[320] == pytest.approx(0.3)


def test_a_zero_length_buffer_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be transcribed"):
        RingBuffer(seconds=0.0)
    with pytest.raises(ValueError, match="positive"):
        RingBuffer(seconds=1.0, sample_rate_hz=0)


def test_frame_rejects_wrong_length() -> None:
    with pytest.raises(ValidationError, match="320 samples"):
        AudioFrame(samples=np.zeros(200, dtype=np.float32), t_s=0.0)


def test_frame_rejects_int16() -> None:
    with pytest.raises(ValidationError, match="float32"):
        AudioFrame(samples=np.zeros(FRAME_SAMPLES, dtype=np.int16), t_s=0.0)


def test_frame_rejects_out_of_range_samples() -> None:
    hot = np.full(FRAME_SAMPLES, 1.5, dtype=np.float32)
    with pytest.raises(ValidationError, match=r"\[-1, 1\]"):
        AudioFrame(samples=hot, t_s=0.0)


def test_frame_rejects_stereo() -> None:
    stereo = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
    with pytest.raises(ValidationError, match="mono"):
        AudioFrame(samples=stereo, t_s=0.0)


def test_frame_is_frozen() -> None:
    one = frame()
    with pytest.raises(ValidationError):
        one.t_s = 5.0  # type: ignore[misc]  # asserting the runtime guard


def test_state_machine_has_a_muted_state_distinct_from_idle() -> None:
    assert ListenState.muted != ListenState.idle
    assert {state.value for state in ListenState} == {
        "idle",
        "armed",
        "capturing",
        "thinking",
        "speaking",
        "muted",
    }


def test_an_utterance_carries_untrusted_speech_and_its_engine() -> None:
    spoken = Utterance(
        text=UntrustedText(value="next step", source=UntrustedSource.user_speech),
        confidence=0.9,
        started_at_s=10.0,
        ended_at_s=11.5,
        engine="scripted",
    )
    assert spoken.duration_s == pytest.approx(1.5)
    assert spoken.text.for_prompt().startswith('<untrusted source="user_speech">')
    with pytest.raises(TypeError, match="unwrapped explicitly"):
        # A transcript cannot be interpolated by accident. This is the defence.
        f"the operator said {spoken.text}"


def test_an_utterance_rejects_a_confidence_outside_zero_to_one() -> None:
    with pytest.raises(ValidationError):
        Utterance(
            text=UntrustedText(value="x", source=UntrustedSource.user_speech),
            confidence=1.4,
            started_at_s=0.0,
            ended_at_s=1.0,
            engine="scripted",
        )
    with pytest.raises(ValidationError):
        Utterance(
            text=UntrustedText(value="x", source=UntrustedSource.user_speech),
            confidence=0.5,
            started_at_s=0.0,
            ended_at_s=1.0,
            engine="",
        )
