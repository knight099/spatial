"""Stage 4 Task 3: the wake-word and speech-to-text seams.

Both real engines are behind the `voice` extra, which is not installed here — so the
"unavailable" paths are exercised for real rather than mocked, and the fakes are held
to being useless for cheating: a scripted engine that runs dry raises instead of
transcribing silence into a passing test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.do.untrusted import UntrustedSource
from core.listen.models import FRAME_SAMPLES, SAMPLE_RATE_HZ, AudioFrame
from core.listen.stt import (
    LocalSTT,
    ScriptedSTT,
    ScriptExhausted,
    SpeechToText,
    STTUnavailable,
)
from core.listen.wake import (
    FakeWakeWord,
    KeywordWakeWord,
    WakeWordDetector,
    WakeWordUnavailable,
)

LISTEN = Path(__file__).resolve().parent.parent / "core" / "listen"


def frame(index: int = 0) -> AudioFrame:
    return AudioFrame(samples=np.zeros(FRAME_SAMPLES, dtype=np.float32), t_s=index * 0.02)


def test_protocols_are_runtime_checkable() -> None:
    assert isinstance(ScriptedSTT(["next step"]), SpeechToText)
    assert isinstance(FakeWakeWord(), WakeWordDetector)
    assert not isinstance(object(), SpeechToText)


def test_fake_wake_word_triggers_exactly_once_per_arm() -> None:
    detector = FakeWakeWord(trigger_at_frame=2)
    fired = [detector.update(frame(index)) for index in range(6)]
    assert fired == [False, False, True, False, False, False]
    detector.reset()
    assert [detector.update(frame(index)) for index in range(4)] == [
        False,
        False,
        True,
        False,
    ]


def test_a_negative_trigger_frame_is_refused() -> None:
    with pytest.raises(ValueError, match="not negative"):
        FakeWakeWord(trigger_at_frame=-1)


def test_missing_voice_extra_raises_a_named_error_not_an_import_error() -> None:
    """The extra genuinely is not installed here, so this is the real path."""
    with pytest.raises(WakeWordUnavailable, match="voice"):
        KeywordWakeWord("spatial")
    with pytest.raises(STTUnavailable, match="voice"):
        LocalSTT(Path("/nonexistent/model.bin"))


def test_a_keyword_wake_word_needs_a_keyword() -> None:
    with pytest.raises(ValueError, match="keyword"):
        KeywordWakeWord("   ")


def test_scripted_stt_refuses_to_invent_transcripts() -> None:
    engine = ScriptedSTT(["next step"])
    samples = np.zeros(SAMPLE_RATE_HZ, dtype=np.float32)
    assert engine.remaining == 1
    engine.transcribe(samples, sample_rate_hz=SAMPLE_RATE_HZ, at_s=1.0)
    assert engine.remaining == 0
    with pytest.raises(ScriptExhausted, match="no line left"):
        engine.transcribe(samples, sample_rate_hz=SAMPLE_RATE_HZ, at_s=2.0)


def test_a_transcript_is_untrusted_speech_with_its_engine_and_window() -> None:
    engine = ScriptedSTT(["next step"], confidence=0.77)
    spoken = engine.transcribe(
        np.zeros(SAMPLE_RATE_HZ, dtype=np.float32), sample_rate_hz=SAMPLE_RATE_HZ, at_s=12.0
    )
    assert spoken.text.source is UntrustedSource.user_speech
    assert spoken.text.as_display_text() == "next step"
    assert spoken.engine == "scripted"
    assert spoken.confidence == pytest.approx(0.77)
    assert spoken.started_at_s == pytest.approx(11.0)
    assert spoken.ended_at_s == pytest.approx(12.0)
    assert spoken.duration_s == pytest.approx(1.0)


def test_transcribe_receives_a_copy_not_the_live_buffer() -> None:
    """The engine may hold its input; the buffer must not be the thing it holds."""
    from core.listen.buffer import RingBuffer

    buffer = RingBuffer(seconds=0.02)
    buffer.push(AudioFrame(samples=np.full(FRAME_SAMPLES, 0.3, dtype=np.float32), t_s=0.0))
    handed = buffer.snapshot()
    engine = ScriptedSTT(["stop"])
    engine.transcribe(handed, sample_rate_hz=SAMPLE_RATE_HZ, at_s=1.0)
    handed[0] = -0.9
    assert buffer.snapshot()[0] == pytest.approx(0.3)


def test_no_engine_is_constructed_at_import_time() -> None:
    """A model download at import breaks the suite and the industrial build."""
    for module in sorted(LISTEN.glob("*.py")):
        source = module.read_text(encoding="utf-8")
        for line in source.splitlines():
            for engine in ("LocalSTT(", "KeywordWakeWord(", "LocalSpeaker("):
                # A module-level call has no indentation in front of it.
                assert not line.startswith(engine), f"{module.name}: {line}"


def test_the_real_engines_import_their_dependency_inside_the_constructor() -> None:
    for name in ("wake.py", "stt.py"):
        source = (LISTEN / name).read_text(encoding="utf-8")
        for line in source.splitlines():
            if line.lstrip().startswith(("import pvporcupine", "from faster_whisper")):
                assert line.startswith("        "), f"{name}: {line}"
