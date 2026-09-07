"""Speech to text, as a seam.

The engine is an open item in the spec (§17), so this module defines the contract
and ships two implementations: `ScriptedSTT` for the suite, and `LocalSTT` for a
machine with the `voice` extra installed. The contract is narrow on purpose — an
array in, an `Utterance` out — because everything above it must work identically
whichever engine a desk ends up with.

`ScriptedSTT` raises when its script runs out rather than returning an empty
transcript. A test that silently transcribes silence proves nothing, and this is the
kind of fake that would otherwise make a whole pipeline test green by doing nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.models import SAMPLE_RATE_HZ, Utterance


class STTUnavailable(RuntimeError):
    """No speech-to-text engine on this machine, and the message says which extra."""


class ScriptExhausted(RuntimeError):
    """A scripted engine was asked for a transcript it was not given."""


@runtime_checkable
class SpeechToText(Protocol):
    @property
    def name(self) -> str: ...

    def transcribe(
        self, samples: NDArray[np.float32], *, sample_rate_hz: int, at_s: float
    ) -> Utterance: ...


def _utterance(text: str, *, confidence: float, engine: str, at_s: float, seconds: float) -> Utterance:
    return Utterance(
        # Speech is untrusted at the point it becomes text, not later. There is no
        # window in which a transcript is an ordinary string.
        text=UntrustedText(value=text, source=UntrustedSource.user_speech),
        confidence=confidence,
        started_at_s=at_s - seconds,
        ended_at_s=at_s,
        engine=engine,
    )


class ScriptedSTT:
    """Returns the next scripted line per call, and refuses to invent one."""

    def __init__(self, script: Sequence[str], *, confidence: float = 0.92) -> None:
        self._script = list(script)
        self._confidence = confidence
        self._index = 0

    @property
    def name(self) -> str:
        return "scripted"

    @property
    def remaining(self) -> int:
        return len(self._script) - self._index

    def transcribe(
        self, samples: NDArray[np.float32], *, sample_rate_hz: int = SAMPLE_RATE_HZ, at_s: float = 0.0
    ) -> Utterance:
        if self._index >= len(self._script):
            raise ScriptExhausted(
                "The scripted engine has no line left. A test that transcribes "
                "silence into success is the defect this refusal prevents."
            )
        text = self._script[self._index]
        self._index += 1
        return _utterance(
            text,
            confidence=self._confidence,
            engine=self.name,
            at_s=at_s,
            seconds=samples.shape[0] / max(1, sample_rate_hz),
        )


class LocalSTT:
    """Adapter for a local engine. Loads its model in the constructor, never at import."""

    def __init__(self, model_path: Path, *, language: str = "en") -> None:
        self._language = language
        try:
            from faster_whisper import WhisperModel  # deliberately not at module scope
        except ImportError as error:  # pragma: no cover - depends on the extra
            raise STTUnavailable(
                "No local speech-to-text engine is installed. Install the 'voice' "
                "extra (pip install '.[voice]')."
            ) from error
        if not model_path.exists():  # pragma: no cover - depends on the extra
            raise STTUnavailable(f"No speech model at {model_path}")
        self._model = WhisperModel(str(model_path))  # pragma: no cover - depends on the extra

    @property
    def name(self) -> str:
        return "faster-whisper-local"

    def transcribe(  # pragma: no cover - depends on the extra
        self, samples: NDArray[np.float32], *, sample_rate_hz: int = SAMPLE_RATE_HZ, at_s: float = 0.0
    ) -> Utterance:
        segments, _info = self._model.transcribe(samples, language=self._language)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return _utterance(
            text,
            confidence=0.0 if not text else 0.8,
            engine=self.name,
            at_s=at_s,
            seconds=samples.shape[0] / max(1, sample_rate_hz),
        )
