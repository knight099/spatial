"""The wake word: the gate between hearing and listening.

Before it fires, audio is energy in a ring buffer that overwrites itself. After it
fires, one utterance may be transcribed. That is the whole privacy contract, and it
is why this is a seam with a deterministic fake rather than a hard dependency: the
suite must prove the gate holds without downloading a keyword model.

A real engine goes behind `WakeWordDetector`. `KeywordWakeWord` imports it inside
`__init__` and raises `WakeWordUnavailable` naming the extra, so importing this
module on a machine with no voice extra installed still works.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from core.listen.models import AudioFrame


class WakeWordUnavailable(RuntimeError):
    """No wake-word engine on this machine, and the message says how to get one."""


@runtime_checkable
class WakeWordDetector(Protocol):
    @property
    def name(self) -> str: ...

    def update(self, frame: AudioFrame) -> bool:
        """`True` on the frame the keyword completes, once per arming."""
        ...

    def reset(self) -> None:
        """Re-arm, so the next keyword can fire."""
        ...


class FakeWakeWord:
    """Fires on a chosen frame index. Deterministic, for tests and for a desk with
    no engine installed: an operator can still use `/api/listen/text`."""

    def __init__(self, trigger_at_frame: int = 0) -> None:
        if trigger_at_frame < 0:
            raise ValueError("A frame index is not negative")
        self._trigger_at = trigger_at_frame
        self._seen = 0
        self._fired = False

    @property
    def name(self) -> str:
        return "fake-wake-word"

    def update(self, frame: AudioFrame) -> bool:
        index = self._seen
        self._seen += 1
        if self._fired or index != self._trigger_at:
            return False
        self._fired = True
        return True

    def reset(self) -> None:
        self._seen = 0
        self._fired = False


class KeywordWakeWord:
    """Adapter for a real keyword engine, constructed only when one is installed."""

    def __init__(self, keyword: str, *, sensitivity: float = 0.5) -> None:
        if not keyword.strip():
            raise ValueError("A wake word needs a keyword")
        self._keyword = keyword
        self._sensitivity = sensitivity
        try:
            import pvporcupine  # deliberately not at module scope
        except ImportError as error:  # pragma: no cover - depends on the extra
            raise WakeWordUnavailable(
                "No wake-word engine is installed. Install the 'voice' extra "
                "(pip install '.[voice]') or use POST /api/listen/text."
            ) from error
        self._engine = pvporcupine.create(  # pragma: no cover - depends on the extra
            keywords=[keyword], sensitivities=[sensitivity]
        )

    @property
    def name(self) -> str:
        return f"porcupine:{self._keyword}"

    def update(self, frame: AudioFrame) -> bool:  # pragma: no cover - depends on the extra
        scaled = (frame.samples * 32767.0).astype("int16")
        return bool(self._engine.process(scaled) >= 0)

    def reset(self) -> None:  # pragma: no cover - depends on the extra
        return None
