"""Saying something back.

The desk has no monitor, so a reply that is only projected is a reply an operator
with their head under a fixture cannot read. Speech is the fallback channel, and it
is a seam for the same reason the wake word and the transcriber are: a suite that
needs a voice installed to prove the pipeline routes is a suite nobody runs.

`RecordingSpeaker` keeps what it was asked to say so a test can assert the desk
actually answered. `LocalSpeaker` imports its engine inside `__init__`, so importing
this module on a machine with no `voice` extra works.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class SpeakerUnavailable(RuntimeError):
    """No text-to-speech engine on this machine, and the message says which extra."""


@runtime_checkable
class Speaker(Protocol):
    @property
    def name(self) -> str: ...

    async def say(self, text: str) -> None: ...

    async def stop(self) -> None: ...


class RecordingSpeaker:
    """Remembers every line, and forgets nothing quietly."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stops = 0

    @property
    def name(self) -> str:
        return "recording"

    @property
    def last(self) -> str | None:
        return self.spoken[-1] if self.spoken else None

    async def say(self, text: str) -> None:
        self.spoken.append(text)

    async def stop(self) -> None:
        self.stops += 1


class LocalSpeaker:
    """Adapter for an offline engine. No audio leaves the machine to produce speech."""

    def __init__(self, *, rate: int = 175) -> None:
        try:
            import pyttsx3  # deliberately not at module scope
        except ImportError as error:  # pragma: no cover - depends on the extra
            raise SpeakerUnavailable(
                "No speech engine is installed. Install the 'voice' extra "
                "(pip install '.[voice]'); replies are still projected without it."
            ) from error
        self._engine = pyttsx3.init()  # pragma: no cover - depends on the extra
        self._engine.setProperty("rate", rate)  # pragma: no cover - depends on the extra

    @property
    def name(self) -> str:
        return "pyttsx3-local"

    async def say(self, text: str) -> None:  # pragma: no cover - depends on the extra
        self._engine.say(text)
        self._engine.runAndWait()

    async def stop(self) -> None:  # pragma: no cover - depends on the extra
        self._engine.stop()
