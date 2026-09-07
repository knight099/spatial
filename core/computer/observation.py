"""Which observation a coordinate was read from, and whether it still holds.

Two numbers, and they answer different questions. `version` answers *has what I
am looking at changed*, and moves by exactly one when it has. `content_hash`
answers *which image was it*, and is what makes "unchanged" a measurement rather
than a guess about elapsed time.

Adapted from OpenClaw's `ComputerContextEpoch` / `COMPUTER_STALE_OBSERVATION`
(MIT, Copyright (c) 2026 OpenClaw Foundation) — the design, not the code; see
`THIRD_PARTY_NOTICES.md` (catalogue item `A1`). One difference
is recorded there and matters here: OpenClaw digests the image *it delivered to
the model*. This digests the frame the desk grabbed, which is correct while no
frame reaches a model. If one ever does, the hash must move to the delivered
bytes, or a re-encoding could change what the model saw without moving the hash.

The versioner's shape is `core.agent.context.ContextVersioner`'s, deliberately
re-implemented rather than imported: `core/computer/` may not import `core.agent`,
and `tests/test_stage10_architecture.py` pins this package's imports.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

STALE_OBSERVATION = "REFUSE: STALE_OBSERVATION"


class StaleObservation(StrEnum):
    """Why a quoted observation cannot authorise a coordinate."""

    never_observed = "never_observed"
    superseded = "superseded"


class ObservationSource(Protocol):
    """Whatever holds the newest observation of the screen being driven."""

    def current_version(self) -> int | None:
        """The newest version, or `None` if this screen has never been described."""


class ScreenVersioner:
    """One counter per screen. Mutable, so it lives on a runtime, never at module scope."""

    def __init__(self) -> None:
        self._version = 0
        self._content_hash: str | None = None

    @property
    def current(self) -> int:
        return self._version

    def current_version(self) -> int | None:
        """The newest version, or `None` if this screen has never been described."""
        return None if self._version == 0 else self._version

    def next(self, content_hash: str | None) -> int:
        """The version for an observation whose content digests to `content_hash`.

        An identical digest returns the same version: a still screen must not
        invalidate a coordinate a caller already holds. A `None` digest always
        moves it — we could not identify what we saw, so we cannot claim it is
        what we saw last time.
        """
        if content_hash is None or content_hash != self._content_hash:
            self._version += 1
            self._content_hash = content_hash
        return self._version


def observation_fresh(quoted: int, current: int | None) -> str | None:
    """`None` when a coordinate quoted against `quoted` may still actuate.

    A quoted version *ahead* of the desk's own is refused rather than trusted: it
    is a caller holding a number this station never issued.
    """
    if current is None:
        return f"{STALE_OBSERVATION} ({StaleObservation.never_observed.value})"
    if quoted != current:
        return (
            f"{STALE_OBSERVATION} ({StaleObservation.superseded.value}): "
            f"the click quotes observation {quoted}, the screen is at {current}"
        )
    return None


__all__ = [
    "STALE_OBSERVATION",
    "ObservationSource",
    "ScreenVersioner",
    "StaleObservation",
    "observation_fresh",
]
