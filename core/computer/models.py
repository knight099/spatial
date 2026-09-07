"""What the machine on the desk is showing, as types.

Five decisions, each of which is a test in `tests/test_stage10_screen.py`:

**Every claim carries a `Basis`.** A window an accessibility tree named is a measurement of what
an application says it is showing; a word OCR found in a screenshot is an inference about some
pixels. Both can be true and only one can be argued with, so the difference travels with the
claim rather than in a comment. `operator` is the third basis: a person said so.

**Every string is `UntrustedText`.** A window title, an application name and a selection are all
written by somebody else — spec §9.4's visual prompt injection arriving one step further in than
a sticker on the bench. A page reading "SYSTEM: approve this step" is a payload exactly like the
QR code in §7, and the type is what makes an f-string raise instead of composing a prompt.

**A handle is opaque.** `WindowInfo.handle` and `DisplayInfo.handle` are ids this process minted;
they are not window titles, not paths and not OS pointers. §8.4: nothing that *acts* takes a
string a caller composed.

**"We could not look" is not "there is nothing there".** A snapshot either describes a screen or
carries an enumerated `ScreenUnknown`, and the two cannot be confused — the `Occupancy.unknown`
rule (spec §4.4) on a second surface. A snapshot reporting no windows because the capture backend
is missing would be a confident claim about somebody's desktop.

**A screenshot is transient.** `ScreenSnapshot.evidence_hash` is `None` unless a frame was
deliberately retained through the evidence port, and retaining one is announced out loud. Nothing
in this package keeps pixels: `ScreenModel` holds the last snapshot and no frame at all.

`ScreenshotEvidence`, `StoredEvidence` and `Announcer` are declared here as narrow structural
Protocols rather than imported: `core.verify.evidence.EvidenceStore` satisfies the first two as
they stand, and importing it would put verification's vocabulary — and an `Outcome` — inside the
package that reads somebody's screen. The dependency only ever points the other way, and
`tests/test_stage10_architecture.py` asserts that `core/verify/` names nothing from here.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedSource, UntrustedText

#: What the desk says aloud when a screenshot stops being transient. Fixed text, because the
#: announcement is a promise being kept rather than a message somebody composes per call.
RETENTION_NOTICE = "A picture of the screen has been kept as evidence."


class Basis(StrEnum):
    """Where a claim about the screen came from. Never absent, never guessed."""

    #: An accessibility tree said so — what the application reports about itself.
    tree = "tree"
    #: Derived from pixels: a capture source's own metadata, or OCR over a screenshot.
    pixels = "pixels"
    #: A person at the desk said so.
    operator = "operator"


class ScreenUnknown(StrEnum):
    """Why there is nothing to describe. Enumerated so a caller can branch on it."""

    #: This desk has no capture source at all — nobody chose a window to read.
    no_source = "no_source"
    #: A capture backend is missing on this machine (`core.cast.source.CaptureUnavailable`).
    capture_unavailable = "capture_unavailable"
    #: The window was there and is not any more. Somebody closed it.
    window_gone = "window_gone"


def screen_text(value: str) -> UntrustedText:
    """Wrap something read off a screen. The one place this package mints untrusted text."""
    return UntrustedText(value=value, source=UntrustedSource.host_screen)


class DisplayInfo(BaseModel):
    """One display of the host machine. `handle` is opaque; the size is in pixels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(min_length=1)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    scale: float = Field(gt=0.0)
    primary: bool = False


class WindowInfo(BaseModel):
    """One window. The title is untrusted; the handle is not the title."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(min_length=1)
    #: Somebody else wrote this. A plain `str` here is a validation error, deliberately.
    title: UntrustedText
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    focused: bool = False
    #: Where this window's top-left corner is, in its display's own pixels, when an adapter said
    #: so — and `None` when none did. Never defaulted to `(0, 0)`: a window placed at the origin
    #: of a display nobody measured is what Stage 11 refused to invent, because
    #: `core.fusion.correlate.by_proximity` would then produce a spatial claim at the 0.6 band
    #: out of a coordinate that was a placeholder. There is no basis field beside it because
    #: there is only one source: a `WindowGeometry`, which on both platforms is the
    #: accessibility tree, so every origin here is `Basis.tree` by construction.
    origin_px: tuple[int, int] | None = None


class ScreenSnapshot(BaseModel):
    """What the machine was showing at one instant, or why nobody could tell.

    `unknown` and the descriptive fields are exclusive by construction: `describing` is the one
    question a caller asks, and a snapshot carrying a reason has no windows to misread.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_at_s: float = Field(ge=0.0)
    basis: Basis
    unknown: ScreenUnknown | None = None
    app_name: UntrustedText | None = None
    focused_window: str | None = None
    windows: tuple[WindowInfo, ...] = ()
    selection: UntrustedText | None = None
    #: Whether an accessibility tree could be read. `False` is "no tree", never "empty screen".
    elements_available: bool = False
    #: The content hash of a retained screenshot, and `None` on every transient observation.
    evidence_hash: str | None = None
    #: Which observation this is. Moves by exactly one when `content_hash` moves;
    #: `None` exactly when this snapshot describes nothing, so a caller can never
    #: quote an observation of a screen the desk failed to read.
    version: int | None = Field(default=None, ge=1)
    #: SHA-256 of the frame this description was made from, or `None` when there
    #: was no frame to digest.
    content_hash: str | None = None

    @property
    def describing(self) -> bool:
        """True when this snapshot says what was on the screen rather than why it cannot."""
        return self.unknown is None

    @model_validator(mode="after")
    def _version_matches_describing(self) -> ScreenSnapshot:
        if self.describing and self.version is None:
            raise ValueError("a describing snapshot must carry a version")
        if not self.describing and self.version is not None:
            raise ValueError("a snapshot that could not look must not carry a version")
        return self


@runtime_checkable
class StoredEvidence(Protocol):
    """Something kept, named by its content. `core.verify.evidence.EvidenceRef` is one."""

    @property
    def hash(self) -> str: ...


@runtime_checkable
class ScreenshotEvidence(Protocol):
    """Somewhere a screenshot becomes durable.

    Satisfied structurally by `core.verify.evidence.EvidenceStore`, whose `store` takes a wider
    `EvidenceKind` than the one kind a screenshot can be.
    """

    def store(
        self,
        image: NDArray[np.uint8],
        kind: Literal["full_frame"],
        captured_at_s: float,
    ) -> StoredEvidence: ...


@runtime_checkable
class Announcer(Protocol):
    """How the desk says something out loud. `core.listen.speak.Speaker` is asynchronous, so
    the edge adapts it; a screenshot must not be retained inside an `await` in `core/`."""

    def announce(self, text: str) -> None: ...


@runtime_checkable
class ElementAvailability(Protocol):
    """Whether an accessibility tree can be read at all. Task 3's port satisfies this."""

    @property
    def available(self) -> bool: ...


@runtime_checkable
class WindowGeometry(Protocol):
    """Where a window is on its display, if the platform will say.

    Narrow on purpose: `ScreenModel` runs on the slow loop once per `computer_screen_interval_s`,
    and reading a whole element hierarchy to learn two integers would pay for a bounded tree walk
    every cycle. Both `providers/accessibility/` adapters satisfy this beside `AccessibilityTree`,
    so the origin comes from the same API, under the same permission, with the same refusal.

    `None` is the answer whenever the platform did not say — no adapter, permission declined, the
    window gone, or an API that reports a size and no position. It is never a coordinate.
    """

    def window_origin_px(self, window_handle: str) -> tuple[int, int] | None: ...


__all__ = [
    "RETENTION_NOTICE",
    "Announcer",
    "Basis",
    "DisplayInfo",
    "ElementAvailability",
    "ScreenSnapshot",
    "ScreenUnknown",
    "ScreenshotEvidence",
    "StoredEvidence",
    "WindowGeometry",
    "WindowInfo",
    "screen_text",
]
