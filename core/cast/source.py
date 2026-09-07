"""Where a pane's pixels come from — a port, a fake, and a refusal.

One window on the host computer, grabbed as a frame. Three decisions:

**`grab()` returning `None` means the window is gone**, and it is the only way to say so. Not an
exception, because a closed window is ordinary — a person closed it — and not an empty frame,
because a black rectangle on the desk is indistinguishable from a window that went dark. The
controller reads `None` as "close this pane and say why", which is the one outcome that cannot be
confused with a live window.

**Nothing here decides what a frame is worth showing.** No downscaling, no hashing, no throttling:
a source grabs. `core.cast.store` decides the size and the address, `core.cast.controller` decides
how often. A source that also decided any of that would be three things behind one Protocol.

**A title is `UntrustedText`, and `None` when nobody said one.** A window title is written by the
application whose window it is — `core.do.untrusted.UntrustedSource.host_screen`, exactly like
`WindowInfo.title` and for the reason `CLAUDE.md` records `TabInfo.title` as a bug. It was a plain
`str` until `core.cast.window` arrived, honestly so: every source a desk could build named a *display*, and
`f"Display {index}"` is the desk's own words; a window-backed source reports somebody else's, so the
type had to change with the source of the text. `None` is the third answer and is the one a display
source gives: no host said anything, so there is nothing to render and nothing to mark. It is never
an empty string, because `""` would read as a window whose title is blank.

**The platform adapter is not in this package.** Screen capture is per-OS, needs a user-granted
permission on both platforms this runs on, and changes between releases — so it is an adapter,
`providers.capture.window.WindowCaptureSource`, composed at the edge like every other adapter in
this tree. `core/` may not import `providers/` (CLAUDE.md, and `tests/test_stage7_architecture.py`
reads the source to assert it), so the *port* and the *refusal* are here and the backend is not
named here at all. `CaptureUnavailable` lives on this side because the refusal is part of the
contract: a machine with no capture backend must be told that, not handed a source that grabs
black frames.

**A source is a display or a window, and this port cannot tell.** `WindowCaptureSource` grabs a
display and `WindowRegionSource` grabs one host window, and both are only a `CaptureSource` here:
the rectangle a window lives in is `core.cast.window`'s answer, from a `WindowHost` and an
accessibility adapter, and the port stayed about pixels. What distinguishes them to a caller is
`core.cast.window.WindowBackedSource`, asked structurally, which is why there is no `kind` field.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from core.do.untrusted import UntrustedSource, UntrustedText

#: The extra that carries a platform capture backend. Named here so the refusal can say it.
CAST_EXTRA = "cast"


class CaptureUnavailable(RuntimeError):
    """No capture backend on this machine, with what is missing named."""


@runtime_checkable
class CaptureSource(Protocol):
    """One host window, grabbed as BGR pixels. `None` from `grab` means it is gone."""

    @property
    def id(self) -> str: ...

    @property
    def title(self) -> UntrustedText | None: ...

    @property
    def size_px(self) -> tuple[int, int]: ...

    def grab(self) -> NDArray[np.uint8] | None: ...


class FakeCaptureSource:
    """A window made of frames, for the suite and for a desk with nothing to cast.

    The last frame repeats forever rather than the source running dry, because that is what a
    static window does — a window nobody is typing in has not vanished. `vanish()` is how a test
    says it closed, and `grabs` counts, so the throttle can be asserted rather than assumed.

    `title` is taken as a plain `str` and wrapped here, which is the one place this package
    constructs an `UntrustedText`. A fake stands in for a host, so the words are the host's; taking
    them already wrapped would make every caller name `core.computer.models.screen_text` and put
    that import into a package that has no other reason for it. The default is `None`, because a
    source with no host-written title is the one every desk in this repository actually builds.
    """

    def __init__(
        self,
        frames: Sequence[NDArray[np.uint8]],
        *,
        source_id: str = "window-1",
        title: str | None = None,
    ) -> None:
        if not frames:
            raise ValueError("a fake capture source needs at least one frame")
        self._frames = tuple(frames)
        self._id = source_id
        self._title = (
            None if title is None else UntrustedText(value=title, source=UntrustedSource.host_screen)
        )
        self._index = 0
        self._gone = False
        self.grabs = 0

    @property
    def id(self) -> str:
        return self._id

    @property
    def title(self) -> UntrustedText | None:
        return self._title

    @property
    def size_px(self) -> tuple[int, int]:
        height, width = self._frames[0].shape[:2]
        return (int(width), int(height))

    def vanish(self) -> None:
        """The window closed. Every later `grab` says so."""
        self._gone = True

    def grab(self) -> NDArray[np.uint8] | None:
        if self._gone:
            return None
        self.grabs += 1
        frame = self._frames[self._index]
        self._index = min(self._index + 1, len(self._frames) - 1)
        return frame


def source_label(source: CaptureSource) -> str:
    """What to call a source out loud, before there is a pane to ask.

    `CastPane.label` is the same answer for a pane that exists; this is for the refusal a pane
    never got as far as, and it exists so no caller is tempted to f-string a title.
    """
    title = source.title
    return source.id if title is None else title.as_display_text()


__all__ = [
    "CAST_EXTRA",
    "CaptureSource",
    "CaptureUnavailable",
    "FakeCaptureSource",
    "source_label",
]
