"""The one owner of what the machine on the desk is showing.

`ScreenModel` grabs through `core.cast.source.CaptureSource` — the port Stage 7 already put a
platform adapter behind — and holds the last `ScreenSnapshot` and nothing else. There is no
second grabber here, no `mss`, no `pyobjc` and no image library: a second capture path would be
a second permission prompt, a second throttle and a second thing to audit, and
`tests/test_stage10_screen.py` reads this module with `ast` to assert the absence.

Three rules the code enforces rather than documents:

**A frame is not kept.** `observe` grabs, describes, and drops the pixels. The only way a
screenshot becomes durable is `retain`, which stores it through the evidence port *and* announces
it out loud — so a person at a desk that is photographing their screen is told, every time. A
snapshot names the hash only when one was really stored.

**A refusal is not an empty screen.** `CaptureUnavailable`, a source that is gone and no source
at all are three different `ScreenUnknown`s, and none of them produces a snapshot with an empty
window list. "We could not look" and "there is nothing there" would otherwise read the same.

**Nothing here decides anything.** Every string that leaves is `UntrustedText`; the model reaches
no verdict, holds no capability and makes no request. Driving the machine is Task 4's skills over
the gateway, and reading is all this file can do.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

from core.cast.source import CaptureSource, CaptureUnavailable
from core.computer.models import (
    RETENTION_NOTICE,
    Announcer,
    Basis,
    ElementAvailability,
    ScreenshotEvidence,
    ScreenSnapshot,
    ScreenUnknown,
    WindowGeometry,
    WindowInfo,
    screen_text,
)
from core.computer.observation import ScreenVersioner


class ScreenModel:
    """What the host machine is showing, read through the capture port.

    `tree` is optional and is asked only whether it is *available*: an unavailable tree makes
    `elements_available` false and changes nothing else, because a station with no accessibility
    API is still a station that can see a window (Task 3 fills in what the tree says).

    `geometry` is optional in the same way and is asked one question — where the window's top-left
    corner is. A station without one produces windows whose `origin_px` is `None`, which is what
    keeps `core.fusion.correlate.by_proximity` refusing rather than guessing: a size with no
    position cannot be placed on a desk, and the placeholder that would place it is the desk's
    own origin.
    """

    def __init__(
        self,
        *,
        source: CaptureSource | None = None,
        evidence: ScreenshotEvidence | None = None,
        announcer: Announcer | None = None,
        tree: ElementAvailability | None = None,
        geometry: WindowGeometry | None = None,
    ) -> None:
        self._source = source
        self._evidence = evidence
        self._announcer = announcer
        self._tree = tree
        self._geometry = geometry
        self._last: ScreenSnapshot | None = None
        self._versioner = ScreenVersioner()

    @property
    def last(self) -> ScreenSnapshot | None:
        """The most recent snapshot, or `None` before the first observation."""
        return self._last

    @property
    def source_name(self) -> str:
        """What this desk is reading, for a payload that has to say. Never a window title."""
        return "none" if self._source is None else self._source.id

    def current_version(self) -> int | None:
        """The newest version, or `None` if this screen has never been described."""
        return self._versioner.current_version()

    def observe(self, now_s: float) -> ScreenSnapshot:
        """Describe the screen once, keeping no pixels."""
        grabbed = self._grab()
        if isinstance(grabbed, ScreenUnknown):
            return self._remember(self._unknown(grabbed, now_s))
        content_hash = self._digest(grabbed)
        return self._remember(self._describe(now_s, evidence_hash=None, content_hash=content_hash))

    def retain(self, now_s: float) -> ScreenSnapshot:
        """Describe the screen and keep the picture, saying so out loud.

        A retention with no evidence port is a programming error rather than a silent transient
        observation: the caller asked for something durable and would be told it happened.
        """
        if self._evidence is None:
            raise ValueError("a screenshot cannot be retained without an evidence store")
        grabbed = self._grab()
        if isinstance(grabbed, ScreenUnknown):
            # Nothing was seen, so nothing is stored and nothing is announced: an announcement
            # for a screenshot that does not exist teaches an operator to ignore the next one.
            return self._remember(self._unknown(grabbed, now_s))
        content_hash = self._digest(grabbed)
        stored = self._evidence.store(grabbed, "full_frame", now_s)
        if self._announcer is not None:
            self._announcer.announce(RETENTION_NOTICE)
        return self._remember(self._describe(now_s, evidence_hash=stored.hash, content_hash=content_hash))

    def _grab(self) -> NDArray[np.uint8] | ScreenUnknown:
        """The frame, or the reason there is none. The one call to `CaptureSource.grab`.

        A union rather than a pair: a frame and a reason together would be a state where both
        halves of the question have an answer, and one of them would eventually be read.
        """
        if self._source is None:
            return ScreenUnknown.no_source
        try:
            frame = self._source.grab()
        except CaptureUnavailable:
            return ScreenUnknown.capture_unavailable
        if frame is None:
            return ScreenUnknown.window_gone
        return frame

    def _digest(self, frame: NDArray[np.uint8]) -> str:
        """The bytes of the array as grabbed. Not the announced or retained image.

        See this module's note in `observation.py` about the delivered-image
        difference, which is the one thing to revisit if a frame reaches a model.
        """
        return hashlib.sha256(frame.tobytes()).hexdigest()

    def _describe(
        self, now_s: float, *, evidence_hash: str | None, content_hash: str | None
    ) -> ScreenSnapshot:
        source = self._source
        if source is None:  # pragma: no cover - `_grab` already refused
            raise ValueError("nothing to describe without a capture source")
        width, height = source.size_px
        # The source's own title when a host wrote one, and the source id when none did. The id is
        # the desk's own word for a display and is wrapped all the same: `WindowInfo.title` is
        # `UntrustedText` because a title is usually somebody else's, and marking one string more
        # narrowly than it needs cannot widen anything, while a `str` field here could.
        title = source.title if source.title is not None else screen_text(source.id)
        window = WindowInfo(
            handle=source.id,
            title=title,
            width_px=width,
            height_px=height,
            focused=True,
            origin_px=self._origin(source.id),
        )
        return ScreenSnapshot(
            observed_at_s=now_s,
            # The window's own metadata came with its pixels, not from an accessibility tree,
            # so the whole snapshot is an inference until Task 3's tree contributes to one.
            basis=Basis.pixels,
            app_name=title,
            focused_window=window.handle,
            windows=(window,),
            elements_available=self._tree is not None and self._tree.available,
            evidence_hash=evidence_hash,
            version=self._versioner.next(content_hash),
            content_hash=content_hash,
        )

    def _origin(self, window_handle: str) -> tuple[int, int] | None:
        """Where the window is, if anything on this station will say. Never raises.

        A geometry adapter reaches a platform API under a permission a person granted, and every
        way that goes wrong is the same answer here: nobody said. So the exception is swallowed
        into `None` rather than stopping an observation the desk could otherwise make — and `None`
        travels onward as "unplaced", which is what refuses a spatial link rather than inventing
        one.
        """
        if self._geometry is None:
            return None
        try:
            return self._geometry.window_origin_px(window_handle)
        except RuntimeError:
            # `TreeUnavailable` is one of these, and so is a binding that failed to talk to its
            # session bus. Both mean the same thing to a window: its position is unknown.
            return None

    def _unknown(self, reason: ScreenUnknown, now_s: float) -> ScreenSnapshot:
        return ScreenSnapshot(observed_at_s=now_s, basis=Basis.pixels, unknown=reason)

    def _remember(self, snapshot: ScreenSnapshot) -> ScreenSnapshot:
        self._last = snapshot
        return snapshot


__all__ = ["ScreenModel"]
