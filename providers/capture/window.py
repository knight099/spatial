"""Screen capture with `mss` — a display, a window, and a named refusal when `mss` is absent.

Five decisions:

**The import is inside the function.** `mss` is in the `cast` extra and the suite runs without it,
so a module-scope import would make importing this module a hardware dependency. Deferred, an
uninstalled backend is `CaptureUnavailable` naming the extra, which is what a station operator can
act on, rather than an `ImportError` from three frames down.

**`mss` does not know what a window is, so two classes do the two jobs.**
`WindowCaptureSource` grabs a stated rectangle of a display: the region is fixed at construction and
never re-read, because a source whose rectangle moved under it would hand the pane's transform pixels
from somewhere else and every touch through that pane would land in the wrong place with full
confidence. `WindowRegionSource` grabs *one window*, and it can only do that because
`core.cast.window` will say where the window is — the platform's own window id, its title and its
rectangle, from a `WindowHost` and an accessibility `WindowGeometry`. Neither class asks a question
the other answers.

**A display source has no title.** `CaptureSource.title` is the host's words or `None`, and "Display
1" is the desk's. The source id already says which display it is; inventing a title here would put a
string the desk wrote itself behind a type that means somebody else wrote it.

**A window that moved keeps its pane; a window that was resized loses it.** `WindowRegionSource` asks
the locator where its window is on every grab, so dragging a window across the desk's one display
changes nothing visible. A *resize* is different: the pane's scale was computed from the window's
size and `CastPane.source_size_px` is frozen, so a resized window's pane would map every touch
proportionally wrong. That returns `None` — the port's one way to say "gone" — and the controller
closes the pane and says which window it was. Reopening it is one `cast.open_pane` away, at the
window's new size.

**A grab that fails returns `None`.** `mss` raises when a monitor goes away — a display unplugged, a
session locked — and `None` is how this port says "gone", so the exception is turned into one rather
than propagated into the perception loop. It is logged, because a pane that vanishes for a reason
nobody can see reads as a bug in the desk. A window source does *not* latch on a failure the way a
display source does: a window that could not be grabbed this cycle may be back the next, and the
pane it belongs to is closed by the controller either way.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from core.cast.source import CAST_EXTRA, CaptureUnavailable
from core.cast.window import WindowLocator, WindowTarget
from core.do.untrusted import UntrustedText

logger = logging.getLogger(__name__)


def capture_backend_available() -> bool:
    """Whether this machine can capture at all. No exception either way."""
    try:
        import mss  # noqa: F401
    except ImportError:
        return False
    return True


def _require_mss() -> None:
    """Raise the refusal that names the extra, or return having proved the backend is importable."""
    try:
        import mss  # noqa: F401
    except ImportError as error:
        raise CaptureUnavailable(
            f"screen capture needs the {CAST_EXTRA!r} extra: pip install '.[{CAST_EXTRA}]'"
        ) from error


def available_windows() -> tuple[str, ...]:
    """The displays this machine can grab, as source ids — `display-1`, `display-2`, ….

    Displays, not windows, and the module docstring says why. Raises when there is no backend,
    rather than returning `()`: "this machine cannot capture" and "this machine has no displays"
    are different answers and a caller acts differently on each.
    """
    _require_mss()
    import mss

    with mss.mss() as capturer:
        # `monitors[0]` is the union of every display, which is not a display; the real ones
        # start at 1, and `mss` documents it.
        return tuple(f"display-{index}" for index in range(1, len(capturer.monitors)))


def display_regions() -> tuple[tuple[int, int, int, int], ...]:
    """Every attached display's rectangle, in order, as `left, top, width, height`.

    The list `core.cast.window.window_targets` places a window inside, and the one place this
    module reads `mss`'s monitor table for anything but a count. Index 0 is display 1, matching
    `available_windows`, so a caller never has to remember that `monitors[0]` is the union.
    """
    _require_mss()
    import mss

    with mss.mss() as capturer:
        return tuple(
            (
                int(monitor["left"]),
                int(monitor["top"]),
                int(monitor["width"]),
                int(monitor["height"]),
            )
            for monitor in capturer.monitors[1:]
        )


def _grab_region(region: tuple[int, int, int, int], display: int) -> NDArray[np.uint8] | None:
    """BGR pixels of one rectangle of one display, or `None` when the grab failed.

    Shared by both sources so there is one `mss` call, one channel decision and one place that
    decides a failure is not an exception. Never raises except `CaptureUnavailable`.
    """
    _require_mss()
    import mss

    left, top, width, height = region
    try:
        with mss.mss() as capturer:
            if display >= len(capturer.monitors):
                raise ValueError(f"display {display} is not attached")
            shot = capturer.grab({"left": left, "top": top, "width": width, "height": height})
            # mss hands back BGRA; the alpha channel is always opaque for a screen grab and
            # every consumer here — `cv2.resize`, `cv2.imencode` — wants three channels.
            frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
    except Exception as error:  # noqa: BLE001 - mss raises its own hierarchy plus OSError
        logger.info("cast: capture of %s on display %d failed: %s", region, display, error)
        return None
    return np.ascontiguousarray(frame)


class WindowCaptureSource:
    """`CaptureSource` over one rectangle of one display.

    The region is stated at construction and never re-read: a source whose rectangle moved under
    it would hand the pane's transform pixels from somewhere else, and every touch through that
    pane would then land in the wrong place with full confidence.
    """

    def __init__(
        self,
        *,
        source_id: str,
        region: tuple[int, int, int, int],
        display: int = 1,
    ) -> None:
        width, height = region[2], region[3]
        if width <= 0 or height <= 0:
            raise ValueError(f"a capture region cannot be {width}x{height} px")
        if display < 1:
            raise ValueError("display 0 is mss's union of every display, which is not a display")
        self._id = source_id
        self._region = region
        self._size_px = (int(width), int(height))
        self._display = display
        self._gone = False
        self.grabs = 0
        self.failures = 0

    @property
    def id(self) -> str:
        return self._id

    @property
    def title(self) -> UntrustedText | None:
        """`None`: a display's name is the desk's own, and the source id already carries it."""
        return None

    @property
    def size_px(self) -> tuple[int, int]:
        return self._size_px

    def grab(self) -> NDArray[np.uint8] | None:
        """BGR pixels of the region, or `None` once the display it lives on has gone."""
        if self._gone:
            return None
        frame = _grab_region(self._region, self._display)
        if frame is None:
            self.failures += 1
            # Latched: a display that went away does not come back inside the life of one pane,
            # and re-asking `mss` ten times a second about a monitor that is not there is noise.
            self._gone = True
            logger.info("cast: display %s is gone, treating the source as closed", self._id)
            return None
        self.grabs += 1
        return frame


class WindowRegionSource:
    """`CaptureSource` over one host *window*, located afresh on every grab.

    The size is the window's size at the moment the source was built, because that is what the
    pane's transform was computed from. `size_px` therefore never changes, and a window that no
    longer has that size is reported as gone rather than shown at the wrong scale.
    """

    def __init__(self, target: WindowTarget, locator: WindowLocator) -> None:
        self._id = target.source_id
        self._window_handle = target.window_handle
        self._title = target.title
        self._size_px = target.size_px
        self._display = target.display
        self._locator = locator
        self.grabs = 0
        #: Grabs that found no window of that size any more — closed, resized, or moved somewhere
        #: the locator refuses. Counted so a desk can say why a pane went, not only that it did.
        self.vanished = 0

    @property
    def id(self) -> str:
        return self._id

    @property
    def window_handle(self) -> str:
        """The platform's own window id. This is what makes the source a `WindowBackedSource`."""
        return self._window_handle

    @property
    def title(self) -> UntrustedText | None:
        """What the application called the window when the source was built.

        Not re-read with the rectangle, deliberately: a title changes as a person types, and a
        pane's caption flickering between the words of somebody's document is the pane reporting
        its content rather than naming its window.
        """
        return self._title

    @property
    def size_px(self) -> tuple[int, int]:
        return self._size_px

    def grab(self) -> NDArray[np.uint8] | None:
        target = self._locator.locate(self._window_handle)
        if target is None or target.size_px != self._size_px:
            # Gone, or no longer the window this pane was scaled for. Both are `None`: the
            # controller closes the pane and names the window, which is the honest outcome for
            # each, and a resized window reopens at its new size in one skill call.
            self.vanished += 1
            return None
        # No check on `target.display`: `core.cast.window.window_targets` refuses every window on a
        # multi-display station and mints display 1 for the rest, so a located window is on the
        # display this source was built for by construction. A branch for the other case would be
        # unreachable code standing in for a rule that lives one layer up.
        frame = _grab_region(target.region_px, target.display)
        if frame is None:
            return None
        self.grabs += 1
        return frame


__all__ = [
    "WindowCaptureSource",
    "WindowRegionSource",
    "available_windows",
    "capture_backend_available",
    "display_regions",
]
