"""Which host window a pane may show, and the four reasons a window cannot be one.

`core/cast/` already puts pixels on the desk and `core/computer/` already knows what a window is.
This module is the join between them, and it is the whole of it: a `WindowTarget` is a rectangle of
one display, named by the platform's own window id, carrying the title the application wrote. It is
pure — it asks a `WindowHost` and a `WindowGeometry` and does no I/O of its own — so the whole
decision is testable with no permission granted and no display attached.

Five decisions, and the first two are the ones that make it refuse most of the time:

**A window with no origin cannot be cast.** `WindowInfo` carries a size and, when an accessibility
adapter said so, an `origin_px`; `providers/desktop/macos.py` deliberately leaves that `None`
because `WindowGeometry` is the one writer. No origin is no rectangle, and a rectangle guessed at
`(0, 0)` is the failure `WindowInfo.origin_px` was written to refuse — worse here than in Stage 11,
because a pane maps a *touch* back through that rectangle onto somebody's machine.

**More than one display refuses every window.** `WindowInfo.origin_px` is documented as "its
display's own pixels" and says nothing about *which* display; a capture backend wants a rectangle in
the one coordinate space that spans them all. With a single display the two are the same space and
the answer is exact. With two there is no honest arithmetic, so it is `ambiguous_display` for all of
them rather than a pane that is right on the primary screen and silently wrong on the second — and
that is a station-configuration problem an operator can act on, which a wrong pane is not.

**A window that does not fit inside its display is refused, not clipped.** Half a window is not the
window: the pane's scale would be the whole window's while its pixels were part of one, so every
touch inside it would land a proportion of the way off. `offscreen` is counted like the rest.

**Nothing is cached.** `HostLocator.locate` asks the host again every time it is called, which is
what lets a source notice that its window moved, was resized or closed. A locator that remembered
where a window used to be is exactly the still-picture-read-as-live failure
`CastController._vanished` exists to prevent, one layer further down.

**The counts are part of the answer.** `window_targets` returns what it dropped and why, so a desk
with the extra installed, the permission granted and no castable window can say which of the four it
was. A silent `()` would read as "this machine has no windows".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.computer.apps import WindowHost
from core.computer.models import WindowGeometry, WindowInfo
from core.do.untrusted import UntrustedText

#: What a window-backed source's id starts with, so that a display source and a window source can
#: never collide on one: `available_windows` mints `display-1`, and this mints `window-…`.
WINDOW_SOURCE_PREFIX = "window-"


class UncastableReason(StrEnum):
    """Why a window the desk can see cannot be put on it. Four values, none of them a default."""

    #: No display rectangle was offered at all, so there is no space to place a window in.
    no_display = "no_display"
    #: More than one display, and `origin_px` does not say which one a window's origin belongs to.
    ambiguous_display = "ambiguous_display"
    #: The platform would not say where this window is — no accessibility adapter, or a declined
    #: permission. Distinct from `no_display`: the desk knows where to look and the host will not say.
    no_origin = "no_origin"
    #: The window's rectangle is not wholly inside the display it names.
    offscreen = "offscreen"


class WindowTarget(BaseModel):
    """One host window, as a rectangle a capture backend can grab and a pane can map onto."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: `WindowInfo.handle` — the platform's own id, which `WindowHost.focus` and `close` take.
    window_handle: str = Field(min_length=1)
    #: What the application called it, when it said. Never the desk's own words.
    title: UntrustedText | None = None
    #: Which display, one-based, in the capture backend's own numbering.
    display: int = Field(ge=1)
    #: `left, top, width, height`, in that display's pixels.
    region_px: tuple[int, int, int, int]

    @model_validator(mode="after")
    def _region_has_pixels(self) -> WindowTarget:
        _, _, width, height = self.region_px
        if width <= 0 or height <= 0:
            raise ValueError(f"a window cannot be {width}x{height} px")
        return self

    @property
    def source_id(self) -> str:
        """The capture source id for this window. Built from the handle, never from the title."""
        return f"{WINDOW_SOURCE_PREFIX}{self.window_handle}"

    @property
    def size_px(self) -> tuple[int, int]:
        return (self.region_px[2], self.region_px[3])


@runtime_checkable
class WindowLocator(Protocol):
    """Where a window is *now*, or `None` when it is no longer castable."""

    def locate(self, window_handle: str) -> WindowTarget | None: ...


@runtime_checkable
class WindowBackedSource(Protocol):
    """A `CaptureSource` that also knows which window its pixels are.

    A Protocol here rather than a field on `CaptureSource`: the port is about pixels, and a display
    source has no window to name. `CastController` asks structurally, so a source that cannot answer
    simply leaves `CastPane.window_handle` empty.
    """

    @property
    def window_handle(self) -> str: ...


def window_targets(
    windows: Sequence[WindowInfo],
    geometry: WindowGeometry | None,
    *,
    displays: Sequence[tuple[int, int, int, int]],
) -> tuple[tuple[WindowTarget, ...], Mapping[UncastableReason, int]]:
    """Which of these windows can be cast, and how many could not for each reason.

    `displays` is the capture backend's own list of display rectangles, in order, so index 0 is
    display 1. `geometry` is the accessibility adapter — `None` when this station has none, which
    makes every window `no_origin` rather than raising: a desk with no permission granted still
    lists windows, and the reason it cannot cast one is the actionable part.
    """
    dropped: dict[UncastableReason, int] = {}

    def drop(reason: UncastableReason) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    if not displays:
        for _ in windows:
            drop(UncastableReason.no_display)
        return (), dropped
    if len(displays) > 1:
        for _ in windows:
            drop(UncastableReason.ambiguous_display)
        return (), dropped

    left, top, width, height = displays[0]
    found: list[WindowTarget] = []
    for window in windows:
        origin = window.origin_px
        if origin is None and geometry is not None:
            origin = geometry.window_origin_px(window.handle)
        if origin is None:
            drop(UncastableReason.no_origin)
            continue
        # The window's origin is in its display's own pixels and the display's rectangle is in the
        # backend's; on a single-display station the offset between them is the display's own
        # corner, so this is an addition rather than an assumption.
        x_px, y_px = left + origin[0], top + origin[1]
        if (
            x_px < left
            or y_px < top
            or x_px + window.width_px > left + width
            or y_px + window.height_px > top + height
        ):
            drop(UncastableReason.offscreen)
            continue
        found.append(
            WindowTarget(
                window_handle=window.handle,
                title=window.title,
                display=1,
                region_px=(x_px, y_px, window.width_px, window.height_px),
            )
        )
    return tuple(found), dropped


class HostLocator:
    """`WindowLocator` over a real `WindowHost`, asking again on every call.

    It holds the display rectangles it was built with and nothing else: a display list that changed
    under a running desk is a re-commissioning, not something a locator should quietly absorb.
    """

    def __init__(
        self,
        host: WindowHost,
        geometry: WindowGeometry | None,
        *,
        displays: Sequence[tuple[int, int, int, int]],
    ) -> None:
        self._host = host
        self._geometry = geometry
        self._displays = tuple(displays)
        #: Calls that found no castable window for the handle asked about. A measurement: a locator
        #: that never refuses on a desk whose windows come and go is a locator nobody is asking.
        self.misses = 0

    def resolve(self) -> tuple[tuple[WindowTarget, ...], Mapping[UncastableReason, int]]:
        """One fresh look at the host: what can be cast, and why the rest cannot.

        Both halves from a single `WindowHost.windows()` call, deliberately. Asking twice — once
        for the targets and once for the counts — is two lists of a machine somebody is using, so
        the two can disagree, and a caller reporting "3 castable, 2 offscreen" would be quoting
        two different moments as one.
        """
        return window_targets(self._host.windows(), self._geometry, displays=self._displays)

    def targets(self) -> tuple[WindowTarget, ...]:
        """Every window on this host that could be cast right now."""
        return self.resolve()[0]

    def dropped(self) -> Mapping[UncastableReason, int]:
        """Why the rest could not be, counted, as of one fresh look at the host."""
        return self.resolve()[1]

    def locate(self, window_handle: str) -> WindowTarget | None:
        for target in self.targets():
            if target.window_handle == window_handle:
                return target
        self.misses += 1
        return None


__all__ = [
    "WINDOW_SOURCE_PREFIX",
    "HostLocator",
    "UncastableReason",
    "WindowBackedSource",
    "WindowLocator",
    "WindowTarget",
    "window_targets",
]
