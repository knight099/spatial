"""The one display this station drives, as a `PointerTarget`.

One display. This phase controls a mouse and nothing else: targeting any
application UI requires an accessibility tree, and this phase deliberately does
not depend on one.

A display arrives from a `DisplaySource`, which on a real station is whatever
enumerated the hardware and today is two settings somebody measured. Either way
the failure is the same shape: no display is `()` plus a reason, never a
zero-sized target.
"""

from __future__ import annotations

from typing import Protocol

from core.computer.models import DisplayInfo
from core.computer.pointer import PointerTarget

PRIMARY_DISPLAY_ID = "display-0"
NO_DISPLAY = (
    "This station has no display it can drive. Set computer_display_width_px and "
    "computer_display_height_px, or plug in a display an enumerator can see."
)


class DisplaySource(Protocol):
    """Whatever knows what displays this station has."""

    def displays(self) -> tuple[DisplayInfo, ...]:
        """Every display, newest knowledge. `()` when there is none, never a guess."""


class ConfiguredDisplays:
    """A `DisplaySource` over two measured numbers. Both, or nothing.

    Two ints rather than a `Settings`, so this package stays free of configuration
    the way every other pure package here is. `computer_runtime` reads the settings.
    """

    def __init__(self, width_px: int | None, height_px: int | None) -> None:
        self._width_px = width_px
        self._height_px = height_px

    def displays(self) -> tuple[DisplayInfo, ...]:
        width, height = self._width_px, self._height_px
        if width is None or height is None or width <= 0 or height <= 0:
            return ()
        return (DisplayInfo(handle=PRIMARY_DISPLAY_ID, width_px=width, height_px=height, scale=1.0),)


class DisplayTargetHost:
    """`TargetHost` over one display.

    `dropped` counts the displays this phase declined to offer, so a two-monitor
    station reads as a limit rather than as a station with one monitor. `DisplayInfo`'s
    own field bounds (`gt=0`) are the size guard, so no second validation is needed here.
    """

    def __init__(self, source: DisplaySource) -> None:
        self._source = source
        self.dropped = 0

    def targets(self) -> tuple[PointerTarget, ...]:
        found = self._source.displays()
        self.dropped = max(0, len(found) - 1)
        if not found:
            return ()
        display = found[0]
        return (
            PointerTarget(
                id=PRIMARY_DISPLAY_ID,
                kind="display",
                width_px=display.width_px,
                height_px=display.height_px,
            ),
        )

    @property
    def unavailable(self) -> str | None:
        return None if self.targets() else NO_DISPLAY
