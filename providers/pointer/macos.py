"""The macOS pointer adapter over Quartz Core Graphics.

Imports `Quartz` inside `__init__` and raises `PointerUnavailable` when the
`computer` extra is not installed, so this module imports on a machine with no
binding.
"""

from __future__ import annotations

from collections.abc import Sequence


class QuartzPointer:
    """A macOS mouse driver over `CGEventCreateMouseEvent` and `CGEventPost`."""

    def __init__(self) -> None:
        """Import the platform binding and raise if it is not installed."""
        try:
            import Quartz
        except ImportError as error:
            from providers.pointer.base import PointerUnavailable

            raise PointerUnavailable(
                "pyobjc-framework-Quartz is not installed. Install the `computer` extra."
            ) from error
        self._quartz = Quartz

    def move(self, point_px: tuple[int, int], source_id: str) -> None:
        """Move the cursor to a point."""
        x_px, y_px = point_px
        event = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventMouseMoved, (x_px, y_px), 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)

    def click(self, point_px: tuple[int, int], source_id: str) -> None:
        """Click at a point."""
        x_px, y_px = point_px
        # A click is a down and an up at the same point.
        down = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseDown, (x_px, y_px), 0
        )
        up = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseUp, (x_px, y_px), 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, down)
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, up)

    def drag(self, path_px: Sequence[tuple[int, int]], source_id: str) -> None:
        """Drag along a path of points."""
        if not path_px:
            return
        # A drag is a down at the first point, moves to the intermediate points, and an up
        # at the last point.
        first = path_px[0]
        down = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseDown, first, 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, down)
        for x_px, y_px in path_px[1:]:
            move = self._quartz.CGEventCreateMouseEvent(
                None, self._quartz.kCGEventLeftMouseDragged, (x_px, y_px), 0
            )
            self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, move)
        last = path_px[-1]
        up = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseUp, last, 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, up)

    def type_text(self, events: Sequence[object]) -> None:
        """Keyboard input is not in this phase."""
        raise NotImplementedError("keyboard input is not in this phase")

    def press_combination(self, keys: Sequence[str], source_id: str) -> None:
        """Keyboard input is not in this phase."""
        raise NotImplementedError("keyboard input is not in this phase")

    def revoke(self) -> None:
        """Withdraw driving the computer. A no-op on this adapter."""
        # The macOS adapter has no state to clear: every injection is independent. A
        # `PointerSink` that held event-tap state would clear it here.
