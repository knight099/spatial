"""What actually touches the Mac. Two sinks: one that prints, one that drives.

The real one reuses `providers.pointer.macos.QuartzPointer` for every event that adapter
already knows how to post — that is the point of the spike being a spike rather than a
rewrite, and it means the latency this measures is the latency the platform would have.

Three things `QuartzPointer` deliberately does not do, because Stage 13 scoped them out:
a button **held** across frames (its `click` is a down and an up together), a scroll wheel,
and a key combination (`press_combination` raises `NotImplementedError`). Those are posted
here, through the same `CGEventPost` on the same tap. If any of them ever earns a place on
the platform, it belongs on `PointerSink` behind the gateway — never called from here.

`DryRunSink` is the default in `run.py`, and that ordering is the safety property: a harness
that drives your mouse by default is one flag away from a machine you cannot recover, and
the cursor it is fighting you for is the cursor you would use to stop it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from spikes.hand_mouse.handmouse import Swipe

#: What every audit-shaped call in the platform would carry. Here it exists so that anything
#: watching the event stream can tell these injections from a human's.
SOURCE_ID = "spike.hand_mouse"

#: The key combination each swipe direction sends. Control-arrow is macOS's own
#: "move one space" shortcut, so this is Mission Control's gesture rather than a new one.
_SWIPE_KEYS: dict[Swipe, str] = {Swipe.left: "left", Swipe.right: "right"}

#: Virtual key codes for the two arrows, from `HIToolbox`'s `Events.h`. Written out because
#: there is no public Quartz call that maps a name to a code.
_KEY_CODES = {"left": 0x7B, "right": 0x7C}

#: `kCGEventFlagMaskControl`. Named rather than imported so this module's constants read the
#: same in a dry run, where Quartz is not imported at all.
_CONTROL_FLAG = 0x00040000


@runtime_checkable
class Sink(Protocol):
    """Everything the spike can do to a machine. Four verbs, and no way to grow one."""

    def move(self, point_px: tuple[int, int]) -> None: ...
    def press(self, point_px: tuple[int, int]) -> None: ...
    def release(self, point_px: tuple[int, int]) -> None: ...
    def scroll(self, ticks: int) -> None: ...
    def swipe(self, direction: Swipe) -> None: ...
    def revoke(self) -> None: ...


class DryRunSink:
    """Counts what would have happened and touches nothing. The default.

    The counters are the whole value: a dry run that reported nothing would tell you your
    gestures were not recognised and a driving run that ignored them would look identical.
    """

    def __init__(self) -> None:
        self.moves = 0
        self.presses = 0
        self.releases = 0
        self.scroll_ticks = 0
        self.swipes: list[Swipe] = []
        self.revocations = 0
        self.last_point_px: tuple[int, int] | None = None

    def move(self, point_px: tuple[int, int]) -> None:
        self.moves += 1
        self.last_point_px = point_px

    def press(self, point_px: tuple[int, int]) -> None:
        self.presses += 1
        self.last_point_px = point_px

    def release(self, point_px: tuple[int, int]) -> None:
        self.releases += 1
        self.last_point_px = point_px

    def scroll(self, ticks: int) -> None:
        self.scroll_ticks += ticks

    def swipe(self, direction: Swipe) -> None:
        self.swipes.append(direction)

    def revoke(self) -> None:
        self.revocations += 1


class QuartzSink:
    """Drives the real cursor. Raises `PointerUnavailable` without the `computer` extra.

    Holds a `QuartzPointer` for the movement it already implements, and its own binding for
    the button state, the wheel and the two key codes. The button is tracked here because a
    pinch is a *held* press and Quartz's up event needs a point: a release posted at the
    wrong place ends a drag somewhere the operator did not let go.
    """

    def __init__(self) -> None:
        from providers.pointer.macos import QuartzPointer

        self._pointer = QuartzPointer()
        import Quartz

        self._quartz = Quartz
        self._down_at_px: tuple[int, int] | None = None

    @property
    def button_down(self) -> bool:
        return self._down_at_px is not None

    def move(self, point_px: tuple[int, int]) -> None:
        if self._down_at_px is not None:
            # Held: a plain move would leave the drag anchored where the pinch started, so
            # the window under the cursor would not follow the hand.
            event = self._quartz.CGEventCreateMouseEvent(
                None, self._quartz.kCGEventLeftMouseDragged, point_px, 0
            )
            self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)
            self._down_at_px = point_px
            return
        self._pointer.move(point_px, SOURCE_ID)

    def press(self, point_px: tuple[int, int]) -> None:
        event = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseDown, point_px, 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)
        self._down_at_px = point_px

    def release(self, point_px: tuple[int, int]) -> None:
        at_px = self._down_at_px or point_px
        event = self._quartz.CGEventCreateMouseEvent(
            None, self._quartz.kCGEventLeftMouseUp, at_px, 0
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)
        self._down_at_px = None

    def scroll(self, ticks: int) -> None:
        if ticks == 0:
            return
        event = self._quartz.CGEventCreateScrollWheelEvent(
            None, self._quartz.kCGScrollEventUnitLine, 1, ticks
        )
        self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)

    def swipe(self, direction: Swipe) -> None:
        code = _KEY_CODES[_SWIPE_KEYS[direction]]
        for pressed in (True, False):
            event = self._quartz.CGEventCreateKeyboardEvent(None, code, pressed)
            self._quartz.CGEventSetFlags(event, _CONTROL_FLAG)
            self._quartz.CGEventPost(self._quartz.kCGHIDEventTap, event)

    def revoke(self) -> None:
        """Let go of anything held, then withdraw. What the kill switch calls.

        The release comes first deliberately: a revocation that left the button down would
        leave the machine mid-drag, and nothing here would ever post the up.
        """
        if self._down_at_px is not None:
            self.release(self._down_at_px)
        self._pointer.revoke()


def build_sink(*, arm: bool) -> Sink:
    """The one place the choice is made. `arm=False` is what the harness defaults to."""
    if not arm:
        return DryRunSink()
    return QuartzSink()


__all__ = ["SOURCE_ID", "DryRunSink", "QuartzSink", "Sink", "build_sink"]
