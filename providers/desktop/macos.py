"""macOS: the window list from Quartz, and the two verbs from the Accessibility API.

Two permissions, not one, and they are granted separately by a person in System Settings:

* **Screen Recording** is what makes `kCGWindowName` readable. Without it Quartz still lists every
  window — number, owner, layer, bounds — and simply omits the names, so a station without it can
  count windows it cannot name.
* **Accessibility** is what makes `AXRaise` and pressing a close button work, and it is the same
  grant `providers/accessibility/macos.py` asks about through `AXIsProcessTrusted`.

Reading degrades and driving does not, which is the asymmetry `providers/accessibility/base.py`
already states: enumeration answers with what it could name and a census of what it could not,
while `focus` and `close` refuse outright when the Accessibility grant is missing.

**Three things this adapter deliberately does not do.**

It does not fill `WindowInfo.origin_px`, although `kCGWindowBounds` carries an origin. That field's
docstring says every value in it is `Basis.tree` by construction, because a `WindowGeometry` is the
only thing that writes it — and Stage 11's `core.fusion.correlate.by_proximity` turns it into a
spatial claim at the 0.6 confidence band. A window-server rectangle is not the application's own
statement about itself, so putting one there would move a claim up a trust band silently. The
accessibility adapter's `window_origin_px` remains the only writer, and `window_id` puts the pid
last so that `MacOSAccessibilityTree.window_origin_px` can parse a handle this module minted.

It does not report an empty desktop when it was refused. A station that can see candidate windows
and name none of them raises `WindowHostUnavailable(permission_not_granted)` rather than returning
`()`: "there are no windows" and "this desk may not read their names" are different answers, and
only the second one is fixed by a person opening System Settings.

It does not act on a window it cannot uniquely identify. A CG window number and an AX window
element cannot be joined by any documented API, so the join here is the window's own title, and an
ambiguous or absent match is `False` — the port's answer for "nothing happened". Closing the wrong
document because two windows share a name is the failure this refuses to risk.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import ModuleType

from pydantic import BaseModel, ConfigDict, Field

from core.computer.models import WindowInfo, screen_text
from core.computer.tree import TreeUnknown
from providers.desktop.base import WindowHostUnavailable

#: The Quartz dictionary keys this adapter reads. Spelled once each.
KEY_NUMBER = "kCGWindowNumber"
KEY_PID = "kCGWindowOwnerPID"
KEY_NAME = "kCGWindowName"
KEY_LAYER = "kCGWindowLayer"
KEY_BOUNDS = "kCGWindowBounds"

#: Ordinary application windows. Everything else on a Mac's screen — the menu bar, the Dock, the
#: desktop picture, a screen-saver — lives on another layer and is not a window an operator means.
NORMAL_LAYER = 0

#: The most windows one enumeration will surface. Bounded for the reason `MAX_TREE_NODES` is: a
#: desktop we do not control decides how many windows it has, and every one surfaced mints a
#: per-session handle. What is over the limit is counted, not quietly cut.
MAX_WINDOWS = 100

EXTRA_HINT = "pyobjc-framework-Quartz is not installed. Install the `computer` extra."
SCREEN_RECORDING_HINT = (
    "grant this application Screen Recording access in System Settings › Privacy & Security; "
    "without it macOS withholds every window's name"
)
ACCESSIBILITY_HINT = (
    "grant this application Accessibility access in System Settings › Privacy & Security; "
    "without it no window can be raised or closed"
)


class WindowCensus(BaseModel):
    """What one enumeration saw, including what it could not use.

    Four counts rather than a length, because the interesting number is the one that does not
    appear in the result: `withheld` is how a station discovers it is missing a permission, and
    `over_limit` is how it discovers `MAX_WINDOWS` bit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Normal-layer windows with a usable size — everything that could have been surfaced.
    candidates: int = Field(ge=0)
    #: Of those, the ones this station could name, which is what `windows()` returns.
    named: int = Field(ge=0)
    #: Of those, the ones with no readable name. An empty name and a withheld one are
    #: indistinguishable from here, so both count here and neither is surfaced.
    withheld: int = Field(ge=0)
    #: Named windows past `MAX_WINDOWS`.
    over_limit: int = Field(ge=0)


EMPTY_CENSUS = WindowCensus(candidates=0, named=0, withheld=0, over_limit=0)


def platform_window_id(number: int, pid: int) -> str:
    """The platform id for one window. The pid is last, and that is load-bearing.

    `MacOSAccessibilityTree.window_origin_px` reads a pid with `rsplit("-", 1)[-1]`, so a handle
    minted here can be handed to the accessibility adapter unchanged. This is not the handle a
    caller ever holds: `AppBroker.surface` mints a per-session one over it.
    """
    return f"{number}-{pid}"


def _int(value: object) -> int | None:
    """A whole number, or `None`. `bool` is rejected: `True` is not a window number."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _size(bounds: object) -> tuple[int, int] | None:
    """A window's pixel size from `kCGWindowBounds`, or `None` when it has no usable one."""
    if not isinstance(bounds, Mapping):
        return None
    width = _int(bounds.get("Width"))
    height = _int(bounds.get("Height"))
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    return width, height


def window_infos(
    entries: Sequence[Mapping[str, object]], *, max_windows: int = MAX_WINDOWS
) -> tuple[tuple[WindowInfo, ...], WindowCensus]:
    """Quartz's window dictionaries, as `WindowInfo`s and a census.

    Pure, so the whole mapping is testable with plain dictionaries on a machine with no binding —
    `providers.vision.hands_tasks.hand_states_from_result` is the precedent. Entries arrive
    front-to-back, which is the order `CGWindowListCopyWindowInfo` documents for an on-screen
    list, so the first named window is the front-most one.
    """
    found: list[WindowInfo] = []
    candidates = 0
    withheld = 0
    over_limit = 0
    for entry in entries:
        number = _int(entry.get(KEY_NUMBER))
        pid = _int(entry.get(KEY_PID))
        layer = _int(entry.get(KEY_LAYER))
        size = _size(entry.get(KEY_BOUNDS))
        if number is None or pid is None or layer != NORMAL_LAYER or size is None:
            # Not a window an operator means, or an entry too malformed to name. Not a
            # candidate either, so it cannot make a permission problem look worse than it is.
            continue
        candidates += 1
        name = entry.get(KEY_NAME)
        if not isinstance(name, str) or not name:
            withheld += 1
            continue
        if len(found) >= max_windows:
            over_limit += 1
            continue
        width, height = size
        found.append(
            WindowInfo(
                handle=platform_window_id(number, pid),
                title=screen_text(name),
                width_px=width,
                height_px=height,
                # Front-most in the on-screen list, which is what Quartz orders by. It is not
                # "holds the keyboard", and nothing in this tree reads it to decide anything —
                # `computer.list_windows` publishes it and stops there.
                focused=not found,
                # Deliberately absent: see the module docstring.
                origin_px=None,
            )
        )
    return tuple(found), WindowCensus(
        candidates=candidates, named=len(found), withheld=withheld, over_limit=over_limit
    )


class QuartzWindowHost:
    """`WindowHost` over `CGWindowListCopyWindowInfo` and AXUIElement. Nothing is held."""

    def __init__(self) -> None:
        """Import the platform binding and raise if it is not installed."""
        try:
            import Quartz
        except ImportError as error:
            raise WindowHostUnavailable(TreeUnknown.no_adapter, EXTRA_HINT) from error
        self._quartz: ModuleType = Quartz
        self._census = EMPTY_CENSUS

    @property
    def census(self) -> WindowCensus:
        """What the last enumeration saw. `EMPTY_CENSUS` before there was one."""
        return self._census

    def windows(self) -> tuple[WindowInfo, ...]:
        """Every normal window this station can name, front-most first.

        Raises rather than returning `()` when there were windows and none could be named: that
        is a permission a person can grant, and an empty tuple would say the desktop was bare.
        """
        found, census = window_infos(self._entries())
        self._census = census
        if census.candidates > 0 and census.named == 0:
            raise WindowHostUnavailable(TreeUnknown.permission_not_granted, SCREEN_RECORDING_HINT)
        return found

    def probe(self) -> TreeUnknown | None:
        """`None` when this station can enumerate windows, else why it cannot.

        For the composition seam, which decides whether to register the skills at all. A desk
        with genuinely no normal windows open answers `None`: nothing is wrong with it.
        """
        try:
            self.windows()
        except WindowHostUnavailable as refusal:
            return refusal.reason
        return None

    def focus(self, window_id: str) -> bool:
        """Raise one window and bring its application forward. `False` if nothing moved."""
        element = self._element(window_id)
        if element is None:
            return False
        return self._raise(element, window_id)

    def close(self, window_id: str) -> bool:
        """Press one window's close button, and answer whether the window really went.

        A window that puts up an unsaved-changes sheet is still there, so this answers `False`
        and the skill reports that nothing changed. That is the truthful half of the sentence:
        the press happened and the window did not close. Reporting `True` on a successful press
        would tell an operator a document had been closed while a dialog waited for them.
        """
        element = self._element(window_id)
        if element is None:
            return False
        if not self._press_close(element):
            return False
        return not any(window.handle == window_id for window in window_infos(self._entries())[0])

    def _trusted(self) -> None:
        """Raise unless the Accessibility grant is in place. Driving does not degrade."""
        try:
            from ApplicationServices import AXIsProcessTrusted
        except ImportError as error:  # pragma: no cover - needs the extra absent *and* macOS
            raise WindowHostUnavailable(TreeUnknown.no_adapter, EXTRA_HINT) from error
        if not bool(AXIsProcessTrusted()):
            raise WindowHostUnavailable(
                TreeUnknown.permission_not_granted, ACCESSIBILITY_HINT
            )

    def _entries(self) -> tuple[Mapping[str, object], ...]:  # pragma: no cover - needs a desktop
        """The raw on-screen window list, front-to-back.

        Uncovered for the reason `MacOSAccessibilityTree._read` is: there is no way to exercise
        it without a real desktop, and `docs/STATUS.md` says so under blocker B3 rather than a
        stand-in asserting that windows come back. Everything above it is exercised through
        `window_infos`, which is where every decision this adapter makes actually lives.
        """
        quartz = self._quartz
        listed = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListOptionOnScreenOnly | quartz.kCGWindowListExcludeDesktopElements,
            quartz.kCGNullWindowID,
        )
        if listed is None:
            return ()
        return tuple(dict(entry) for entry in listed)

    def _element(  # pragma: no cover - needs a granted permission on a real desktop
        self, window_id: str
    ) -> object | None:
        """The AX element for one enumerated window, or `None` when it cannot be pinned down.

        The join is the title, because no API relates a CG window number to an AX window. Zero
        matches and two matches are both `None`: see the module docstring.
        """
        self._trusted()
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
        )

        pid_text = window_id.rsplit("-", 1)[-1]
        try:
            pid = int(pid_text)
        except ValueError:
            return None
        wanted = [
            window.title.as_display_text()
            for window in window_infos(self._entries())[0]
            if window.handle == window_id
        ]
        if len(wanted) != 1:
            return None
        application = AXUIElementCreateApplication(pid)
        status, windows = AXUIElementCopyAttributeValue(application, "AXWindows", None)
        if status != 0 or windows is None:
            return None
        matches = []
        for element in windows:
            found, title = AXUIElementCopyAttributeValue(element, "AXTitle", None)
            if found == 0 and title == wanted[0]:
                matches.append(element)
        if len(matches) != 1:
            return None
        return matches[0]

    def _raise(  # pragma: no cover - needs a granted permission on a real desktop
        self, element: object, window_id: str
    ) -> bool:
        from ApplicationServices import (
            AXUIElementCreateApplication,
            AXUIElementPerformAction,
            AXUIElementSetAttributeValue,
        )

        if AXUIElementPerformAction(element, "AXRaise") != 0:
            return False
        application = AXUIElementCreateApplication(int(window_id.rsplit("-", 1)[-1]))
        return AXUIElementSetAttributeValue(application, "AXFrontmost", True) == 0

    def _press_close(  # pragma: no cover - needs a granted permission on a real desktop
        self, element: object
    ) -> bool:
        from ApplicationServices import AXUIElementCopyAttributeValue, AXUIElementPerformAction

        status, button = AXUIElementCopyAttributeValue(element, "AXCloseButton", None)
        if status != 0 or button is None:
            return False
        return AXUIElementPerformAction(button, "AXPress") == 0


__all__ = [
    "ACCESSIBILITY_HINT",
    "EMPTY_CENSUS",
    "EXTRA_HINT",
    "KEY_BOUNDS",
    "KEY_LAYER",
    "KEY_NAME",
    "KEY_NUMBER",
    "KEY_PID",
    "MAX_WINDOWS",
    "NORMAL_LAYER",
    "SCREEN_RECORDING_HINT",
    "QuartzWindowHost",
    "WindowCensus",
    "platform_window_id",
    "window_infos",
]
