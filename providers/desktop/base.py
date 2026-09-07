"""The port a real window list arrives through, and the one exception it raises.

`build_window_host` is the fail-closed seam `providers/pointer/base.py` is: it raises rather than
returning a stand-in, because a `FakeWindows` behind this function would be a desk that reports
somebody else's screen. Every platform import happens inside the branch that needs it, so this
module imports on a machine with nothing installed.

**Why the reason is a `TreeUnknown`.** The three ways a window host comes up short are the three
ways an accessibility tree does — no adapter for this platform, a permission a person has not
granted, and a window that has since closed — and `core.computer.tree.TreeUnknown` already names
all three. A second enum spelling the same three would be a second answer to "which half is
missing", which is exactly what the reuse map exists to prevent. `TreeUnavailable` itself is *not*
reused: that exception belongs to the tree port, and a window host raising it would tell a reader
their accessibility tree had failed.

**Why it is an `OSError`.** `core.do.gateway._HANDLER_FAILURES` is
`(LookupError, ValueError, OSError, PermissionError)`, so an `OSError` raised inside a skill
handler becomes an audited refusal with a readable reason, and anything else takes the process
down. That matters here and not for the pointer: the permission this adapter needs can be
withdrawn in System Settings *while a desk is running*, and the first thing to notice is a
`computer.list_windows` call already in flight. A refusal is the honest answer to that; a crash
is not, and an empty window tuple would be a confident claim that the operator's desktop is
bare.
"""

from __future__ import annotations

import sys

from core.computer.apps import WindowHost
from core.computer.tree import TreeUnknown


class WindowHostUnavailable(OSError):
    """No window host, with the reason carried rather than described."""

    def __init__(self, reason: TreeUnknown, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


def build_window_host() -> WindowHost:
    """A real window host for this machine, or a refusal that says which half is missing.

    macOS only, deliberately, and `build_pointer` is the precedent for saying so out loud rather
    than sketching a second platform. A Linux host over AT-SPI is a plan of its own: `pyatspi`
    enumerates windows through a session bus that no machine in this repository has, so an
    adapter written here would be a file nobody could ever run — and the whole argument for the
    seam is that an unexercised implementation behind it is worse than a refusal in front of it.
    """
    if sys.platform == "darwin":
        from providers.desktop.macos import QuartzWindowHost

        return QuartzWindowHost()
    raise WindowHostUnavailable(
        TreeUnknown.no_adapter,
        f"no window host adapter for {sys.platform}; this desk cannot see the computer's windows",
    )


__all__ = [
    "WindowHostUnavailable",
    "build_window_host",
]
