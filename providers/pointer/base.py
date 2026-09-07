"""The port a real mouse arrives through.

`build_pointer` is the fail-closed seam: it raises rather than returning a
stand-in, because a `FakePointer` behind this function would be a station that
reports it drove something. The import of any platform package happens *inside*
the branch that needs it, so this module imports on a machine with nothing
installed.
"""

from __future__ import annotations

import sys

from core.computer.pointer import PointerSink


class PointerUnavailable(RuntimeError):
    """No adapter for this platform, or the `computer` extra is not installed."""


def build_pointer() -> PointerSink:
    """A real pointer for this machine, or a refusal that says which half is missing."""
    if sys.platform == "darwin":
        from providers.pointer.macos import QuartzPointer

        return QuartzPointer()
    raise PointerUnavailable(
        f"No pointer adapter for {sys.platform}. This station cannot drive a mouse."
    )
