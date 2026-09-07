"""Building this platform's host adapters once, and the sentence when one cannot be built.

Two adapters reach the machine beside the desk under a permission a person granted outside this
process: the accessibility tree (`providers/accessibility/`) and the window host
(`providers/desktop/`). Both are built here, and `ComputerRuntime.accessibility_tree` /
`ComputerRuntime.window_host` memoise the result — so however many callers ask, one adapter exists
per process and the operator sees one prompt.

Three decisions:

**Neither builder raises into a loop.** An absent binding, a declined permission and a platform
with no adapter at all are the same shape of answer to a caller — nobody will say — so each comes
back as `(None, reason)`. A `perception_cycle` that stopped because an operator clicked "Don't
Allow" would take the desk's cameras down with it.

**The reason is a sentence, not a flag.** `NO_TREE` and `NO_HOST` are different absences and an
operator fixes a different thing for each: one is a privacy setting, the other an uninstalled
extra. Each carries what the adapter itself said, in brackets, so the specific binding that failed
is named.

**`providers` is imported inside the function.** `apps/` ships in every edition and the industrial
manifest excludes `core.computer`, `providers.accessibility` and `providers.desktop`; deferred, an
industrial station that turned computer use on gets an `ImportError` at start-up rather than a desk
that half works — the fail-closed seam `scripts/build_edition.py` lists.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - no industrial build has these packages
    from core.computer.apps import WindowHost
    from core.computer.tree import AccessibilityTree

NO_TREE = "no accessibility adapter, so a claim about this screen can only come from pixels"
NO_HOST = "no window host adapter on this platform, so no individual window can be named"


def build_accessibility_tree() -> tuple[AccessibilityTree | None, str | None]:
    """This platform's tree, or the reason there is none. Never raises."""
    from core.computer.tree import TreeUnavailable
    from providers.accessibility.base import build_tree

    try:
        return build_tree(), None
    except TreeUnavailable as error:
        # Recorded rather than raised: a station with no accessibility binding still reads a
        # screen, and every claim it then makes is marked as the inference it is.
        return None, f"{NO_TREE} ({error})"


def build_host() -> tuple[WindowHost | None, str | None]:
    """This platform's window host, or the reason there is none. Never raises."""
    from providers.desktop.base import WindowHostUnavailable, build_window_host

    try:
        return build_window_host(), None
    except WindowHostUnavailable as error:
        return None, f"{NO_HOST} ({error})"


__all__ = ["NO_HOST", "NO_TREE", "build_accessibility_tree", "build_host"]
