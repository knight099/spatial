"""Choosing this machine's accessibility API, or saying there isn't one.

The port is `core.computer.tree.AccessibilityTree`; this module is the composition seam and
nothing else. Two adapters sit beside it, one per platform this repository runs on, and both
import their platform package *inside* the method that needs it — an import-time binding would
break the suite on every other platform, which is the same rule `providers/language/gemini.py`
and `core.listen.speak.LocalSpeaker` already follow.

**§21 item 4, answered.** macOS: the Accessibility API behind `pyobjc`, and a station that has
not been granted it gets a **refusal** — `TreeUnknown.permission_not_granted` — never an OCR
substitute. Reading a screen a person declined to expose, by photographing it instead, is the
same act with the audit trail removed. Linux: AT-SPI behind `pyatspi`, which needs a session
bus; without one the answer is the same shape. Any other platform is
`TreeUnknown.no_adapter`. A pixel-derived claim still exists in all three cases, but only
because a caller who already had `screen_read` supplied one, and it is marked
`Basis.pixels` — `core.computer.tree.read_window_text` never grabs anything itself.

This whole package is absent from the industrial artefact (`core/editions/manifest.py`): an
artefact holding a working way to enumerate another application's controls, with no boundary to
reach it behind, is worse than holding neither. *Enumerate*, not activate — `AccessibilityTree`
has `available`, `snapshot`, `find` and `window_origin_px` and no method that presses anything,
so there is no accessibility **action** lane in this tree at all. Anything that acts goes through
`core.computer.pointer`, and that is gated on a commissioned station and a measured mapping.
"""

from __future__ import annotations

import sys

from core.computer.tree import AccessibilityTree, TreeUnavailable, TreeUnknown

#: The extra that carries a platform binding. Named here so a refusal can say it.
ACCESSIBILITY_EXTRA = "computer"


def build_tree(platform: str | None = None) -> AccessibilityTree:
    """The adapter for this platform, constructed now and never at import.

    Raises `TreeUnavailable(no_adapter)` on a platform nobody has written one for. It does not
    raise for a missing binding or an ungranted permission: those are questions the adapter
    itself answers through `available`, so a desk can say *which* of the two it is.
    """
    name = sys.platform if platform is None else platform
    if name == "darwin":
        from providers.accessibility.macos import MacOSAccessibilityTree

        return MacOSAccessibilityTree()
    if name.startswith("linux"):
        from providers.accessibility.atspi import AtSpiAccessibilityTree

        return AtSpiAccessibilityTree()
    raise TreeUnavailable(
        TreeUnknown.no_adapter,
        f"no accessibility adapter for {name!r}; install the {ACCESSIBILITY_EXTRA!r} extra on "
        "macOS or Linux",
    )


__all__ = ["ACCESSIBILITY_EXTRA", "build_tree"]
