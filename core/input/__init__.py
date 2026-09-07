"""Text entry on the desk itself: where the keys are, when one is pressed, and what it shows.

Five modules, and the split between them is the point:

- `layout` — geometry, derived from the desk's own calibration accuracy.
- `keyboard` — per-key dwell, lockout, repeat and modifiers. The only place a `KeyEvent` is made.
- `correction` — near-miss suggestions from the layout's own geometry. Never replaces anything.
- `feedback` — what a key looks like and what it sounds like when it takes.
- `host` — typing into the *computer*, which is a different and far more consequential thing than
  typing into the desk, and is the one module of the five the industrial build does not contain.

Nothing here opens a socket, reads a clock or imports `apps/`. Times arrive as `t_ms`.

`host` is deliberately **not** re-exported below. It is the module the industrial artefact does
not contain, so a package `__init__` that imported it would fail on the very build the exclusion
exists for — import `core.input.host` directly, from the edge, inside the branch that has it.
"""

from __future__ import annotations

from core.input.layout import (
    ACCURACY_KEY_FACTOR,
    KEY_GAP_MM,
    MIN_KEY_PITCH_MM,
    Key,
    KeyboardLayer,
    KeyboardLayout,
    KeyboardTooSmall,
    KeyId,
    KeyKind,
    build_layout,
    minimum_pitch_mm,
    required_size_mm,
)

__all__ = [
    "ACCURACY_KEY_FACTOR",
    "KEY_GAP_MM",
    "MIN_KEY_PITCH_MM",
    "Key",
    "KeyId",
    "KeyKind",
    "KeyboardLayer",
    "KeyboardLayout",
    "KeyboardTooSmall",
    "build_layout",
    "minimum_pitch_mm",
    "required_size_mm",
]
