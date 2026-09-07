"""What a projected key looks like while it is being pressed, and what it sounds like when it is.

A physical key answers a finger with travel and a click. This one has neither, so both halves are
built here: a dwell ring that says *how far through* a press the finger is, a flash that says the
press took, and a click that says so without the operator looking away from what they are typing.

Four decisions worth stating:

**A key element is never removed.** Its id is `key-{key_id}` for the life of the keyboard, and a
keystroke changes its *style*. `diff_scenes` then emits `UpdateOp`s, so the browser re-paints one
div; a keyboard rebuilt element-by-element would flicker the whole board on every letter, at the
exact moment the operator is watching it to see whether their keystroke registered. The dwell ring
and the flash are stable elements too, hidden by `opacity` rather than by absence, for the same
reason.

**The flash is driven by the server's clock, not by a browser timer.** `keyboard_elements` takes
`now_ms` and compares it against the press the model recorded, so the desk is authoritative about
what has been pressed and the browser only draws it. A `setTimeout` in the surface would be a
second opinion about when a keystroke happened — and `src/surface/` may not hold one.

**This module names its own colours.** `core.shell.paint` is the shell's palette and the shell is
*absent from the industrial artefact*, while the keyboard is not (spec §11.3 — see
`core.editions.manifest`). Importing it here would give the industrial build a module that imports
one it does not ship. The keys are painted like chrome and the values agree with `paint`'s by
inspection, which `tests/test_stage7_feedback.py` checks against guidance's own WCAG helper.

**The click is not garnish.** With no tactile confirmation it is the only signal that does not
require looking at the key, so a repeat clicks as well as a press: a held backspace deleting eight
characters should sound like eight deletions. `NullClick` is the honest default — this desk has no
tone output — and it is named for what it does rather than pretending to be a system sound.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from core.input.correction import CorrectionCandidate
from core.input.keyboard import KeyboardState, KeyEvent
from core.input.layout import Key, KeyboardLayout, character_for
from core.surface.scene import RectMM, SceneElement
from core.telemetry import LatencyBudget

#: From a `KeyEvent` to a broadcast scene. Deliberately *not* in `STAGE0_BUDGETS`: those seven are
#: the spec §3.4 table, pinned by value in `tests/test_stage5_5_architecture.py`, and a keyboard is
#: not one of its rows. 40 ms is a third of the 120 ms at which a key stops feeling connected to
#: the finger, leaving the transport its own 10 ms.
KEY_FEEDBACK_BUDGET_MS = 40.0
KEY_FEEDBACK_STAGE = "key_feedback"
KEY_FEEDBACK_BUDGET = LatencyBudget(KEY_FEEDBACK_STAGE, KEY_FEEDBACK_BUDGET_MS)

#: How long a pressed key stays lit. Long enough to be seen at 30 Hz — two frames — and shorter
#: than the lockout, so two deliberate presses of one key flash twice.
KEY_FLASH_MS = 60.0

#: The suggestion strip: three slots across the top of the block, above the keys.
SUGGESTION_SLOTS = 3
SUGGESTION_STRIP_MM = 16.0

#: A key's id, and then the three the ring, the flash and the strip carry — deliberately *not*
#: under `KEY_ID_PREFIX`. A caller picking the keys out of a scene does it by prefix, and
#: `key-dwell` would be read as a key called `dwell`: a stray element rather than a visible mistake.
KEY_ID_PREFIX = "key-"
DWELL_ID = "keyboard-dwell"
FLASH_ID = "keyboard-flash"
SUGGESTION_ID_PREFIX = "keyboard-suggestion-"
ROLE_PROPERTY = "--key-role"

KEY_FILL = "rgba(28, 28, 28, 0.92)"
KEY_ACTIVE_FILL = "rgba(52, 52, 52, 0.94)"
FLASH_FILL = "rgba(127, 224, 127, 0.85)"
TEXT_COLOUR = "rgb(255, 255, 255)"
SUGGESTION_FILL = "rgba(12, 12, 12, 0.82)"
EDGE_COLOUR = "rgb(120, 120, 120)"
LABEL_FONT_SIZE = "9px"

#: Z-order inside the block: keys, then the ring over the key it belongs to, then the flash.
KEY_Z = 0
DWELL_Z = 1
FLASH_Z = 2


@runtime_checkable
class KeyClick(Protocol):
    """A sound, once per keystroke. No arguments: what was typed is none of its business."""

    def click(self) -> None: ...


class NullClick:
    """A click for a desk with no tone output, and for the suite. Counts, so a test can bind."""

    def __init__(self) -> None:
        self.clicks = 0

    def click(self) -> None:
        self.clicks += 1


def announce(events: Sequence[KeyEvent], click: KeyClick) -> int:
    """One click per event, repeats included. Returns how many were made."""
    for _ in events:
        click.click()
    return len(events)


def keyboard_size_mm(layout: KeyboardLayout) -> tuple[float, float]:
    """The whole block: the suggestion strip and the keys under it."""
    return (layout.size_mm[0], layout.size_mm[1] + SUGGESTION_STRIP_MM)


def key_style(*, active: bool, progress: float) -> dict[str, str]:
    return {
        ROLE_PROPERTY: "key",
        "--key-active": "1" if active else "0",
        "--key-progress": f"{progress:.2f}",
        "background": KEY_ACTIVE_FILL if active else KEY_FILL,
        "border-radius": "2px",
        "box-shadow": f"inset 0 0 0 1px {EDGE_COLOUR}",
        "color": TEXT_COLOUR,
        "font-size": LABEL_FONT_SIZE,
        "text-align": "center",
        "overflow": "hidden",
        "white-space": "nowrap",
    }


def suggestion_style() -> dict[str, str]:
    return {
        ROLE_PROPERTY: "key-suggestion",
        "background": SUGGESTION_FILL,
        "border-radius": "2px",
        "color": TEXT_COLOUR,
        "font-size": LABEL_FONT_SIZE,
        "text-align": "center",
        "overflow": "hidden",
        "white-space": "nowrap",
    }


def keyboard_elements(
    layout: KeyboardLayout,
    state: KeyboardState,
    suggestions: Sequence[CorrectionCandidate] = (),
    *,
    origin_mm: tuple[float, float],
    now_ms: float,
) -> tuple[SceneElement, ...]:
    """The whole keyboard as scene elements, in desk millimetres.

    `layout` is expected in block-local coordinates — `build_layout` over an area at the origin —
    and `origin_mm` is where the block's top-left corner sits on the desk. The keys are offset by
    `SUGGESTION_STRIP_MM` below it, because the strip is above them.
    """
    origin_x, origin_y = origin_mm
    keys_y = origin_y + SUGGESTION_STRIP_MM
    elements: list[SceneElement] = []

    for key in layout.keys:
        active = state.active_key == key.id
        elements.append(
            SceneElement(
                id=f"{KEY_ID_PREFIX}{key.id}",
                kind="rect",
                bounds=_shifted(key.bounds_mm, origin_x, keys_y),
                z=KEY_Z,
                content=_label(key, state),
                style=key_style(active=active, progress=state.progress if active else 0.0),
                interactive=True,
            )
        )

    anchor = state.active_key or layout.keys[0].id
    ring_bounds = _shifted(layout.key(anchor).bounds_mm, origin_x, keys_y)
    elements.append(
        SceneElement(
            id=DWELL_ID,
            kind="ring",
            bounds=ring_bounds,
            z=DWELL_Z,
            style={
                ROLE_PROPERTY: "key-dwell",
                "progress": state.progress if state.active_key is not None else 0.0,
                "complete": False,
                "opacity": "1" if state.active_key is not None else "0",
            },
        )
    )

    flashing = _flashing(state, now_ms)
    flash_key = state.pressed_key if state.pressed_key is not None else layout.keys[0].id
    elements.append(
        SceneElement(
            id=FLASH_ID,
            kind="rect",
            bounds=_shifted(layout.key(flash_key).bounds_mm, origin_x, keys_y),
            z=FLASH_Z,
            style={
                ROLE_PROPERTY: "key-flash",
                "background": FLASH_FILL,
                "border-radius": "2px",
                "opacity": "1" if flashing else "0",
            },
        )
    )

    slot_w = layout.size_mm[0] / SUGGESTION_SLOTS
    for index, candidate in enumerate(suggestions[:SUGGESTION_SLOTS]):
        elements.append(
            SceneElement(
                id=f"{SUGGESTION_ID_PREFIX}{index}",
                kind="text",
                bounds=RectMM(
                    x_mm=origin_x + index * slot_w,
                    y_mm=origin_y,
                    w_mm=slot_w - 1.0,
                    h_mm=SUGGESTION_STRIP_MM - 1.0,
                ),
                z=KEY_Z,
                content=candidate.word,
                style=suggestion_style(),
                interactive=True,
            )
        )
    return tuple(elements)


def _flashing(state: KeyboardState, now_ms: float) -> bool:
    if state.pressed_key is None or state.pressed_at_ms is None:
        return False
    since = now_ms - state.pressed_at_ms
    return 0.0 <= since < KEY_FLASH_MS


def _label(key: Key, state: KeyboardState) -> str:
    """What the key says — asked of the *effective* layer, not of the layout it was built on.

    A layout is built per layer, so a board built on `lower` with shift held would otherwise show
    lower-case letters and then type capitals: the one lie a key must not tell, because the
    operator has no travel or click to check it against. `character_for` is the same function the
    model uses to decide what to emit, so the two cannot disagree.
    """
    character = character_for(key.id, state.effective_layer())
    return character if character is not None else key.label


def _shifted(bounds: RectMM, dx_mm: float, dy_mm: float) -> RectMM:
    return RectMM(
        x_mm=bounds.x_mm + dx_mm, y_mm=bounds.y_mm + dy_mm, w_mm=bounds.w_mm, h_mm=bounds.h_mm
    )


__all__ = [
    "DWELL_ID",
    "FLASH_ID",
    "KEY_ACTIVE_FILL",
    "KEY_FEEDBACK_BUDGET",
    "KEY_FEEDBACK_BUDGET_MS",
    "KEY_FEEDBACK_STAGE",
    "KEY_FILL",
    "KEY_FLASH_MS",
    "KEY_ID_PREFIX",
    "ROLE_PROPERTY",
    "SUGGESTION_ID_PREFIX",
    "SUGGESTION_SLOTS",
    "SUGGESTION_STRIP_MM",
    "TEXT_COLOUR",
    "KeyClick",
    "NullClick",
    "announce",
    "key_style",
    "keyboard_elements",
    "keyboard_size_mm",
    "suggestion_style",
]
