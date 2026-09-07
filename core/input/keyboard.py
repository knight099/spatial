"""When a projected key is pressed, and the only place a `KeyEvent` is made.

A key on a desk has no travel and no click, so every property a physical key gets for free has to
be decided here. The four that matter:

**Dwell, not tap.** 320 ms rather than Stage 1's 700 ms, because typing is a repeated action and a
selection is not; and per key, because a hand crossing the row to `p` passes over eight keys and
must produce none of them. A new key restarts the timer, so a slide emits nothing at all.

**A press ends when the finger leaves, not when the timer runs out again.** A resting fingertip
would otherwise fire every 320 ms — "hheelllloo". So a press latches, and the latch clears only
once the finger has been off that key for `lockout_ms`: a one-frame detector dropout is not a
release. That makes a deliberate second press cost `lockout_ms + dwell_ms`, which is why
`KEY_DOUBLE_TAP_MS` is larger than their sum.

**Repeat is for the two keys a hand holds down on purpose** — a character and backspace. Held
`enter` submitting a form eleven times is a different kind of accident from a doubled letter.

**`KeyEvent.origin` is a single-valued literal.** It is the type-level proof that no keystroke was
synthesised from a camera or a model: `core.input.host` refuses anything else, and every event in
this system is constructed in this module. Widening that literal is how OCR text learns to type.

Board state — the layer, shift and caps lock — is shared, because a keyboard has one shift no
matter how many hands are on it. Dwell is per hand, because a left index resting on `f` must not
block a right index on `j`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.input.layout import Key, KeyboardLayer, KeyboardLayout, KeyId, character_for

#: How long a fingertip holds a key before it takes.
KEY_DWELL_MS = 320.0

#: How long after a press the same key stays latched once the finger is off it. Short enough that
#: a deliberate double letter is comfortable, long enough that a dropped frame is not a release.
KEY_LOCKOUT_MS = 120.0

#: Held-key auto-repeat: the wait before the first repeat, then the gap between them.
KEY_REPEAT_DELAY_MS = 600.0
KEY_REPEAT_INTERVAL_MS = 120.0

#: Two shift presses inside this window lock caps. Necessarily larger than
#: `KEY_LOCKOUT_MS + KEY_DWELL_MS` (440 ms), which is the soonest a second press can physically
#: arrive — a window below that could never be met, and a caps lock nobody can reach is a bug that
#: looks like a decision.
KEY_DOUBLE_TAP_MS = 900.0

#: The kinds that repeat when held. Not `enter` — a held enter submitting eleven times is worse
#: than a held enter doing nothing — and not a modifier, which has no repeat to give.
REPEATING_KINDS = frozenset({"char", "backspace"})


class KeyEvent(BaseModel):
    """One keystroke. `origin` has exactly one value on purpose — see the module docstring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: KeyId = Field(min_length=1)
    output: str
    at_ms: float
    kind: Literal["press", "repeat"]
    origin: Literal["hit_test"] = "hit_test"


def effective_layer(layer: KeyboardLayer, *, shift_held: bool, caps_lock: bool) -> KeyboardLayer:
    """Which layer's characters a keystroke produces, given the board's modifiers.

    A free function because both the model (deciding what to emit) and the feedback (deciding what
    to paint on a key) need the same answer, and a key that shows `a` while typing `A` is the one
    lie a projected keyboard must not tell.
    """
    if layer == "symbols":
        return "symbols"
    return "upper" if (shift_held or caps_lock) else "lower"


class KeyboardState(BaseModel):
    """What the desk should be drawing: whose finger is where, and which layer is up."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    layer: KeyboardLayer
    active_key: KeyId | None
    progress: float = Field(ge=0.0, le=1.0)
    shift_held: bool
    caps_lock: bool
    #: The last key this hand actually fired, and when. Held so the desk — not a browser timer —
    #: decides how long a press is lit; `None` until this hand has typed something.
    pressed_key: KeyId | None = None
    pressed_at_ms: float | None = None

    def effective_layer(self) -> KeyboardLayer:
        return effective_layer(self.layer, shift_held=self.shift_held, caps_lock=self.caps_lock)


@dataclass
class _Track:
    """One hand's dwell, and the key it is still latched on."""

    key_id: KeyId | None = None
    since_ms: float = 0.0
    progress: float = 0.0
    pressed: bool = False
    last_emit_ms: float = 0.0
    repeats: int = 0
    #: The key this hand pressed and has since left; suppressed until `lockout_ms` has passed.
    latched_key: KeyId | None = None
    left_latched_at_ms: float = 0.0
    #: The last keystroke this hand produced, for the press flash.
    fired_key: KeyId | None = None
    fired_at_ms: float | None = None


@dataclass
class KeyboardModel:
    """Per-key dwell typing over a `KeyboardLayout`. Holds no clock: times arrive as `t_ms`."""

    layout: KeyboardLayout
    dwell_ms: float = KEY_DWELL_MS
    lockout_ms: float = KEY_LOCKOUT_MS
    repeat_delay_ms: float = KEY_REPEAT_DELAY_MS
    repeat_interval_ms: float = KEY_REPEAT_INTERVAL_MS
    _tracks: dict[str, _Track] = field(default_factory=dict, init=False, repr=False)
    _layer: KeyboardLayer = field(default="lower", init=False)
    _shift_held: bool = field(default=False, init=False)
    _caps_lock: bool = field(default=False, init=False)
    _last_shift_ms: float | None = field(default=None, init=False)

    # --- reading ---------------------------------------------------------------

    def state(self, hand_id: str) -> KeyboardState:
        track = self._tracks.get(hand_id, _Track())
        return KeyboardState(
            layer=self._layer,
            active_key=track.key_id,
            progress=track.progress,
            shift_held=self._shift_held,
            caps_lock=self._caps_lock,
            pressed_key=track.fired_key,
            pressed_at_ms=track.fired_at_ms,
        )

    def effective_layer(self) -> KeyboardLayer:
        """Which layer's characters a keystroke would produce right now."""
        return effective_layer(self._layer, shift_held=self._shift_held, caps_lock=self._caps_lock)

    # --- writing ---------------------------------------------------------------

    def forget(self, hand_id: str) -> None:
        self._tracks.pop(hand_id, None)

    def reset(self) -> None:
        """Forget every hand and every modifier. The layer goes back to `lower`."""
        self._tracks.clear()
        self._layer = "lower"
        self._shift_held = False
        self._caps_lock = False
        self._last_shift_ms = None

    def update(
        self, hand_id: str, point_mm: tuple[float, float] | None, t_ms: float
    ) -> tuple[KeyEvent, ...]:
        """Advance one hand to `t_ms`, returning whatever keystrokes that produced."""
        track = self._tracks.setdefault(hand_id, _Track(since_ms=t_ms))
        key = self.layout.at(point_mm) if point_mm is not None else None

        if key is None or key.id != track.key_id:
            self._leave(track, t_ms)
            track.key_id = key.id if key is not None else None
            track.since_ms = t_ms
            track.pressed = False
            track.repeats = 0

        if key is None:
            track.progress = 0.0
            return ()

        if track.latched_key == key.id:
            if t_ms - track.left_latched_at_ms < self.lockout_ms:
                # Still latched: hold the dwell at its start so the lockout is a real delay
                # rather than a head start on the next press.
                track.since_ms = t_ms
                track.progress = 0.0
                return ()
            track.latched_key = None
            # The dwell may not start before the lockout ended, even if no frame arrived while it
            # was running: a detector that skipped those frames must not buy a head start on the
            # next press, or a dropped frame becomes the doubled letter the lockout exists to stop.
            track.since_ms = max(track.since_ms, track.left_latched_at_ms + self.lockout_ms)

        if not track.pressed:
            elapsed = t_ms - track.since_ms
            track.progress = min(1.0, max(0.0, elapsed / self.dwell_ms))
            if elapsed < self.dwell_ms:
                return ()
            track.pressed = True
            track.repeats = 0
            track.last_emit_ms = t_ms
            # Recorded even for a modifier or a layer key, which produce no `KeyEvent`: the flash
            # answers the finger, and a shift that lit nothing would read as a missed press.
            track.fired_key = key.id
            track.fired_at_ms = t_ms
            return self._fire(key, t_ms, "press")

        track.progress = 1.0
        if key.kind not in REPEATING_KINDS:
            return ()
        due = self.repeat_delay_ms if track.repeats == 0 else self.repeat_interval_ms
        if t_ms - track.last_emit_ms < due:
            return ()
        track.repeats += 1
        track.last_emit_ms = t_ms
        track.fired_key = key.id
        track.fired_at_ms = t_ms
        return self._fire(key, t_ms, "repeat")

    # --- internals -------------------------------------------------------------

    def _leave(self, track: _Track, t_ms: float) -> None:
        if track.pressed and track.key_id is not None:
            track.latched_key = track.key_id
            track.left_latched_at_ms = t_ms

    def _fire(
        self, key: Key, t_ms: float, kind: Literal["press", "repeat"]
    ) -> tuple[KeyEvent, ...]:
        """Apply a key's meaning and return the keystrokes it produced, if any."""
        if key.kind == "modifier":
            self._press_shift(t_ms)
            return ()
        if key.kind == "layer":
            self._layer = "lower" if self._layer == "symbols" else "symbols"
            return ()

        output = key.output
        if key.kind == "char":
            character = character_for(key.id, self.effective_layer())
            if character is None:  # pragma: no cover - a char key is always in `_ROWS`
                return ()
            output = character
        if output:
            # Shift is one-shot: it applies to the next character and then lets go. Caps lock is
            # what a person reaches for when they meant more than one.
            self._shift_held = False
        return (KeyEvent(key_id=key.id, output=output, at_ms=t_ms, kind=kind),)

    def _press_shift(self, t_ms: float) -> None:
        if self._caps_lock:
            self._caps_lock = False
            self._shift_held = False
        elif self._last_shift_ms is not None and t_ms - self._last_shift_ms <= KEY_DOUBLE_TAP_MS:
            self._caps_lock = True
            self._shift_held = False
        else:
            self._shift_held = not self._shift_held
        self._last_shift_ms = t_ms


__all__ = [
    "KEY_DOUBLE_TAP_MS",
    "KEY_DWELL_MS",
    "KEY_LOCKOUT_MS",
    "KEY_REPEAT_DELAY_MS",
    "KEY_REPEAT_INTERVAL_MS",
    "REPEATING_KINDS",
    "KeyEvent",
    "KeyboardModel",
    "KeyboardState",
    "effective_layer",
]
