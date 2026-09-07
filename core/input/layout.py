"""Where the keys are, and how big the desk's own accuracy says they may be.

Pure geometry in desk millimetres. No clock, no hand, no scene: `core.input.keyboard` decides
when a key is pressed and `core.input.feedback` decides what it looks like.

Two decisions this module exists to hold:

**Key size is derived, never chosen.** A key smaller than the desk can resolve is a mistype the
correction layer cannot fix, because the error is systematic rather than a slip: every finger aimed
at that key lands in the same wrong place. So the pitch is `max(MIN_KEY_PITCH_MM, p95 * 4)` and a
desk with a 6 mm p95 gets 24 mm keys whether it likes it or not. `MIN_KEY_PITCH_MM` is 19 mm — a
physical keyboard's pitch — because a projected key smaller than a real one has nothing to
recommend it.

**An area too small raises rather than shrinking.** `KeyboardTooSmall` names the size that would
have worked. Fitting a keyboard into a space that cannot hold it produces something that looks like
a keyboard and types like a coin slot, and the operator has no way to tell which they have.

The three layers share every key's bounds and id, so switching layer never moves a finger's target:
a key is named for its lower-case letter — `at(point)` on the symbols layer still returns the key
called `q`, whose label is then `1`. Positions are what the geometry is about; characters are what
the layer is about.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.desk_sense.models import CalibrationAccuracy
from core.surface.scene import RectMM

KeyId = str

KeyKind = Literal["char", "modifier", "space", "backspace", "enter", "layer"]
KeyboardLayer = Literal["lower", "upper", "symbols"]

#: A physical keyboard's key pitch. The floor, not the default.
MIN_KEY_PITCH_MM = 19.0

#: How much bigger than the desk's 95th-percentile registration error a key has to be. Four is the
#: same order as `core.desk_sense.models.ACCURACY_SAFETY_FACTOR`'s reasoning applied to a target
#: rather than a tolerance: a finger aimed at a key centre may be off by p95 in any direction, and
#: half a key of margin on each side is what keeps that inside the key.
ACCURACY_KEY_FACTOR = 4.0

#: The gap between two keys, in millimetres, subtracted from the pitch to get a key's drawn size.
#: The gap is real: `at()` returns `None` between keys rather than snapping to the nearest one.
KEY_GAP_MM = 2.0

#: The three rows of letters, named by the lower layer because that is what a key is *called*.
_ROWS: tuple[str, str, str] = ("qwertyuiop", "asdfghjkl", "zxcvbnm")

#: What each of those positions produces on the other two layers. Row-for-row the same length as
#: `_ROWS`: `build_layout` zips them with `strict=True`, so a typo is a `ValueError` on the first
#: build rather than a key that types nothing.
_SYMBOLS: tuple[str, str, str] = ("1234567890", "-/:;()$&@", ".,?!'\"*")

#: Key spans, in pitches. Space is the widest key on the board because it is the one target a
#: thumb finds without looking, and backspace is the one a hand reaches for when it is already
#: wrong — both are sized for that rather than for symmetry.
SPACE_SPAN = 6.0
BACKSPACE_SPAN = 1.5
ENTER_SPAN = 2.0
MODIFIER_SPAN = 1.5

#: The widest row, in pitches: ten letters and a backspace. The keyboard's required width.
TOTAL_SPAN = 10.0 + BACKSPACE_SPAN
ROW_COUNT = 4


class KeyboardTooSmall(ValueError):
    """The area cannot hold keys at the pitch this desk's accuracy requires."""


class Key(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: KeyId = Field(min_length=1)
    label: str
    output: str
    bounds_mm: RectMM
    row: int = Field(ge=0)
    kind: KeyKind

    def centre_mm(self) -> tuple[float, float]:
        return (
            self.bounds_mm.x_mm + self.bounds_mm.w_mm / 2.0,
            self.bounds_mm.y_mm + self.bounds_mm.h_mm / 2.0,
        )

    def contains(self, point_mm: tuple[float, float]) -> bool:
        bounds = self.bounds_mm
        return (
            bounds.x_mm <= point_mm[0] <= bounds.x_mm + bounds.w_mm
            and bounds.y_mm <= point_mm[1] <= bounds.y_mm + bounds.h_mm
        )


class KeyboardLayout(BaseModel):
    model_config = ConfigDict(frozen=True)

    keys: tuple[Key, ...]
    size_mm: tuple[float, float]
    key_pitch_mm: float = Field(gt=0.0)
    layer: KeyboardLayer

    def key(self, key_id: KeyId) -> Key:
        for candidate in self.keys:
            if candidate.id == key_id:
                return candidate
        raise KeyError(key_id)

    def keys_in_row(self, row: int) -> tuple[Key, ...]:
        return tuple(key for key in self.keys if key.row == row)

    def at(self, point_mm: tuple[float, float]) -> Key | None:
        """The key under a point, or `None` — including in the gap between two keys.

        No nearest-key fallback: a point in the gap is a point the operator has not committed to,
        and turning it into a keystroke would make `core.input.correction`'s deliberate,
        visible, suggestion-only repair compete with an invisible guess made here.
        """
        for key in self.keys:
            if key.contains(point_mm):
                return key
        return None


def minimum_pitch_mm(accuracy: CalibrationAccuracy) -> float:
    """The smallest key pitch this desk may draw, in millimetres."""
    return max(MIN_KEY_PITCH_MM, accuracy.p95_mm * ACCURACY_KEY_FACTOR)


def required_size_mm(accuracy: CalibrationAccuracy) -> tuple[float, float]:
    """The area a keyboard needs on this desk, so a refusal can say what would have worked."""
    pitch = minimum_pitch_mm(accuracy)
    return (TOTAL_SPAN * pitch, ROW_COUNT * pitch)


def _characters(layer: KeyboardLayer, row: int) -> str:
    if layer == "symbols":
        return _SYMBOLS[row]
    lower = _ROWS[row]
    return lower.upper() if layer == "upper" else lower


def character_for(key_id: KeyId, layer: KeyboardLayer) -> str | None:
    """What the key called `key_id` produces on `layer`, or `None` if it is not a letter key.

    `KeyboardModel` needs this because the layers share geometry: a finger is on the key called
    `q` whichever layer is up, and only the character changes. Deriving it here rather than
    rebuilding a layout per keystroke keeps one table, so `symbols` cannot drift between the two.
    """
    for row, letters in enumerate(_ROWS):
        if key_id in letters:
            return _characters(layer, row)[letters.index(key_id)]
    return None


def build_layout(
    area_mm: RectMM,
    accuracy: CalibrationAccuracy,
    *,
    layer: KeyboardLayer = "lower",
) -> KeyboardLayout:
    """A four-row QWERTY inside `area_mm`, at the pitch `accuracy` permits.

    Raises `KeyboardTooSmall` when the area cannot hold it. The keyboard is laid out from the
    area's top-left corner at exactly the required size, so a larger area leaves room to the right
    and below rather than stretching keys — a pitch wider than a hand's span is its own defect.
    """
    pitch = minimum_pitch_mm(accuracy)
    needed_w, needed_h = required_size_mm(accuracy)
    if area_mm.w_mm < needed_w or area_mm.h_mm < needed_h:
        raise KeyboardTooSmall(
            f"a {area_mm.w_mm:.0f} x {area_mm.h_mm:.0f} mm area cannot hold a keyboard at the "
            f"{pitch:.0f} mm pitch this desk's {accuracy.p95_mm:.1f} mm p95 accuracy requires: "
            f"{needed_w:.0f} x {needed_h:.0f} mm is the smallest that fits"
        )

    keys: list[Key] = []

    def add(
        key_id: KeyId,
        label: str,
        output: str,
        kind: KeyKind,
        row: int,
        at: float,
        span: float,
    ) -> float:
        x = area_mm.x_mm + at * pitch
        y = area_mm.y_mm + row * pitch
        keys.append(
            Key(
                id=key_id,
                label=label,
                output=output,
                bounds_mm=RectMM(
                    x_mm=x,
                    y_mm=y,
                    w_mm=span * pitch - KEY_GAP_MM,
                    h_mm=pitch - KEY_GAP_MM,
                ),
                row=row,
                kind=kind,
            )
        )
        return at + span

    for row in range(3):
        cursor = MODIFIER_SPAN if row == 2 else 0.0
        if row == 2:
            add("shift", "shift", "", "modifier", row, 0.0, MODIFIER_SPAN)
        for name, character in zip(_ROWS[row], _characters(layer, row), strict=True):
            cursor = add(name, character, character, "char", row, cursor, 1.0)
        if row == 0:
            add("backspace", "⌫", "", "backspace", row, cursor, BACKSPACE_SPAN)
        elif row == 1:
            add("enter", "⏎", "\n", "enter", row, cursor, ENTER_SPAN)
        else:
            add("layer", "?123", "", "layer", row, cursor, MODIFIER_SPAN)

    add("space", "space", " ", "space", 3, (TOTAL_SPAN - SPACE_SPAN) / 2.0, SPACE_SPAN)

    return KeyboardLayout(
        keys=tuple(keys), size_mm=(needed_w, needed_h), key_pitch_mm=pitch, layer=layer
    )


__all__ = [
    "ACCURACY_KEY_FACTOR",
    "BACKSPACE_SPAN",
    "ENTER_SPAN",
    "KEY_GAP_MM",
    "MIN_KEY_PITCH_MM",
    "MODIFIER_SPAN",
    "ROW_COUNT",
    "SPACE_SPAN",
    "TOTAL_SPAN",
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
