"""Stage 7 Task 1: a keyboard the desk can actually hit.

The one claim worth more than the rest: key size is a function of the desk's measured accuracy,
not a designer's preference. A 19 mm key on a desk whose registration is off by 6 mm at the 95th
percentile is a key whose centre and whose *apparent* centre are a quarter of a key apart, in the
same direction every time. That is not a slip a suggestion strip can repair — the whole row is
wrong in the same way — so the pitch scales and an area too small to hold it is refused.
"""

from __future__ import annotations

import pytest

from core.desk_sense.models import CalibrationAccuracy
from core.editions.manifest import DEVELOPER, INDUSTRIAL, WORKSHOP
from core.input.layout import (
    ACCURACY_KEY_FACTOR,
    KEY_GAP_MM,
    MIN_KEY_PITCH_MM,
    KeyboardTooSmall,
    build_layout,
    minimum_pitch_mm,
    required_size_mm,
)
from core.shell.models import PanelKind
from core.surface.scene import RectMM

#: A well-calibrated desk: 1.5 mm at p95, so the 19 mm floor governs.
GOOD = CalibrationAccuracy(rms_mm=0.9, p95_mm=1.5, inlier_count=40, sample_count=42)

#: A poorly-calibrated one: 6 mm at p95, so the accuracy governs and keys grow to 24 mm.
COARSE = CalibrationAccuracy(rms_mm=4.1, p95_mm=6.0, inlier_count=30, sample_count=42)

#: Room for either: 300 x 120 mm is a keyboard-sized patch of desk in front of the operator.
AREA = RectMM(x_mm=120.0, y_mm=400.0, w_mm=300.0, h_mm=120.0)


def test_key_pitch_scales_with_calibration_error() -> None:
    assert minimum_pitch_mm(GOOD) == MIN_KEY_PITCH_MM
    assert minimum_pitch_mm(COARSE) == 24.0
    assert COARSE.p95_mm * ACCURACY_KEY_FACTOR == 24.0

    fine = build_layout(AREA, GOOD)
    coarse = build_layout(AREA, COARSE)
    assert fine.key_pitch_mm == 19.0
    assert coarse.key_pitch_mm == 24.0
    # And the keys really are bigger, not just the number: the drawn size follows the pitch.
    assert coarse.key("q").bounds_mm.w_mm == 24.0 - KEY_GAP_MM
    assert fine.key("q").bounds_mm.w_mm == 19.0 - KEY_GAP_MM


def test_small_area_raises_rather_than_shrinking_keys() -> None:
    small = RectMM(x_mm=0.0, y_mm=0.0, w_mm=120.0, h_mm=60.0)
    with pytest.raises(KeyboardTooSmall) as raised:
        build_layout(small, GOOD)
    message = str(raised.value)
    # The refusal names the size that would have worked, so the operator is not left guessing.
    needed_w, needed_h = required_size_mm(GOOD)
    assert f"{needed_w:.0f}" in message
    assert f"{needed_h:.0f}" in message
    assert needed_w == 11.5 * 19.0
    assert needed_h == 4.0 * 19.0
    # An area that fits at 19 mm but not at 24 mm is refused on the coarse desk and only there.
    tight = RectMM(x_mm=0.0, y_mm=0.0, w_mm=needed_w, h_mm=needed_h)
    assert build_layout(tight, GOOD).key_pitch_mm == 19.0
    with pytest.raises(KeyboardTooSmall):
        build_layout(tight, COARSE)


def test_keys_do_not_overlap() -> None:
    keys = build_layout(AREA, COARSE).keys
    # 26 letters, and five keys that are not letters: shift, backspace, enter, layer, space.
    assert len(keys) == 31, [key.id for key in keys]
    for index, first in enumerate(keys):
        for second in keys[index + 1 :]:
            a, b = first.bounds_mm, second.bounds_mm
            apart = (
                a.x_mm + a.w_mm <= b.x_mm
                or b.x_mm + b.w_mm <= a.x_mm
                or a.y_mm + a.h_mm <= b.y_mm
                or b.y_mm + b.h_mm <= a.y_mm
            )
            assert apart, f"{first.id} overlaps {second.id}"


def test_keys_fit_inside_the_area() -> None:
    layout = build_layout(AREA, COARSE)
    for key in layout.keys:
        bounds = key.bounds_mm
        assert bounds.x_mm >= AREA.x_mm
        assert bounds.y_mm >= AREA.y_mm
        assert bounds.x_mm + bounds.w_mm <= AREA.x_mm + AREA.w_mm
        assert bounds.y_mm + bounds.h_mm <= AREA.y_mm + AREA.h_mm
    # And the keyboard reports the size it used rather than the area it was given: a pitch
    # stretched to fill the desk would put the outer keys beyond a hand's reach.
    assert layout.size_mm == (11.5 * 24.0, 4.0 * 24.0)
    assert layout.size_mm[0] < AREA.w_mm


def test_at_returns_none_between_keys() -> None:
    layout = build_layout(AREA, GOOD)
    q = layout.key("q")
    assert layout.at(q.centre_mm()) is q
    # One millimetre into the gap on the right-hand side of `q`: inside no key at all.
    gap = (q.bounds_mm.x_mm + q.bounds_mm.w_mm + KEY_GAP_MM / 2.0, q.centre_mm()[1])
    assert layout.at(gap) is None
    # And well outside the keyboard is also `None`, rather than the nearest edge key.
    assert layout.at((AREA.x_mm - 50.0, AREA.y_mm - 50.0)) is None
    # Paired positive over the whole board: every key centre finds its own key.
    for key in layout.keys:
        assert layout.at(key.centre_mm()) is key


def test_layers_share_geometry() -> None:
    lower = build_layout(AREA, GOOD, layer="lower")
    upper = build_layout(AREA, GOOD, layer="upper")
    symbols = build_layout(AREA, GOOD, layer="symbols")

    for other in (upper, symbols):
        assert [key.id for key in other.keys] == [key.id for key in lower.keys]
        assert [key.bounds_mm for key in other.keys] == [key.bounds_mm for key in lower.keys]
    # The outputs *do* change, or the layers would be pointless.
    assert lower.key("q").output == "q"
    assert upper.key("q").output == "Q"
    assert symbols.key("q").output == "1"
    assert symbols.key("q").label == "1"
    # A finger resting on `q` is still on the same key after a layer change, which is the point.
    assert symbols.at(lower.key("q").centre_mm()) is symbols.key("q")


def test_space_is_the_widest_key() -> None:
    layout = build_layout(AREA, GOOD)
    widest = max(layout.keys, key=lambda key: key.bounds_mm.w_mm)
    assert widest.id == "space"
    assert widest.output == " "
    # Bounded from both sides: wider than every other key, and not the whole board.
    others = [key.bounds_mm.w_mm for key in layout.keys if key.id != "space"]
    assert widest.bounds_mm.w_mm > max(others)
    assert widest.bounds_mm.w_mm < layout.size_mm[0]


def test_backspace_is_at_least_one_and_a_half_pitches() -> None:
    layout = build_layout(AREA, GOOD)
    backspace = layout.key("backspace")
    assert backspace.kind == "backspace"
    assert backspace.bounds_mm.w_mm >= 1.5 * layout.key_pitch_mm - KEY_GAP_MM
    # It produces no character of its own; `KeyboardModel` reads the kind, never the output.
    assert backspace.output == ""
    assert layout.key("enter").output == "\n"
    assert layout.key("shift").kind == "modifier"
    assert layout.key("layer").kind == "layer"


def test_industrial_manifest_forbids_host_injection_and_cast_but_not_the_keyboard() -> None:
    """Spec §11.3 puts *Input* in every edition and *Computer control* in the desktop ones.

    So the keyboard ships everywhere — a bench with no keyboard typing a serial into a production
    record is the industrial case for it — and typing into the *host* does not. That is one module,
    `core.input.host`, which is why the manifest names module paths rather than packages.
    """
    assert INDUSTRIAL.excludes("core.input.host")
    assert INDUSTRIAL.excludes("core.cast")
    assert INDUSTRIAL.excludes("core.cast.controller")
    assert not INDUSTRIAL.excludes("core.input.layout")
    assert not INDUSTRIAL.excludes("core.input.keyboard")
    # A workshop bench may buy computer control, so cast is not excluded there.
    assert not WORKSHOP.excludes("core.cast")
    assert not WORKSHOP.excludes("core.input.host")
    assert not DEVELOPER.excludes("core.cast")
    # And the two new panel kinds exist, which is the deliberate Stage 6B update.
    assert PanelKind.keyboard.value == "keyboard"
    assert PanelKind.cast.value == "cast"
