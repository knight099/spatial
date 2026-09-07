"""Stage 7 Task 4: what a key with no travel and no click tells the finger that pressed it.

The failures under test are the ones that make a projected keyboard unusable rather than ugly: a
board that re-adds every key on every letter (so the whole thing blinks at the moment the operator
is checking whether their keystroke registered), a key that shows `a` while typing `A`, a flash that
lasts as long as the browser feels like, and a click that fires twice for one press.
"""

from __future__ import annotations

import itertools
import json
import os
import pathlib
import re

from core.desk_sense.models import CalibrationAccuracy
from core.guidance.theme import MIN_CONTRAST_RATIO, contrast_ratio
from core.input.correction import CorrectionCandidate, Corrector
from core.input.feedback import (
    DWELL_ID,
    FLASH_ID,
    KEY_FEEDBACK_BUDGET,
    KEY_FEEDBACK_BUDGET_MS,
    KEY_FLASH_MS,
    KEY_ID_PREFIX,
    ROLE_PROPERTY,
    SUGGESTION_ID_PREFIX,
    SUGGESTION_SLOTS,
    SUGGESTION_STRIP_MM,
    TEXT_COLOUR,
    KeyClick,
    NullClick,
    announce,
    keyboard_elements,
    keyboard_size_mm,
)
from core.input.keyboard import KEY_DWELL_MS, KEY_REPEAT_DELAY_MS, KeyboardModel, KeyboardState
from core.input.layout import build_layout
from core.surface import UpdateOp, diff_scenes
from core.surface.scene import RectMM, Scene, SceneElement
from core.telemetry import LatencyRecorder, StageTimer

REPO = pathlib.Path(__file__).resolve().parents[1]

#: The scene `apps/spatial-web/tests/keyboard.spec.ts` renders. Committed because Playwright cannot
#: run Python, and asserted below so it cannot drift away from what this server would send.
FIXTURE = REPO / "apps" / "spatial-web" / "tests" / "data" / "keyboard-scene.json"

ACCURACY = CalibrationAccuracy(rms_mm=0.9, p95_mm=1.5, inlier_count=40, sample_count=42)
AREA = RectMM(x_mm=0.0, y_mm=0.0, w_mm=300.0, h_mm=120.0)
ORIGIN = (40.0, 60.0)
FRAME_MS = 1000.0 / 30.0
HAND = "hand-right"

#: The same two rules the Stage 6B style test holds a panel to, for the same reason: the server
#: already stated the geometry in millimetres, and `surface.html` sets no `box-sizing`. Spelled
#: without naming that module's file, because the industrial build's text prune would read
#: "...paint.py" plus a nearby package name as this test auditing a module the edition omits.
GEOMETRY_PROPERTIES = ("position", "left", "top", "width", "height")
BOX_GROWING_PREFIXES = ("border-width", "border-style", "border-color", "padding", "margin")
CSS_PROPERTY = re.compile(r"^(--[a-z][a-z0-9-]*|[a-z][a-z0-9-]*)$")

WORDS = frozenset({"torque", "bolt", "bracket", "washer", "serial"})


def model() -> KeyboardModel:
    return KeyboardModel(layout=build_layout(AREA, ACCURACY))


def elements(
    board: KeyboardModel,
    *,
    hand: str = HAND,
    now_ms: float,
    suggestions: tuple[CorrectionCandidate, ...] = (),
) -> tuple[SceneElement, ...]:
    return keyboard_elements(
        board.layout, board.state(hand), suggestions, origin_mm=ORIGIN, now_ms=now_ms
    )


def press(board: KeyboardModel, key_id: str, *, at_ms: float = 0.0) -> float:
    """Dwell on a key until it fires, one 30 Hz frame at a time. Returns the moment it did."""
    point = board.layout.key(key_id).centre_mm()
    before = board.state(HAND).pressed_at_ms
    t = at_ms
    while t <= at_ms + KEY_DWELL_MS + 2.0 * FRAME_MS:
        board.update(HAND, point, t)
        if board.state(HAND).pressed_at_ms != before:
            return t
        t += FRAME_MS
    raise AssertionError(f"{key_id} never fired")


def by_id(drawn: tuple[SceneElement, ...]) -> dict[str, SceneElement]:
    return {element.id: element for element in drawn}


def test_element_ids_are_stable_across_a_keypress() -> None:
    """A keyboard that re-adds its keys blinks the whole board on every letter."""
    board = model()
    before = Scene(elements=elements(board, now_ms=0.0))
    fired_at = press(board, "h")
    after = Scene(elements=elements(board, now_ms=fired_at))

    ops = diff_scenes(before, after)
    assert ops != (), "nothing changed, so this would pass with the feedback deleted"
    assert all(isinstance(op, UpdateOp) for op in ops), [type(op).__name__ for op in ops]
    # And the change is confined: the key, the ring that moved onto it, and the flash.
    changed = {op.element.id for op in ops if isinstance(op, UpdateOp)}
    assert changed == {f"{KEY_ID_PREFIX}h", DWELL_ID, FLASH_ID}
    assert len(before.elements) == len(after.elements) == len(board.layout.keys) + 2


def test_active_key_shows_progress() -> None:
    board = model()
    point = board.layout.key("h").centre_mm()

    # No finger on the board at all: the ring is present but invisible, so a finger arriving
    # updates one element rather than adding one.
    idle = by_id(elements(board, now_ms=0.0))
    assert idle[DWELL_ID].style["opacity"] == "0"
    assert idle[DWELL_ID].style["progress"] == 0.0

    board.update(HAND, point, 0.0)
    board.update(HAND, point, KEY_DWELL_MS / 2.0)
    half = by_id(elements(board, now_ms=KEY_DWELL_MS / 2.0))
    ring = half[DWELL_ID]
    # A fraction, from both sides, so an unmeasured ring cannot sit inside the passing range.
    progress = ring.style["progress"]
    assert isinstance(progress, float)
    assert 0.45 < progress < 0.55, progress
    assert ring.style["opacity"] == "1"
    # The ring is over the key it belongs to, in desk millimetres.
    assert ring.bounds == half[f"{KEY_ID_PREFIX}h"].bounds
    # And the key itself says it is the active one, in a second channel: a fill as well as a ring.
    assert half[f"{KEY_ID_PREFIX}h"].style["--key-active"] == "1"
    assert half[f"{KEY_ID_PREFIX}j"].style["--key-active"] == "0"
    assert (
        half[f"{KEY_ID_PREFIX}h"].style["background"]
        != half[f"{KEY_ID_PREFIX}j"].style["background"]
    )

    # The ring reuses the renderer's existing `ring` kind rather than inventing a mechanism.
    assert ring.kind == "ring"
    assert ring.style["complete"] is False


def test_pressed_key_element_appears_for_one_flash_and_then_stops() -> None:
    board = model()
    fired_at = press(board, "h")
    assert board.state(HAND).pressed_key == "h"

    lit = by_id(elements(board, now_ms=fired_at))[FLASH_ID]
    assert lit.style["opacity"] == "1"
    assert lit.bounds == by_id(elements(board, now_ms=fired_at))[f"{KEY_ID_PREFIX}h"].bounds

    # Still lit a frame later, so the flash survives at 30 Hz rather than falling between samples.
    assert by_id(elements(board, now_ms=fired_at + FRAME_MS))[FLASH_ID].style["opacity"] == "1"
    assert KEY_FLASH_MS > FRAME_MS
    # Dark once the window has passed — decided by the desk's clock, not by a browser timer.
    dark = by_id(elements(board, now_ms=fired_at + KEY_FLASH_MS))[FLASH_ID]
    assert dark.style["opacity"] == "0"
    # And it is shorter than the press it reports, so a held key's repeats each flash separately.
    assert KEY_FLASH_MS < KEY_REPEAT_DELAY_MS


def test_a_key_shows_the_character_it_would_type() -> None:
    """The one lie a key with no travel must not tell."""
    board = model()
    lower = by_id(elements(board, now_ms=0.0))
    assert lower[f"{KEY_ID_PREFIX}a"].content == "a"

    press(board, "shift")
    assert board.state(HAND).shift_held is True
    shifted = by_id(elements(board, now_ms=0.0))
    assert shifted[f"{KEY_ID_PREFIX}a"].content == "A"
    # The geometry did not move with the label: only the character changed.
    assert shifted[f"{KEY_ID_PREFIX}a"].bounds == lower[f"{KEY_ID_PREFIX}a"].bounds

    symbols = keyboard_elements(
        build_layout(AREA, ACCURACY, layer="symbols"),
        KeyboardState(
            layer="symbols", active_key=None, progress=0.0, shift_held=False, caps_lock=False
        ),
        origin_mm=ORIGIN,
        now_ms=0.0,
    )
    assert by_id(symbols)[f"{KEY_ID_PREFIX}q"].content == "1"


def test_suggestions_render_in_three_slots_and_empty_slots_are_absent() -> None:
    board = model()
    corrector = Corrector(WORDS, board.layout, max_edits=1)
    suggestions = corrector.suggest("bolp")
    assert suggestions != ()

    drawn = elements(board, now_ms=0.0, suggestions=suggestions)
    slots = [element for element in drawn if element.id.startswith(SUGGESTION_ID_PREFIX)]
    assert [element.id for element in slots] == [
        f"{SUGGESTION_ID_PREFIX}{index}" for index in range(len(suggestions))
    ]
    assert [element.content for element in slots] == [c.word for c in suggestions]
    assert len(slots) <= SUGGESTION_SLOTS

    # An empty strip draws no slot at all — a blank rect above the keys is a target that does
    # nothing, and the operator cannot tell it from a suggestion that failed to paint.
    assert [e for e in elements(board, now_ms=0.0) if e.id.startswith(SUGGESTION_ID_PREFIX)] == []

    # More than three candidates still fill three slots, and no more.
    crowded = tuple(
        CorrectionCandidate(word=word, edits=1) for word in ("bolt", "bold", "boot", "bort")
    )
    filled = [
        e
        for e in elements(board, now_ms=0.0, suggestions=crowded)
        if e.id.startswith(SUGGESTION_ID_PREFIX)
    ]
    assert len(filled) == SUGGESTION_SLOTS

    # The strip is above the keys, inside the block, and does not overlap the top row.
    strip_bottom = max(e.bounds.y_mm + e.bounds.h_mm for e in filled)
    top_key = min(e.bounds.y_mm for e in drawn if e.id.startswith(KEY_ID_PREFIX))
    assert strip_bottom <= top_key
    assert min(e.bounds.y_mm for e in filled) == ORIGIN[1]
    assert keyboard_size_mm(board.layout)[1] == board.layout.size_mm[1] + SUGGESTION_STRIP_MM
    # And each slot is a real target rather than a hairline.
    for element in filled:
        assert element.bounds.w_mm > 24.0, element.id
        assert element.bounds.h_mm > 10.0, element.id
    # Three slots across the board's width, so they do not overlap each other.
    ordered = sorted(filled, key=lambda element: element.bounds.x_mm)
    for left, right in itertools.pairwise(ordered):
        assert left.bounds.x_mm + left.bounds.w_mm <= right.bounds.x_mm


def test_click_fires_once_per_keystroke_including_repeats() -> None:
    board = model()
    click = NullClick()
    assert isinstance(click, KeyClick)

    point = board.layout.key("h").centre_mm()
    t = 0.0
    events = 0
    while t <= KEY_DWELL_MS + KEY_REPEAT_DELAY_MS + 2.0 * FRAME_MS:
        fired = board.update(HAND, point, t)
        events += announce(fired, click)
        t += FRAME_MS
    # One press and one repeat, and one click each — a held backspace must sound like every
    # deletion it makes, not like one.
    assert events == 2
    assert click.clicks == 2

    # And a dwell that has not completed makes no sound at all.
    quiet = NullClick()
    board.reset()
    board.update(HAND, point, 0.0)
    announce(board.update(HAND, point, KEY_DWELL_MS / 2.0), quiet)
    assert quiet.clicks == 0


def test_feedback_is_built_inside_its_budget() -> None:
    board = model()
    corrector = Corrector(WORDS, board.layout, max_edits=1)
    suggestions = corrector.suggest("bolp")
    recorder = LatencyRecorder()
    press(board, "h")

    for index in range(60):
        with StageTimer(KEY_FEEDBACK_BUDGET.name, recorder):
            drawn = keyboard_elements(
                board.layout,
                board.state(HAND),
                suggestions,
                origin_mm=ORIGIN,
                now_ms=float(index),
            )
        assert len(drawn) == len(board.layout.keys) + 2 + len(suggestions)

    result = KEY_FEEDBACK_BUDGET.check(recorder)
    assert result.ok, result
    assert result.samples == 60
    # Bounded the other way: a zero would mean the timer measured nothing, and the budget is a
    # third of the 120 ms at which a key stops feeling connected to the finger.
    assert 0.0 < result.measured_ms < KEY_FEEDBACK_BUDGET_MS
    assert KEY_FEEDBACK_BUDGET_MS == 40.0


def test_no_style_can_move_or_grow_a_key() -> None:
    board = model()
    corrector = Corrector(WORDS, board.layout, max_edits=1)
    drawn = elements(board, now_ms=0.0, suggestions=corrector.suggest("bolp"))
    assert len(drawn) > len(board.layout.keys)

    for element in drawn:
        assert element.style, element.id
        for key in element.style:
            assert CSS_PROPERTY.match(key) is not None, f"{element.id}: {key}"
            assert key not in GEOMETRY_PROPERTIES, f"{element.id}: {key}"
            assert not key.startswith(BOX_GROWING_PREFIXES), f"{element.id}: {key}"
            assert key != "border", element.id
        # Every element says which part of the keyboard it is, and puts light on the desk.
        assert element.style[ROLE_PROPERTY]
        painting = set(element.style) - {ROLE_PROPERTY, "--key-active", "--key-progress"}
        assert painting & {"background", "color", "opacity", "progress"}, element.id


def test_a_key_label_clears_the_contrast_a_projected_station_needs() -> None:
    """Checked with guidance's WCAG helper from the test; `core.input` imports no guidance."""
    text = (255, 255, 255)
    background = (28, 28, 28)
    assert TEXT_COLOUR == f"rgb({text[0]}, {text[1]}, {text[2]})"
    ratio = contrast_ratio(text, background)
    assert ratio >= MIN_CONTRAST_RATIO
    assert 16.0 < ratio < 18.0, ratio


def test_the_browsers_fixture_is_the_keyboard_this_server_would_send() -> None:
    """Regenerate with `WRITE=1 python3 -m pytest -q tests/test_stage7_feedback.py -k fixture`."""
    board = model()
    corrector = Corrector(WORDS, board.layout, max_edits=1)
    fired_at = press(board, "h")
    scene = Scene(elements=elements(board, now_ms=fired_at, suggestions=corrector.suggest("bolp")))

    expected = json.dumps(json.loads(scene.model_dump_json()), indent=2, sort_keys=True) + "\n"
    if os.environ.get("WRITE") == "1":  # pragma: no cover - the regeneration path
        FIXTURE.write_text(expected, encoding="utf-8")
    assert FIXTURE.read_text(encoding="utf-8") == expected
    # And the fixture is worth rendering: every key, the ring, the flash, and a suggestion strip.
    assert len(scene.elements) == len(board.layout.keys) + 2 + 1
    assert by_id(scene.elements)[FLASH_ID].style["opacity"] == "1"
