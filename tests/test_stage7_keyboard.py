"""Stage 7 Task 2: typing on a surface with no travel and no click.

Every test here is about a failure a physical keyboard cannot have. A finger resting on a
projected key is indistinguishable from a finger pressing it repeatedly; a hand travelling to `p`
is indistinguishable from eight quick presses; a dropped detector frame is indistinguishable from
a release. The model has to tell those apart from timing alone, so the timings are asserted from
both sides rather than "at least one event arrived".
"""

from __future__ import annotations

from core.desk_sense.models import CalibrationAccuracy
from core.input.keyboard import (
    KEY_DOUBLE_TAP_MS,
    KEY_DWELL_MS,
    KEY_LOCKOUT_MS,
    KEY_REPEAT_DELAY_MS,
    KEY_REPEAT_INTERVAL_MS,
    KeyboardModel,
)
from core.input.layout import build_layout
from core.surface.scene import RectMM

ACCURACY = CalibrationAccuracy(rms_mm=0.9, p95_mm=1.5, inlier_count=40, sample_count=42)
AREA = RectMM(x_mm=0.0, y_mm=0.0, w_mm=300.0, h_mm=120.0)
FRAME_MS = 1000.0 / 30.0
HAND = "hand-right"

#: Long enough for a dwell to complete at 30 Hz: the sample that crosses 320 ms lands at 333 ms,
#: so a hold of exactly the dwell would miss it by one frame. That is a property of the sampling
#: rate, not of the model, and stating it here keeps it out of every test below.
TAP_MS = KEY_DWELL_MS + 2.0 * FRAME_MS

#: Start-to-start spacing between two deliberate taps: the hold itself, then the lockout the latch
#: costs, and a frame either side of it. Below `KEY_DOUBLE_TAP_MS` on purpose — a second shift a
#: person can physically produce has to land inside the double-tap window, or caps lock is
#: unreachable.
GAP_MS = TAP_MS + KEY_LOCKOUT_MS + 2.0 * FRAME_MS


def model() -> KeyboardModel:
    return KeyboardModel(layout=build_layout(AREA, ACCURACY))


def centre(board: KeyboardModel, key_id: str) -> tuple[float, float]:
    return board.layout.key(key_id).centre_mm()


def hold(
    board: KeyboardModel,
    key_id: str | None,
    *,
    start_ms: float,
    for_ms: float,
    hand: str = HAND,
) -> tuple[tuple[str, str, str], ...]:
    """Keep one fingertip still for `for_ms`, one 30 Hz frame at a time.

    Returns `(key_id, output, kind)` per event, so an assertion reads like typing rather than like
    a list of models.
    """
    point = None if key_id is None else centre(board, key_id)
    produced: list[tuple[str, str, str]] = []
    t = start_ms
    while t <= start_ms + for_ms:
        for event in board.update(hand, point, t):
            produced.append((event.key_id, event.output, event.kind))
        t += FRAME_MS
    return tuple(produced)


def tap(board: KeyboardModel, key_id: str, *, at_ms: float) -> tuple[str, ...]:
    """One deliberate press: hold the key long enough, then lift clear of the lockout."""
    outputs = tuple(output for _, output, _ in hold(board, key_id, start_ms=at_ms, for_ms=TAP_MS))
    board.update(HAND, None, at_ms + TAP_MS + FRAME_MS)
    return outputs


def test_dwell_on_a_key_emits_one_press() -> None:
    board = model()
    # A still finger, every frame from the press until one frame short of the repeat delay: many
    # frames past the dwell, and exactly one press out of all of them.
    events = hold(board, "h", start_ms=0.0, for_ms=KEY_DWELL_MS + KEY_REPEAT_DELAY_MS - FRAME_MS)
    assert events == (("h", "h", "press"),)
    assert (KEY_DWELL_MS + KEY_REPEAT_DELAY_MS - FRAME_MS) / FRAME_MS > 25.0


def test_a_press_arrives_no_sooner_than_the_dwell_and_no_later_than_a_frame_after() -> None:
    board = model()
    point = centre(board, "h")
    assert board.update(HAND, point, 0.0) == ()
    assert board.update(HAND, point, KEY_DWELL_MS - 1.0) == ()
    fired = board.update(HAND, point, KEY_DWELL_MS)
    assert [event.output for event in fired] == ["h"]
    assert fired[0].at_ms == KEY_DWELL_MS
    assert fired[0].kind == "press"
    # And the state the desk draws in between is a real fraction, not a flag.
    board.reset()
    board.update(HAND, point, 0.0)
    board.update(HAND, point, KEY_DWELL_MS / 2.0)
    progress = board.state(HAND).progress
    assert 0.45 < progress < 0.55, progress


def test_lockout_prevents_an_immediate_second_press() -> None:
    """The "hheelllloo" failure: a latched key, and a dropped frame that is not a release."""
    board = model()
    point = centre(board, "h")
    assert hold(board, "h", start_ms=0.0, for_ms=400.0) == (("h", "h", "press"),)

    # One frame with no detection — a dropout, not a lift — then the finger is back where it was.
    lift_ms = 500.0
    board.update(HAND, None, lift_ms)
    inside_lockout = lift_ms + KEY_LOCKOUT_MS / 2.0
    assert board.update(HAND, point, inside_lockout) == ()
    # A full dwell later it has *still* not fired, because the lockout held the timer at zero.
    assert board.update(HAND, point, inside_lockout + KEY_DWELL_MS) == ()
    # A deliberate second press costs the lockout plus the dwell, and then it arrives.
    second = lift_ms + KEY_LOCKOUT_MS + KEY_DWELL_MS
    events: list[str] = []
    t = inside_lockout
    while t <= second + FRAME_MS:
        events.extend(event.output for event in board.update(HAND, point, t))
        t += FRAME_MS
    assert events == ["h"]


def test_holding_a_key_repeats_after_the_delay_at_the_interval() -> None:
    board = model()
    point = centre(board, "h")
    fired: list[tuple[float, str]] = []
    t = 0.0
    while t <= KEY_DWELL_MS + KEY_REPEAT_DELAY_MS + 3.0 * KEY_REPEAT_INTERVAL_MS:
        for event in board.update(HAND, point, t):
            fired.append((event.at_ms, event.kind))
        t += FRAME_MS

    kinds = [kind for _, kind in fired]
    assert kinds[0] == "press"
    assert kinds[1:4] == ["repeat", "repeat", "repeat"]
    press_at = fired[0][0]
    # The first repeat is a repeat *delay* after the press, within one frame either way.
    first = fired[1][0] - press_at
    assert KEY_REPEAT_DELAY_MS <= first < KEY_REPEAT_DELAY_MS + FRAME_MS, first
    # And the next two come at the interval, not at the delay.
    for earlier, later in ((1, 2), (2, 3)):
        gap = fired[later][0] - fired[earlier][0]
        assert KEY_REPEAT_INTERVAL_MS <= gap < KEY_REPEAT_INTERVAL_MS + FRAME_MS, gap


def test_enter_does_not_repeat_when_it_is_held() -> None:
    """A held character is a doubled letter; a held enter is eleven submissions."""
    board = model()
    events = hold(board, "enter", start_ms=0.0, for_ms=3000.0)
    assert events == (("enter", "\n", "press"),)
    board.reset()
    kinds = [kind for _, _, kind in hold(board, "backspace", start_ms=0.0, for_ms=3000.0)]
    assert kinds[0] == "press"
    # Bounded both ways: at 30 Hz a 120 ms interval can only land every fourth frame, so the
    # 2.1 s of repeating left after the dwell and the delay is 15 or 16 repeats, never 60.
    assert 12 <= kinds.count("repeat") <= 18, kinds
    assert kinds.count("press") == 1


def test_sliding_off_a_key_before_the_dwell_emits_nothing() -> None:
    board = model()
    h = centre(board, "h")
    j = centre(board, "j")
    assert board.update(HAND, h, 0.0) == ()
    assert board.update(HAND, h, KEY_DWELL_MS - 50.0) == ()
    assert board.update(HAND, j, KEY_DWELL_MS - 20.0) == ()
    # The dwell restarted on `j`: at what would have been `h`'s moment, nothing has fired.
    assert board.update(HAND, j, KEY_DWELL_MS) == ()
    assert board.state(HAND).active_key == "j"


def test_sliding_between_keys_does_not_emit_the_intervening_keys() -> None:
    """A hand travelling to `p` crosses eight keys at 30 Hz and must produce none of them."""
    board = model()
    start = centre(board, "q")
    end = centre(board, "p")
    produced: list[str] = []
    steps = 12
    for step in range(steps + 1):
        fraction = step / steps
        point = (
            start[0] + (end[0] - start[0]) * fraction,
            start[1] + (end[1] - start[1]) * fraction,
        )
        produced.extend(event.output for event in board.update(HAND, point, step * FRAME_MS))
    assert produced == []
    # Paired positive: the slide really did cross the row rather than sitting still.
    assert board.state(HAND).active_key == "p"
    assert steps * FRAME_MS > KEY_DWELL_MS


def test_shift_is_one_shot() -> None:
    board = model()
    t = 0.0
    typed: list[str] = []
    for key in ("shift", "a", "a"):
        typed.extend(tap(board, key, at_ms=t))
        t += GAP_MS
    assert typed == ["A", "a"]
    assert board.state(HAND).shift_held is False


def test_double_tap_shift_locks_caps_and_a_third_tap_unlocks() -> None:
    board = model()
    t = 0.0

    def tap_shift() -> None:
        nonlocal t
        tap(board, "shift", at_ms=t)
        t += GAP_MS

    tap_shift()
    assert board.state(HAND).shift_held is True
    assert board.state(HAND).caps_lock is False
    tap_shift()
    # The two presses were inside the double-tap window, which they can only be if the window is
    # wider than a lockout plus a dwell — the reason `KEY_DOUBLE_TAP_MS` is what it is.
    assert KEY_LOCKOUT_MS + KEY_DWELL_MS < GAP_MS < KEY_DOUBLE_TAP_MS
    assert board.state(HAND).caps_lock is True
    assert board.state(HAND).shift_held is False

    # Caps lock survives a character, unlike shift.
    assert tap(board, "a", at_ms=t) == ("A",)
    assert board.state(HAND).caps_lock is True

    t += GAP_MS
    tap_shift()
    assert board.state(HAND).caps_lock is False
    assert board.state(HAND).shift_held is False


def test_two_hands_type_independently() -> None:
    board = model()
    left = centre(board, "f")
    right = centre(board, "j")
    # The left index rests on `f` from the start and fires once; the right arrives later and is
    # not blocked by it.
    produced: list[tuple[str, str]] = []
    t = 0.0
    while t <= 800.0:
        for event in board.update("hand-left", left, t):
            produced.append(("left", event.output))
        for event in board.update("hand-right", right if t >= 200.0 else None, t):
            produced.append(("right", event.output))
        t += FRAME_MS
    assert produced == [("left", "f"), ("right", "j")]
    assert board.state("hand-left").active_key == "f"
    assert board.state("hand-right").active_key == "j"
    board.forget("hand-left")
    assert board.state("hand-left").active_key is None


def test_lifting_the_hand_clears_the_active_key() -> None:
    board = model()
    hold(board, "h", start_ms=0.0, for_ms=400.0)
    assert board.state(HAND).active_key == "h"
    assert board.state(HAND).progress == 1.0
    board.update(HAND, None, 500.0)
    assert board.state(HAND).active_key is None
    assert board.state(HAND).progress == 0.0


def test_every_event_has_hit_test_origin() -> None:
    board = model()
    seen = 0
    for key in ("h", "space", "enter"):
        seen += len(hold(board, key, start_ms=0.0, for_ms=TAP_MS))
        board.reset()
    # The events came out as tuples above, so assert the field on real events too.
    board.reset()
    point = centre(board, "h")
    board.update(HAND, point, 0.0)
    fired = board.update(HAND, point, KEY_DWELL_MS)
    assert [event.origin for event in fired] == ["hit_test"]
    assert seen == 3


def test_layer_key_switches_without_emitting_a_character() -> None:
    board = model()
    assert board.state(HAND).layer == "lower"
    assert tap(board, "layer", at_ms=0.0) == ()
    assert board.state(HAND).layer == "symbols"
    assert board.effective_layer() == "symbols"

    # The same physical key now types a digit, and the geometry has not moved.
    assert tap(board, "q", at_ms=GAP_MS) == ("1",)
    assert board.layout.key("q").centre_mm() == centre(board, "q")


def test_reset_clears_the_board_and_the_hands() -> None:
    board = model()
    tap(board, "shift", at_ms=0.0)
    assert board.state(HAND).shift_held is True
    board.reset()
    assert board.state(HAND).shift_held is False
    assert board.state(HAND).caps_lock is False
    assert board.state(HAND).layer == "lower"
    assert board.state(HAND).active_key is None
