"""Tests for the spike's pure logic. Run them explicitly — `spikes/` is not in `testpaths`:

    python3 -m pytest -q spikes/hand_mouse

Every gesture here has two thresholds or a cooldown, and the reason each of those exists is a
way it misbehaves without it. So each test asserts **both** sides: the frame that fires and the
frame that does not. A test that only proved a pinch clicks would pass on a pinch that clicks
on every frame it is held, which is the defect, not the feature.

The landmark dictionaries are built by `hand(...)` rather than recorded from a camera, so the
numbers are readable and a threshold change shows up as a failing assertion instead of a
mysterious one.
"""

from __future__ import annotations

import pytest

from spikes.hand_mouse.actuate import DryRunSink
from spikes.hand_mouse.handmouse import (
    MIN_HAND_SCALE,
    ActiveRegion,
    Click,
    EngageLatch,
    HandMouse,
    Mode,
    ModeFilter,
    PinchClick,
    Scroller,
    Smoother,
    Swipe,
    Swiper,
    extended_fingers,
    hand_scale,
    mode_for,
    pinch_ratio,
    readable,
)
from spikes.hand_mouse.run import actuate

#: A hand at a plausible distance: wrist to middle knuckle is 0.20 of the frame.
SCALE = 0.20


def hand(
    *,
    at: tuple[float, float] = (0.5, 0.5),
    out: tuple[str, ...] = ("index",),
    pinch: float = 1.0,
    scale: float = SCALE,
) -> dict[str, tuple[float, float]]:
    """A landmark dictionary with the fingers in `out` extended and the rest curled.

    `at` places the index tip, which is what the cursor follows, so a test can move the hand
    without disturbing its shape. `pinch` is the thumb's distance from that tip as a fraction
    of `scale`, so it is the ratio `pinch_ratio` should report back.
    """
    wrist = at[0], at[1] + scale
    points: dict[str, tuple[float, float]] = {
        "wrist": wrist,
        "middle_mcp": (at[0], at[1]),
        "thumb_tip": (at[0] + pinch * scale, at[1]),
        "index_tip": at,
    }
    for name in ("index", "middle", "ring", "pinky"):
        # An extended finger's tip is further from the wrist than its middle joint; a curled
        # one's is nearer, which is the whole test in `extended`. Both are quoted as multiples
        # of the hand's own span, so the fixture is distance-invariant too.
        reach = 1.4 if name in out else 0.4
        points[f"{name}_tip"] = (at[0], wrist[1] - scale * reach)
        points[f"{name}_pip"] = (at[0], wrist[1] - scale * 0.6)
    # The index tip is the cursor, so it goes exactly where the caller asked — one span from
    # the wrist, which is extended — unless the index is meant to be curled.
    points["index_tip"] = at if "index" in out else (at[0], wrist[1] - scale * 0.4)
    return points


def test_a_hand_twice_as_far_away_reports_the_same_pinch() -> None:
    """The property the whole module rests on: a ratio, not an image distance.

    Without it every threshold would be a function of how far you sit from the webcam, and a
    pinch tuned at arm's length would be a permanent click at half that.
    """
    near = hand(pinch=0.5, scale=0.30)
    far = hand(pinch=0.5, scale=0.15)
    assert hand_scale(near) == pytest.approx(0.30)
    assert hand_scale(far) == pytest.approx(0.15)
    assert pinch_ratio(near) == pytest.approx(0.5, abs=1e-6)
    assert pinch_ratio(far) == pytest.approx(0.5, abs=1e-6)
    # And the paired negative: a raw image distance really does disagree between the two, so
    # the normalisation above is doing work rather than being a no-op.
    raw_near = abs(near["thumb_tip"][0] - near["index_tip"][0])
    raw_far = abs(far["thumb_tip"][0] - far["index_tip"][0])
    assert raw_near == pytest.approx(raw_far * 2.0, abs=1e-6)


def test_a_hand_too_far_away_is_refused_rather_than_read() -> None:
    tiny = hand(scale=MIN_HAND_SCALE * 0.5)
    assert readable(tiny) is False
    assert mode_for(tiny) is Mode.none
    just_close_enough = hand(scale=MIN_HAND_SCALE * 1.05)
    assert readable(just_close_enough) is True
    assert mode_for(just_close_enough) is Mode.move


@pytest.mark.parametrize(
    ("out", "mode"),
    [
        (("index",), Mode.move),
        ((), Mode.move),
        (("index", "middle"), Mode.scroll),
        (("index", "middle", "ring"), Mode.swipe),
        (("index", "middle", "ring", "pinky"), Mode.palm),
    ],
)
def test_each_shape_means_one_thing(out: tuple[str, ...], mode: Mode) -> None:
    points = hand(out=out)
    assert extended_fingers(points) == out
    assert mode_for(points) is mode


def test_a_shape_nobody_meant_is_nothing_rather_than_the_nearest_match() -> None:
    """Two fingers out is only a scroll when they are the *right* two."""
    assert mode_for(hand(out=("index", "pinky"))) is Mode.none
    assert mode_for(hand(out=("middle", "ring"))) is Mode.none
    assert mode_for(hand(out=("index", "middle"))) is Mode.scroll


def test_one_stray_frame_does_not_change_the_mode_and_three_do() -> None:
    """The bench defect: a borderline middle finger bounced `scroll` ↔ `move` every frame.

    Each bounce reset the scroller — so scrolling stuttered and stopped — and opened a `move`
    frame in which a folded thumb read as a pinch. Two reported symptoms, one cause.
    """
    modes = ModeFilter(hold_frames=3)
    assert modes.stable is Mode.none
    for _ in range(3):
        modes.update(Mode.scroll)
    assert modes.stable is Mode.scroll
    # One stray frame of another shape changes nothing.
    assert modes.update(Mode.move) is Mode.scroll
    assert modes.rejected == 0, "a candidate is only flicker once it has been abandoned"
    # Back to agreement: the candidate is dropped, and *that* is what counts as flicker. The
    # frames leading up to a real change must not inflate the same counter, or a run that
    # changed mode ten times would read as a run that failed to.
    assert modes.update(Mode.scroll) is Mode.scroll
    assert modes.rejected == 1
    assert modes.update(Mode.move) is Mode.scroll
    assert modes.update(Mode.move) is Mode.scroll
    # Three consecutive frames of a real change are adopted, and cost nothing.
    assert modes.update(Mode.move) is Mode.move
    assert modes.stable is Mode.move
    assert modes.rejected == 1
    with pytest.raises(ValueError, match="at least once"):
        ModeFilter(hold_frames=0)


def test_a_hand_the_detector_cannot_read_takes_effect_at_once() -> None:
    """`none` is adopted immediately: holding a stale `move` keeps driving from a gone hand."""
    modes = ModeFilter(hold_frames=3)
    for _ in range(3):
        modes.update(Mode.move)
    assert modes.stable is Mode.move
    assert modes.update(Mode.none) is Mode.none
    assert modes.rejected == 0, "and it is not flicker, so it is not counted as any"


def test_a_filter_of_one_frame_adopts_everything() -> None:
    """The paired negative: `--mode-frames 1` really does disable the filter."""
    modes = ModeFilter(hold_frames=1)
    assert modes.update(Mode.scroll) is Mode.scroll
    assert modes.update(Mode.move) is Mode.move
    assert modes.rejected == 0


def test_a_scrolling_hand_that_wobbles_keeps_scrolling() -> None:
    """The whole point of the filter, asserted through `HandMouse` rather than in isolation."""
    mouse = HandMouse((1000, 800), scroller=Scroller(ticks_per_unit=40.0))
    now_s = engage(mouse)
    sink = DryRunSink()
    for step in range(3):
        now_s += 0.05
        actuate(sink, mouse.update(hand(at=(0.5, 0.4), out=("index", "middle")), now_s))
    settled = sink.scroll_ticks
    for step in range(6):
        now_s += 0.05
        # Alternating shapes: the middle finger reads as curled on every other frame, which is
        # what a real hand at the threshold does.
        out = ("index", "middle") if step % 2 else ("index",)
        actuate(sink, mouse.update(hand(at=(0.5, 0.45 + step * 0.02), out=out), now_s))
    assert mouse.mode is Mode.scroll, "the wobble must not have switched modes"
    assert sink.scroll_ticks != settled, "and scrolling must have continued through it"
    assert sink.moves == 0, "with no cursor movement, which is what felt like a selection"
    assert mouse.modes.rejected == 3


def test_a_fist_moves_the_cursor_and_cannot_press() -> None:
    """The phantom selection: a fist is `move`, and its thumb sits on the index tip.

    So by aperture alone a resting closed hand was a held button, and every movement after it
    was a drag. The gate is on pressing only.
    """
    fist = hand(out=(), pinch=0.2)
    # `hand`'s `pinch` is measured from where an *extended* index tip would be, so a curled hand
    # needs the thumb put back beside the tip it actually has — which is what a real fist does,
    # and why one reads as a hard pinch.
    curled = fist["index_tip"]
    fist["thumb_tip"] = (curled[0] + 0.2 * SCALE, curled[1])
    assert mode_for(fist) is Mode.move
    assert pinch_ratio(fist) < 0.42, "the fixture really is inside the closing threshold"
    mouse = HandMouse((1000, 800))
    now_s = engage(mouse)
    sink = DryRunSink()
    for _ in range(4):
        now_s += 0.05
        actuate(sink, mouse.update(fist, now_s))
    assert sink.presses == 0
    assert sink.moves > 0, "a fist still moves the cursor, so this is a gate and not a mute"
    # And the paired positive: the same aperture with the index extended does press.
    now_s += 0.05
    actuate(sink, mouse.update(hand(out=("index",), pinch=0.2), now_s))
    assert sink.presses == 1


def test_a_pinch_that_curls_the_index_can_still_let_go() -> None:
    """Release is never gated, or a real pinch would stick down as the finger closed."""
    click = PinchClick(closed=0.4, open_=0.6)
    assert click.update(0.2, may_press=True) is Click.down
    # The index has now curled past the extension test, so `may_press` is False — and the
    # release must still be heard, because the alternative is a button nothing lifts.
    assert click.update(0.2, may_press=False) is None
    assert click.update(0.9, may_press=False) is Click.up
    assert click.down is False


def test_the_scroll_direction_is_a_setting_and_not_a_guess() -> None:
    down = Scroller(ticks_per_unit=40.0)
    up = Scroller(ticks_per_unit=40.0, invert=True)
    for scroller in (down, up):
        scroller.update((0.5, 0.5))
    assert down.update((0.5, 0.9)) == 16
    assert up.update((0.5, 0.9)) == -16


def test_the_active_region_maps_and_clamps_and_never_flips() -> None:
    region = ActiveRegion(margin=0.2)
    assert region.to_unit((0.5, 0.5)) == pytest.approx((0.5, 0.5))
    # The region's own corners are the screen's corners, in the same order. No flip lives here
    # — `run.py` mirrors the frame instead — so a left-hand corner stays a left-hand one.
    assert region.to_unit((0.2, 0.2)) == pytest.approx((0.0, 0.0))
    assert region.to_unit((0.8, 0.8)) == pytest.approx((1.0, 1.0))
    # Outside the region, clamped rather than extrapolated past the screen's edge.
    assert region.to_unit((0.0, 1.0)) == pytest.approx((0.0, 1.0))
    assert region.to_unit((1.0, 0.0)) == pytest.approx((1.0, 0.0))
    with pytest.raises(ValueError, match="no active region"):
        ActiveRegion(margin=0.5)


def test_the_region_has_no_mirror_knob_at_all() -> None:
    """The regression this pins: two flips cancelled and the cursor ran backwards.

    Mirroring is a property of the frame and `run.py` settles it once, before the detector and
    the preview both see it. A `mirror` field here would be a second answer to the same
    question — and the one that was wrong on real hardware.
    """
    with pytest.raises(TypeError):
        ActiveRegion(margin=0.2, mirror=True)  # type: ignore[call-arg]  # asserting it is gone
    assert "mirror" not in ActiveRegion.__dataclass_fields__


def test_a_still_hand_does_not_move_the_cursor_and_a_moving_one_does() -> None:
    smoother = Smoother(alpha=0.5, floor_px=2.0)
    assert smoother.resting is None
    assert smoother.update((100.0, 100.0)) == (100, 100)
    # Under the floor: the tremor MediaPipe reports frame to frame moves nothing at all.
    assert smoother.update((101.0, 100.0)) == (100, 100)
    assert smoother.update((101.0, 100.0)) == (100, 100)
    # Over it: halfway, because alpha is 0.5 — damped, and not ignored.
    assert smoother.update((200.0, 100.0)) == (150, 100)
    assert smoother.update((200.0, 100.0)) == (175, 100)
    smoother.reset()
    assert smoother.resting is None
    with pytest.raises(ValueError, match="alpha"):
        Smoother(alpha=0.0)


def test_a_pinch_clicks_once_and_needs_a_wider_gap_to_release() -> None:
    click = PinchClick(closed=0.4, open_=0.6)
    assert click.update(0.9) is None
    assert click.update(0.40) is Click.down
    assert click.down is True
    # Held: no second press, however many frames it lasts. Without the latch this is a click
    # on every frame of a held pinch, which is a double-click nobody asked for.
    assert click.update(0.30) is None
    assert click.update(0.41) is None
    # And between the thresholds it stays down: this is the chatter band.
    assert click.update(0.55) is None
    assert click.update(0.60) is Click.up
    assert click.down is False
    assert click.update(0.60) is None
    with pytest.raises(ValueError, match="below"):
        PinchClick(closed=0.6, open_=0.4)


def test_a_release_is_posted_when_the_hand_vanishes_mid_pinch() -> None:
    click = PinchClick()
    assert click.release() is None
    click.update(0.1)
    assert click.down is True
    assert click.release() is Click.up
    assert click.release() is None


def test_slow_scrolling_still_scrolls_and_a_resting_hand_does_not() -> None:
    scroller = Scroller(ticks_per_unit=40.0, dead_zone=0.004)
    assert scroller.update((0.5, 0.5)) == 0  # the first frame has nothing to compare with
    assert scroller.update((0.5, 0.502)) == 0  # inside the dead zone
    # A step worth 0.4 of a tick emits nothing on its own, but three of them emit one: the
    # residue is what stops slow movement from being silently discarded forever.
    assert [scroller.update((0.5, 0.51 + i * 0.01)) for i in range(3)] == [0, 0, 1]
    # A large movement scrolls proportionally: 0.37 of a unit at 40 ticks each, and the
    # fraction already banked. Bounded both ways, so a mapping that had silently doubled or
    # halved would fail here rather than merely feel wrong on the bench.
    assert scroller.update((0.5, 0.9)) == 14
    assert scroller.update((0.5, 0.5)) == -15
    scroller.reset()
    assert scroller.update((0.5, 0.9)) == 0


def test_one_sweep_of_the_hand_is_one_desktop_switch() -> None:
    swiper = Swiper(min_travel=0.2, cooldown_s=0.6)
    assert swiper.update((0.1, 0.5), 0.0) is None
    assert swiper.update((0.2, 0.5), 0.05) is None  # not far enough yet
    assert swiper.update((0.4, 0.5), 0.10) is Swipe.right
    # The rest of the same sweep: over the threshold again and refused, because a hand crossing
    # the region passes it on a dozen consecutive frames.
    assert swiper.update((0.7, 0.5), 0.15) is None
    assert swiper.update((0.95, 0.5), 0.20) is None
    # After the cooldown, a sweep back the other way is heard.
    assert swiper.update((0.15, 0.5), 0.80) is Swipe.left
    swiper.reset()
    assert swiper.update((0.5, 0.5), 2.0) is None


def test_the_palm_must_be_held_and_toggles_both_ways() -> None:
    latch = EngageLatch(hold_s=0.8, cooldown_s=1.2)
    assert latch.engaged is False
    assert latch.progress == 0.0
    # A single frame of an open palm hands over nothing: you raise one to scratch your nose.
    assert latch.update(Mode.palm, 0.0) is False
    assert latch.update(Mode.palm, 0.4) is False
    assert 0.4 < latch.progress < 0.6
    assert latch.update(Mode.palm, 0.9) is True
    assert latch.engaged is True
    # Held past the toggle: the cooldown stops it flipping back on the next frame.
    assert latch.update(Mode.palm, 1.0) is False
    assert latch.update(Mode.palm, 1.9) is False
    assert latch.engaged is True
    # Once the cooldown has passed, the same held palm gives the mouse back.
    assert latch.update(Mode.palm, 2.4) is True
    assert latch.engaged is False


def test_an_interrupted_hold_starts_again_rather_than_accumulating() -> None:
    latch = EngageLatch(hold_s=0.8)
    latch.update(Mode.palm, 0.0)
    latch.update(Mode.palm, 0.7)
    assert latch.update(Mode.move, 0.75) is False
    assert latch.progress == 0.0
    latch.update(Mode.palm, 0.8)
    assert latch.update(Mode.palm, 1.2) is False  # 0.4 s of hold, not 1.1
    assert latch.engaged is False


def toggle(mouse: HandMouse, at_s: float = 0.0) -> float:
    """Hold the palm long enough to flip engagement. Returns the time it flipped.

    A palm has to be seen `ModeFilter.hold_frames` times before it is the mode at all, so this
    posts that many frames at each end of the hold — which is what a camera does anyway, and
    what stops a single frame of splayed fingers taking the mouse.
    """
    was = mouse.latch.engaged
    palm = hand(out=("index", "middle", "ring", "pinky"))
    settled = at_s + mouse.latch.hold_s + 0.1
    for _ in range(mouse.modes.hold_frames):
        mouse.update(palm, at_s)
    for _ in range(mouse.modes.hold_frames):
        mouse.update(palm, settled)
    assert mouse.latch.engaged is not was, "the palm hold did not toggle"
    return settled


def engage(mouse: HandMouse, at_s: float = 0.0) -> float:
    """Take the mouse. Returns the moment it happened."""
    settled = toggle(mouse, at_s)
    assert mouse.latch.engaged is True
    return settled


def settle(mouse: HandMouse, points: dict[str, tuple[float, float]], at_s: float) -> None:
    """Post the frames a new shape needs before `ModeFilter` will adopt it.

    One short of the threshold, so the caller's own next frame is the one that adopts it and the
    test can still count exactly what that frame actuated.
    """
    for _ in range(mouse.modes.hold_frames - 1):
        mouse.update(points, at_s)


def test_a_disengaged_hand_is_read_and_never_actuated() -> None:
    mouse = HandMouse((1000, 800))
    settle(mouse, hand(at=(0.3, 0.4)), 0.0)
    intent = mouse.update(hand(at=(0.3, 0.4)), 0.0)
    assert intent.mode is Mode.move, "the shape is still read, so the preview can show it"
    assert intent.engaged is False
    assert intent.cursor_px is None
    sink = DryRunSink()
    actuate(sink, intent)
    assert (sink.moves, sink.presses, sink.scroll_ticks) == (0, 0, 0)


def test_engaging_then_pinching_presses_once_and_releases_once() -> None:
    mouse = HandMouse((1000, 800), smoother=Smoother(alpha=1.0, floor_px=0.0))
    now_s = engage(mouse)
    settle(mouse, hand(at=(0.4, 0.5)), now_s)
    sink = DryRunSink()
    for step in range(3):
        now_s += 0.05
        actuate(sink, mouse.update(hand(at=(0.4 + step * 0.02, 0.5)), now_s))
    assert sink.moves == 3
    assert sink.presses == 0
    now_s += 0.05
    actuate(sink, mouse.update(hand(at=(0.5, 0.5), pinch=0.2), now_s))
    assert (sink.presses, sink.releases) == (1, 0)
    now_s += 0.05
    actuate(sink, mouse.update(hand(at=(0.52, 0.5), pinch=0.2), now_s))
    assert sink.presses == 1, "a held pinch is one press"
    now_s += 0.05
    actuate(sink, mouse.update(hand(at=(0.52, 0.5), pinch=1.0), now_s))
    assert (sink.presses, sink.releases) == (1, 1)


def test_losing_the_hand_mid_drag_releases_the_button() -> None:
    """The failure that matters most: a dropped frame must not leave a button down."""
    mouse = HandMouse((1000, 800))
    now_s = engage(mouse)
    settle(mouse, hand(pinch=0.2), now_s)
    sink = DryRunSink()
    actuate(sink, mouse.update(hand(pinch=0.2), now_s + 0.05))
    assert (sink.presses, sink.releases) == (1, 0)
    actuate(sink, mouse.lost())
    assert (sink.presses, sink.releases) == (1, 1)
    actuate(sink, mouse.lost())
    assert sink.releases == 1, "and only once"


def test_changing_mode_mid_pinch_releases_rather_than_dragging_a_scroll() -> None:
    mouse = HandMouse((1000, 800))
    now_s = engage(mouse)
    settle(mouse, hand(pinch=0.2), now_s)
    sink = DryRunSink()
    actuate(sink, mouse.update(hand(pinch=0.2), now_s + 0.05))
    assert sink.presses == 1
    settle(mouse, hand(out=("index", "middle"), pinch=0.2), now_s + 0.08)
    assert mouse.mode is Mode.move, "two frames of a new shape have not changed the mode"
    actuate(sink, mouse.update(hand(out=("index", "middle"), pinch=0.2), now_s + 0.10))
    assert sink.releases == 1
    assert mouse.mode is Mode.scroll


def test_a_scroll_gesture_never_moves_the_cursor() -> None:
    mouse = HandMouse((1000, 800), scroller=Scroller(ticks_per_unit=40.0))
    now_s = engage(mouse)
    settle(mouse, hand(at=(0.5, 0.35), out=("index", "middle")), now_s)
    sink = DryRunSink()
    for step in range(4):
        now_s += 0.05
        actuate(sink, mouse.update(hand(at=(0.5, 0.35 + step * 0.05), out=("index", "middle")), now_s))
    assert sink.moves == 0, "a scrolling hand must not drag the pointer across the screen"
    # Three deltas of 0.05 frame units, each 0.0833 of the active region, at 40 ticks a unit.
    assert sink.scroll_ticks == 10


def test_disengaging_stops_actuation_without_stopping_recognition() -> None:
    mouse = HandMouse((1000, 800))
    now_s = engage(mouse)
    settle(mouse, hand(), now_s)
    sink = DryRunSink()
    actuate(sink, mouse.update(hand(), now_s + 0.05))
    assert sink.moves == 1
    now_s = toggle(mouse, now_s + mouse.latch.cooldown_s + 0.1)
    assert mouse.latch.engaged is False
    settle(mouse, hand(at=(0.6, 0.6)), now_s + 0.4)
    intent = mouse.update(hand(at=(0.6, 0.6)), now_s + 0.5)
    actuate(sink, intent)
    assert sink.moves == 1, "no further actuation"
    assert intent.mode is Mode.move, "but the shape is still recognised"


def test_the_dry_run_sink_satisfies_the_sink_protocol() -> None:
    """Otherwise every test above would be about a shape the real sink does not have."""
    from spikes.hand_mouse.actuate import Sink

    assert isinstance(DryRunSink(), Sink)
