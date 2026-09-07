"""Pure hand-to-cursor logic: shapes in, intents out. No camera, no cursor, no clock.

This is the half of the spike worth keeping. Everything here is a function of normalized
MediaPipe landmarks, so it is testable with a dict of floats (`test_handmouse.py`), and
whatever the bench measures about it transfers into a real integration later.

Three ideas do the work:

**Scale-invariant shape.** Every threshold is a ratio against `hand_scale` — the wrist-to-
middle-knuckle span in the same normalized units. A pinch measured in raw image units reads
half as wide when your hand is twice as far from the camera, which is exactly the defect
`core.interaction.gestures.pinch.PinchRecognizer`'s docstring warns about on its 2-D branch.
A ratio is not a millimetre and this module never pretends otherwise; it is only claimed to
be *stable under distance*, which is all a gesture threshold needs.

**An active region smaller than the frame.** Your hand cannot leave the camera's view, so the
full frame cannot reach the screen's edges: the mapping uses a central rectangle and clamps.

**Hysteresis and cooldowns everywhere.** A click that fires at one threshold and releases at
the same one chatters; a swipe with no cooldown fires four times per wave. Every state machine
here has two thresholds or a refractory period, and `test_handmouse.py` pins both sides.

What this module does **not** do, on purpose: it never says where on a *screen* you are
pointing. One camera cannot produce a world-frame ray (see `docs/hands.md`), so "point at the
monitor and the cursor goes there" is not expressible here. What is expressible is an air
trackpad: your hand's place inside the active region maps to a place on the screen.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import hypot

#: Normalized landmark dictionary, exactly as `HandState.landmarks_2d` holds it.
Points = Mapping[str, tuple[float, float]]

#: The four fingers this module reasons about, tip and middle joint. The thumb is excluded
#: deliberately: its "extended" test is a different geometry and pinch already reads it.
_FINGERS = {
    "index": ("index_tip", "index_pip"),
    "middle": ("middle_tip", "middle_pip"),
    "ring": ("ring_tip", "ring_pip"),
    "pinky": ("pinky_tip", "pinky_pip"),
}

#: Below this ratio the thumb and index are touching; above the second, they are apart. Two
#: numbers rather than one, because a single threshold makes a click chatter at the boundary.
PINCH_CLOSED = 0.42
PINCH_OPEN = 0.62

#: A hand smaller than this in the frame is too far away to read reliably. Refused rather
#: than scaled: every ratio below divides by it, and a tiny denominator turns landmark noise
#: into confident nonsense.
MIN_HAND_SCALE = 0.04


class Mode(StrEnum):
    """What the hand is currently asking for. Exactly one at a time."""

    #: No hand, a hand too far away, or a shape that means nothing.
    none = "none"
    #: Index finger out: the cursor follows it. Pinch to click.
    move = "move"
    #: Index and middle out: vertical movement scrolls.
    scroll = "scroll"
    #: Index, middle and ring out: a horizontal sweep switches desktop.
    swipe = "swipe"
    #: All four out and the thumb clear: the engage/disengage latch.
    palm = "palm"


class Swipe(StrEnum):
    left = "left"
    right = "right"


def hand_scale(points: Points) -> float:
    """The wrist-to-middle-knuckle span, in normalized image units.

    The unit every other measurement here is quoted in. `middle_mcp` rather than a fingertip
    because knuckles do not move when the hand opens and closes, so the unit does not change
    with the gesture being measured.
    """
    wrist = points["wrist"]
    knuckle = points["middle_mcp"]
    return hypot(knuckle[0] - wrist[0], knuckle[1] - wrist[1])


def readable(points: Points) -> bool:
    """Whether this hand is close enough to the camera to be worth reading."""
    return hand_scale(points) >= MIN_HAND_SCALE


def pinch_ratio(points: Points) -> float:
    """Thumb-to-index aperture as a fraction of the hand's own span."""
    thumb = points["thumb_tip"]
    index = points["index_tip"]
    scale = hand_scale(points)
    if scale <= 0.0:
        raise ValueError("a hand with no span has no pinch ratio")
    return hypot(thumb[0] - index[0], thumb[1] - index[1]) / scale


def extended(points: Points, finger: str) -> bool:
    """Whether one finger is out, by comparing tip and middle-joint distance from the wrist.

    Rotation-independent, which a "tip is above the joint" test is not — it fails the moment
    you turn your hand sideways, and a hand over a desk is rarely upright.
    """
    tip_name, pip_name = _FINGERS[finger]
    wrist = points["wrist"]
    tip = points[tip_name]
    pip = points[pip_name]
    tip_span = hypot(tip[0] - wrist[0], tip[1] - wrist[1])
    pip_span = hypot(pip[0] - wrist[0], pip[1] - wrist[1])
    return tip_span > pip_span * 1.12


def extended_fingers(points: Points) -> tuple[str, ...]:
    """Which of the four fingers are out, in a fixed order."""
    return tuple(name for name in ("index", "middle", "ring", "pinky") if extended(points, name))


def mode_for(points: Points) -> Mode:
    """The one thing this hand shape means.

    Read by count *and* by which fingers, so a shape nobody meant is `none` rather than the
    nearest match: two fingers that are index and pinky are not a scroll.
    """
    if not readable(points):
        return Mode.none
    out = extended_fingers(points)
    if out == ("index", "middle", "ring", "pinky"):
        return Mode.palm
    if out == ("index", "middle", "ring"):
        return Mode.swipe
    if out == ("index", "middle"):
        return Mode.scroll
    if out == ("index",) or out == ():
        # An empty set is a closed fist, which is what a hard pinch looks like — the index
        # curls with the thumb — so it stays in `move` and lets the click land.
        return Mode.move
    return Mode.none


class ModeFilter:
    """Requires several consecutive frames of agreement before the mode is allowed to change.

    The defect this exists for: a middle finger a few degrees from the extension threshold
    bounces `scroll` ↔ `move` frame to frame, and every bounce costs twice. It resets the
    scroller — so scrolling stutters and then stops, because a freshly reset scroller emits
    nothing on its first frame — and it exposes a `move` frame in which a folded thumb can
    read as a pinch, which is a click and a drag nobody asked for. Both looked like separate
    bugs on the bench and are one.

    `Mode.none` is adopted immediately, deliberately: that is a hand the detector cannot read,
    and holding a stale `move` for three frames would keep driving from a hand that has gone.
    """

    def __init__(self, hold_frames: int = 3) -> None:
        if hold_frames < 1:
            raise ValueError("a mode must be observed at least once to be adopted")
        self.hold_frames = hold_frames
        self._stable = Mode.none
        self._candidate = Mode.none
        self._agreed = 0
        #: Shapes that were part-way to being adopted and then went away — so this counts
        #: *abandoned* candidates, not every frame that disagreed with the stable mode. The
        #: frames leading up to a real change are not flicker and must not inflate it. A
        #: measurement, not a guard: a run where this is a large fraction of the frames needs a
        #: different threshold, and one where it is always zero means the filter is inert.
        self.rejected = 0

    @property
    def stable(self) -> Mode:
        return self._stable

    def reset(self) -> None:
        self._stable = Mode.none
        self._candidate = Mode.none
        self._agreed = 0

    def _abandon(self) -> None:
        """Drop a pending candidate, counting it if it had started to accumulate."""
        if self._agreed:
            self.rejected += 1
        self._candidate = self._stable
        self._agreed = 0

    def update(self, observed: Mode) -> Mode:
        if observed is self._stable:
            self._abandon()
            return self._stable
        if observed is Mode.none:
            self._abandon()
            self._stable = Mode.none
            self._candidate = Mode.none
            return self._stable
        if observed is not self._candidate:
            self._abandon()
            self._candidate = observed
            self._agreed = 1
        else:
            self._agreed += 1
        if self._agreed >= self.hold_frames:
            self._stable = observed
            self._candidate = observed
            self._agreed = 0
        return self._stable


@dataclass(frozen=True)
class ActiveRegion:
    """The central rectangle of the camera frame that the whole screen maps to.

    `margin` is the fraction cut from each edge. Larger means less hand travel for the same
    cursor travel, and less room before the clamp bites.

    **There is no mirror flag here, on purpose.** Whether a frame reads like a mirror is a
    property of the frame, and `run.py` settles it once by flipping the image itself before
    anything looks at it — so the preview and the cursor cannot disagree about which way is
    right. A second flip in this mapping was the first thing that went wrong on real hardware:
    the FaceTime camera already mirrors, so the two cancelled and the cursor ran backwards
    while the preview looked backwards too. One question, one answer, one place.
    """

    margin: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.margin < 0.5:
            raise ValueError(f"a margin of {self.margin} leaves no active region")

    def to_unit(self, point: tuple[float, float]) -> tuple[float, float]:
        """A normalized image point to `0..1` across the active region, clamped.

        Clamped rather than refused: at the edge of the region the cursor should sit still at
        the edge of the screen, which is what a trackpad does when you run out of pad.
        """
        span = 1.0 - 2.0 * self.margin
        u = (point[0] - self.margin) / span
        v = (point[1] - self.margin) / span
        return (min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0))


class Smoother:
    """Exponential smoothing with a jitter floor, holding the last cursor position.

    Two mechanisms rather than one: `alpha` damps the tremor MediaPipe reports frame to frame,
    and `floor_px` stops sub-pixel drift from moving the cursor at all when your hand is still.
    Without the floor a resting hand walks slowly across the screen; without the alpha the
    cursor buzzes.
    """

    def __init__(self, alpha: float = 0.35, floor_px: float = 2.0) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1]: {alpha}")
        self.alpha = alpha
        self.floor_px = floor_px
        self._last: tuple[float, float] | None = None

    @property
    def resting(self) -> tuple[int, int] | None:
        """Where the cursor is now, or `None` before the first sample."""
        if self._last is None:
            return None
        return (round(self._last[0]), round(self._last[1]))

    def reset(self) -> None:
        """Forget the last position, so re-engaging does not sweep across the screen."""
        self._last = None

    def update(self, target_px: tuple[float, float]) -> tuple[int, int]:
        if self._last is None:
            self._last = target_px
            return (round(target_px[0]), round(target_px[1]))
        dx = target_px[0] - self._last[0]
        dy = target_px[1] - self._last[1]
        if hypot(dx, dy) < self.floor_px:
            return (round(self._last[0]), round(self._last[1]))
        self._last = (
            self._last[0] + self.alpha * dx,
            self._last[1] + self.alpha * dy,
        )
        return (round(self._last[0]), round(self._last[1]))


def to_screen(unit: tuple[float, float], screen_px: tuple[int, int]) -> tuple[float, float]:
    """A `0..1` point to a pixel on the screen. The last coordinate transform in the spike."""
    width, height = screen_px
    return (unit[0] * (width - 1), unit[1] * (height - 1))


class Click(StrEnum):
    down = "down"
    up = "up"


class PinchClick:
    """Pinch to press, release to let go, with two thresholds so it cannot chatter."""

    def __init__(self, closed: float = PINCH_CLOSED, open_: float = PINCH_OPEN) -> None:
        if closed >= open_:
            raise ValueError("the closing threshold must be below the opening one")
        self.closed = closed
        self.open = open_
        self._down = False

    @property
    def down(self) -> bool:
        return self._down

    def release(self) -> Click | None:
        """Let go because the hand vanished or the mode changed. Never presses."""
        if self._down:
            self._down = False
            return Click.up
        return None

    def update(self, ratio: float, *, may_press: bool = True) -> Click | None:
        """One frame's aperture. `may_press=False` forbids a *new* press, never a release.

        The asymmetry is the point. A closed fist puts the thumb right beside the index tip, so
        it reads as a hard pinch — and `mode_for` calls a fist `move`, which made a resting hand
        a held button and every subsequent movement a text selection. The caller therefore
        withholds permission to press unless the index is really extended. Release is never
        withheld: a genuine pinch curls the index as it closes, so a hand that pressed and then
        stopped qualifying must still be able to let go.
        """
        if not self._down and ratio <= self.closed:
            if not may_press:
                return None
            self._down = True
            return Click.down
        if self._down and ratio >= self.open:
            self._down = False
            return Click.up
        return None


class Scroller:
    """Vertical hand movement in the active region to scroll ticks.

    Relative, not absolute: what matters is how far the hand moved since the last frame, so
    scrolling never depends on where in the region you started.
    """

    def __init__(
        self,
        ticks_per_unit: float = 24.0,
        dead_zone: float = 0.004,
        *,
        invert: bool = False,
    ) -> None:
        self.ticks_per_unit = ticks_per_unit
        self.dead_zone = dead_zone
        #: Which way the content goes. The default matches a macOS trackpad with natural
        #: scrolling on: a hand moving **up** pushes the content up, so the view goes down.
        #: A station with natural scrolling off wants the other one, and no amount of reasoning
        #: from this side settles which — the operator's own setting decides, so it is a flag.
        self.invert = invert
        self._last_v: float | None = None
        self._residue = 0.0

    def reset(self) -> None:
        self._last_v = None
        self._residue = 0.0

    def update(self, unit: tuple[float, float]) -> int:
        """Whole scroll ticks to send, positive for content moving up (hand moving up)."""
        v = unit[1]
        if self._last_v is None:
            self._last_v = v
            return 0
        delta = v - self._last_v
        self._last_v = v
        if abs(delta) < self.dead_zone:
            return 0
        # The residue is what makes slow movement scroll at all: a delta worth 0.4 of a tick
        # would otherwise round to nothing forever, and the surface would feel stuck.
        self._residue += delta * self.ticks_per_unit * (-1.0 if self.invert else 1.0)
        ticks = int(self._residue)
        self._residue -= ticks
        return ticks


class Swiper:
    """A three-finger horizontal sweep to one desktop-switch event.

    The refractory period is the whole design: a hand that sweeps across the region passes the
    velocity threshold on a dozen consecutive frames, and without a cooldown that is a dozen
    desktop switches for one gesture.
    """

    def __init__(self, min_travel: float = 0.22, cooldown_s: float = 0.6) -> None:
        self.min_travel = min_travel
        self.cooldown_s = cooldown_s
        self._anchor: tuple[float, float] | None = None
        self._fired_at_s: float | None = None

    def reset(self) -> None:
        self._anchor = None

    def update(self, unit: tuple[float, float], now_s: float) -> Swipe | None:
        if self._anchor is None:
            self._anchor = (unit[0], now_s)
            return None
        travel = unit[0] - self._anchor[0]
        if abs(travel) < self.min_travel:
            return None
        if self._fired_at_s is not None and now_s - self._fired_at_s < self.cooldown_s:
            return None
        self._anchor = (unit[0], now_s)
        self._fired_at_s = now_s
        return Swipe.right if travel > 0 else Swipe.left


class EngageLatch:
    """An open palm held still toggles whether the hand drives the cursor at all.

    The reason this exists: without it, the cursor jumps the moment you scratch your nose in
    front of the camera. Held rather than instant, because an open palm is a common shape and
    a single frame of one should not hand over your mouse. The toggle also has a cooldown, or
    holding the palm would flip engagement on every frame after the hold.
    """

    def __init__(self, hold_s: float = 0.8, cooldown_s: float = 1.2) -> None:
        self.hold_s = hold_s
        self.cooldown_s = cooldown_s
        self._since_s: float | None = None
        self._toggled_at_s: float | None = None
        self._engaged = False

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def progress(self) -> float:
        """How far through the hold we are, `0..1`, for a preview window to draw."""
        if self._since_s is None or self._held_s is None:
            return 0.0
        return min(self._held_s / self.hold_s, 1.0)

    _held_s: float | None = None

    def disengage(self) -> None:
        """Give the mouse back, unconditionally. What the kill switch calls."""
        self._engaged = False
        self._since_s = None
        self._held_s = None

    def update(self, mode: Mode, now_s: float) -> bool:
        """Feed one frame's mode; returns whether engagement changed on this frame."""
        if mode is not Mode.palm:
            self._since_s = None
            self._held_s = None
            return False
        if self._since_s is None:
            self._since_s = now_s
        self._held_s = now_s - self._since_s
        if self._held_s < self.hold_s:
            return False
        if self._toggled_at_s is not None and now_s - self._toggled_at_s < self.cooldown_s:
            return False
        self._engaged = not self._engaged
        self._toggled_at_s = now_s
        self._since_s = None
        self._held_s = None
        return True


@dataclass(frozen=True)
class Intent:
    """One frame's decision. What `run.py` actuates, and the only thing it may act on."""

    mode: Mode
    engaged: bool
    cursor_px: tuple[int, int] | None = None
    click: Click | None = None
    scroll_ticks: int = 0
    swipe: Swipe | None = None
    engagement_changed: bool = False


class HandMouse:
    """The whole state machine: one hand's landmarks in, one `Intent` out.

    Holds every piece of state the gestures need, so `run.py` holds none. The mode switch
    resets the gesture that is no longer active — a scroller that kept its last position
    across a mode change would emit one enormous tick when it came back.
    """

    def __init__(
        self,
        screen_px: tuple[int, int],
        *,
        region: ActiveRegion | None = None,
        smoother: Smoother | None = None,
        scroller: Scroller | None = None,
        modes: ModeFilter | None = None,
    ) -> None:
        self.screen_px = screen_px
        self.region = region or ActiveRegion()
        self.smoother = smoother or Smoother()
        self.click = PinchClick()
        self.scroller = scroller or Scroller()
        self.swiper = Swiper()
        self.latch = EngageLatch()
        self.modes = modes or ModeFilter()
        self._mode = Mode.none

    @property
    def mode(self) -> Mode:
        return self._mode

    def _enter(self, mode: Mode) -> None:
        if mode is self._mode:
            return
        self._mode = mode
        self.scroller.reset()
        self.swiper.reset()
        if mode is not Mode.move:
            self.smoother.reset()

    def lost(self) -> Intent:
        """No hand this frame. Releases anything held rather than leaving a button down."""
        release = self.click.release()
        self.modes.reset()
        self._enter(Mode.none)
        return Intent(mode=Mode.none, engaged=self.latch.engaged, click=release)

    def update(self, points: Points, now_s: float) -> Intent:
        # The filter, not `mode_for`, decides what mode this frame is in: a shape a few degrees
        # from a threshold must not switch the whole machine on one frame.
        mode = self.modes.update(mode_for(points))
        changed = self.latch.update(mode, now_s)
        if not self.latch.engaged:
            # Disengaged: read the shape, actuate nothing, and drop anything held.
            release = self.click.release()
            self._enter(mode)
            return Intent(
                mode=mode,
                engaged=False,
                click=release,
                engagement_changed=changed,
            )
        self._enter(mode)
        unit = self.region.to_unit(points["index_tip"])
        if mode is Mode.move:
            cursor = self.smoother.update(to_screen(unit, self.screen_px))
            # A press needs a genuinely extended index finger. A fist reads as `move` and puts
            # the thumb beside the index tip, which is a pinch by aperture alone — that was the
            # phantom selection. A release is never gated, so a pinch that curls can let go.
            may_press = "index" in extended_fingers(points)
            return Intent(
                mode=mode,
                engaged=True,
                cursor_px=cursor,
                click=self.click.update(pinch_ratio(points), may_press=may_press),
                engagement_changed=changed,
            )
        release = self.click.release()
        if mode is Mode.scroll:
            return Intent(
                mode=mode,
                engaged=True,
                cursor_px=self.smoother.resting,
                click=release,
                scroll_ticks=self.scroller.update(unit),
                engagement_changed=changed,
            )
        if mode is Mode.swipe:
            return Intent(
                mode=mode,
                engaged=True,
                cursor_px=self.smoother.resting,
                click=release,
                swipe=self.swiper.update(unit, now_s),
                engagement_changed=changed,
            )
        return Intent(mode=mode, engaged=True, click=release, engagement_changed=changed)
