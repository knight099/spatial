"""The harness: webcam → MediaPipe → `HandMouse` → a sink. Dry by default.

    python3 -m spikes.hand_mouse.run --show            # watch it decide, touch nothing
    python3 -m spikes.hand_mouse.run --show --arm      # let it drive the Mac

Everything above the intent is the platform's own code: `providers.vision.hands`'s real
`MediaPipeHandDetector`, the real `Observation`, and `core.telemetry.LatencyRecorder` for the
numbers. So the two things a bench actually needs to know — how long a frame takes end to end,
and whether the gestures fire when you mean them — are measured with the components a proper
integration would use, not with a mock of them.

Why this is a spike and not a feature: nothing here asks anybody's permission. A fingertip is
not a principal holding a token, so there is no `SkillRequest`, no `PolicyEngine.evaluate` and
no audit line, and putting one on this path would mean a `PointerSink` reachable without the
gateway — the one guarantee this repository does not bend
(`docs/computer-use/07-cast-shell-extension.md` §5 records the decision). This file therefore
lives outside every package: `spikes/` has no `__init__.py`, ships in no edition, and imports
one way only.

**How to drive it.** Hold an open palm still for about a second to take the mouse, and again
to give it back. Then: index finger out moves the cursor and a thumb-to-index pinch clicks and
drags; index and middle scrolls; index, middle and ring sweeps sideways to change desktop.
`q` or `Esc` in the preview window revokes and exits; so does Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import sys
import time
from datetime import UTC, datetime

import cv2

from core.telemetry.latency import LatencyRecorder, StageTimer
from devices.sensors.base import Observation
from providers.vision.hands import MediaPipeHandDetector
from spikes.hand_mouse.actuate import DryRunSink, Sink, build_sink
from spikes.hand_mouse.handmouse import (
    ActiveRegion,
    HandMouse,
    Intent,
    Mode,
    ModeFilter,
    Scroller,
    Smoother,
)

#: What a frame's whole trip should fit inside to feel attached to your hand. Not a
#: `LatencyBudget`: `STAGE0_BUDGETS` stays at seven rows and a spike does not get an eighth.
#: Printed against the measured p95 at exit so the number is a comparison, not a vibe.
FRAME_TARGET_MS = 33.3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="store_true",
        help="actually drive the Mac. Without it, every intent is counted and discarded.",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--screen",
        type=str,
        default=None,
        help="screen size as WIDTHxHEIGHT. Read from the display when omitted.",
    )
    parser.add_argument("--show", action="store_true", help="open a preview window")
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help=(
            "do not flip the camera frame. Use this if the preview already reads like a "
            "mirror — some cameras and capture stacks mirror for you, and flipping twice "
            "sends the cursor the wrong way."
        ),
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.2,
        help="fraction of each frame edge outside the active region",
    )
    parser.add_argument("--alpha", type=float, default=0.35, help="cursor smoothing, 0..1")
    parser.add_argument(
        "--scroll-gain",
        type=float,
        default=24.0,
        help="scroll ticks per full sweep of the active region",
    )
    parser.add_argument(
        "--invert-scroll",
        action="store_true",
        help="reverse the scroll direction. Use it if natural scrolling is off on this Mac.",
    )
    parser.add_argument(
        "--mode-frames",
        type=int,
        default=3,
        help=(
            "consecutive frames a new hand shape must hold before the mode changes. Higher is "
            "steadier and slower to respond; 1 disables the filter."
        ),
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="stop after this long. Useful for an unattended measurement.",
    )
    return parser.parse_args(argv)


def screen_size(stated: str | None) -> tuple[int, int]:
    """The screen to map onto: what was asked for, else what the display says.

    Refuses rather than guessing a default resolution. A mapping onto a screen size nobody
    measured puts the cursor a proportion of the way from where the operator pointed, which is
    the same failure `MappingBasis.unknown` exists to refuse on the platform side.
    """
    if stated is not None:
        width, _, height = stated.partition("x")
        return (int(width), int(height))
    try:
        import Quartz
    except ImportError as error:  # pragma: no cover - depends on the `computer` extra
        raise SystemExit(
            "no --screen given and pyobjc is not installed, so the screen size is unknown. "
            "Install the `computer` extra or pass --screen 1920x1080."
        ) from error
    bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return (int(bounds.size.width), int(bounds.size.height))


def actuate(sink: Sink, intent: Intent) -> None:
    """The only function in the spike that touches the machine.

    Order matters: a press is posted at the point the cursor was just moved to, so the move
    goes first, and a scroll or a swipe is never combined with either because `HandMouse`
    reports exactly one mode per frame.
    """
    if intent.cursor_px is not None:
        if intent.click is not None:
            # A press or a release needs a point, and the freshest one is this frame's.
            if intent.click.value == "down":
                sink.move(intent.cursor_px)
                sink.press(intent.cursor_px)
            else:
                sink.release(intent.cursor_px)
            return
        if intent.mode is Mode.move:
            sink.move(intent.cursor_px)
    elif intent.click is not None and intent.click.value == "up":
        # A release with nowhere to put it: the sink posts it wherever the press was, which is
        # the only honest answer and the reason `QuartzSink` remembers.
        sink.release((0, 0))
    if intent.scroll_ticks:
        sink.scroll(intent.scroll_ticks)
    if intent.swipe is not None:
        sink.swipe(intent.swipe)


def annotate(frame: cv2.typing.MatLike, mouse: HandMouse, intent: Intent) -> None:
    """Draw the state onto the preview. Reading it is how you tune the thresholds."""
    colour = (0, 220, 0) if intent.engaged else (110, 110, 110)
    lines = [
        f"{'ENGAGED' if intent.engaged else 'idle'}  mode={intent.mode.value}",
        f"cursor={intent.cursor_px}  click={intent.click.value if intent.click else '-'}",
        f"scroll={intent.scroll_ticks}  swipe={intent.swipe.value if intent.swipe else '-'}",
        f"palm hold {mouse.latch.progress:.0%}  flicker rejected {mouse.modes.rejected}",
    ]
    for row, text in enumerate(lines):
        cv2.putText(
            frame, text, (12, 28 + row * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA
        )


def report(
    recorder: LatencyRecorder, sink: Sink, mouse: HandMouse, frames: int, hands: int
) -> None:
    """What the run measured. Printed once, at the end, whatever ended it."""
    print(f"\nframes {frames}, frames with a hand {hands}")
    # A large fraction here means the shape thresholds do not suit this hand; a flat zero over a
    # long run with gestures in it means the filter is inert and the stutter is elsewhere.
    print(f"mode changes suppressed as flicker: {mouse.modes.rejected}")
    if recorder.samples("hand_mouse_frame"):
        p50 = recorder.percentile("hand_mouse_frame", 50)
        p95 = recorder.percentile("hand_mouse_frame", 95)
        verdict = "within" if p95 <= FRAME_TARGET_MS else "OVER"
        print(f"frame latency p50 {p50:.1f} ms, p95 {p95:.1f} ms — {verdict} {FRAME_TARGET_MS} ms")
    else:
        print("no frame was timed, so this run measured nothing")
    if isinstance(sink, DryRunSink):
        print(
            f"dry run: {sink.moves} moves, {sink.presses} presses, {sink.releases} releases, "
            f"{sink.scroll_ticks} scroll ticks, swipes {[s.value for s in sink.swipes]}"
        )


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    screen_px = screen_size(args.screen)
    sink = build_sink(arm=args.arm)
    if args.arm:
        print("ARMED: this will move your real cursor. Open palm to engage, q/Esc to stop.")
    else:
        print("dry run: nothing will be touched. Add --arm when the gestures read right.")

    mouse = HandMouse(
        screen_px,
        region=ActiveRegion(margin=args.margin),
        smoother=Smoother(alpha=args.alpha),
        scroller=Scroller(ticks_per_unit=args.scroll_gain, invert=args.invert_scroll),
        modes=ModeFilter(hold_frames=args.mode_frames),
    )
    detector = MediaPipeHandDetector(max_num_hands=1)
    recorder = LatencyRecorder()
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"camera {args.camera} did not open")

    stopping = False

    def stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    mirror = not args.no_mirror
    started_s = time.monotonic()
    frames = 0
    hands = 0
    try:
        while not stopping:
            ok, bgr = camera.read()
            if not ok:
                break
            frames += 1
            with StageTimer("hand_mouse_frame", recorder):
                if mirror:
                    # The one and only mirroring, and it happens to the *frame* — before the
                    # detector, before the mapping and before the preview — so all three agree
                    # about which way is right. Doing it in the mapping instead is what made
                    # the cursor run backwards on a camera that already mirrors: two flips
                    # cancel, and the preview still read the wrong way round.
                    bgr = cv2.flip(bgr, 1)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                observation = Observation(
                    sensor_id="spike-webcam", timestamp=datetime.now(UTC), rgb=rgb
                )
                detected = await detector.detect(observation)
                now_s = time.monotonic()
                if detected and detected[0].landmarks_2d:
                    hands += 1
                    intent = mouse.update(detected[0].landmarks_2d, now_s)
                else:
                    intent = mouse.lost()
                actuate(sink, intent)
            if args.show:
                annotate(bgr, mouse, intent)
                cv2.imshow("hand mouse (q to quit)", bgr)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.seconds is not None and time.monotonic() - started_s >= args.seconds:
                break
    finally:
        # Revoke before anything else: a run that ended mid-pinch has left a button down on a
        # machine somebody is using, and the window it is dragging is theirs.
        sink.revoke()
        mouse.latch.disengage()
        camera.release()
        with contextlib.suppress(cv2.error):
            cv2.destroyAllWindows()
        report(recorder, sink, mouse, frames, hands)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
