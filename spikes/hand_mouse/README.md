# Hand mouse — a spike, not a feature

Control this Mac with one webcam and your hand. Written to answer three questions a bench
cannot answer on paper: how far a fingertip can be trusted as a cursor, how a pinch feels as a
click, and what a whole frame costs end to end on this machine.

```bash
python3 -m pytest -q spikes/hand_mouse                 # the logic, no camera needed
python3 -m spikes.hand_mouse.run --show                # watch it decide, touch nothing
python3 -m spikes.hand_mouse.run --show --arm          # let it drive
```

Open palm held ~1 s takes the mouse; hold it again to give it back. Then:

| Shape | What it does |
|---|---|
| index out | the cursor follows your fingertip |
| index out, thumb pinches it | press; hold to drag; let go to release |
| index + middle | vertical hand movement scrolls |
| index + middle + ring | a sideways sweep switches desktop (Control-arrow) |

`q` or `Esc` in the preview quits; so does Ctrl-C. Either way the run releases anything held
before it exits, so it cannot leave your machine mid-drag.

**If the cursor goes the wrong way, the preview will tell you.** The frame is flipped once, at
capture, before the detector and the preview see it — so the preview reads like a mirror and the
cursor follows your hand. If your camera already mirrors, the preview will look *un*-mirrored
(your right hand appearing on the left) and the cursor will run backwards; add `--no-mirror` and
both fix together. That the two symptoms always agree is the point of doing the flip in one
place: mirroring belongs to the frame, and `ActiveRegion` deliberately has no flag for it.

**If scrolling sticks, or selects things you did not select, the preview will tell you that too.**
Both symptoms had one cause: a middle finger a few degrees from the extension threshold bounces
`scroll` ↔ `move` frame to frame, and each bounce resets the scroller *and* opens a `move` frame
in which a folded thumb reads as a pinch. A shape now has to hold for `--mode-frames` (3)
consecutive frames before the mode changes, and the preview's `flicker rejected` counter is how
many shapes were suppressed on the way. A large number against a short run means the thresholds
do not suit your hand; a flat zero over a run with gestures in it means the filter is inert.

Separately, a closed fist is `move` with the thumb resting on the index tip — a hard pinch by
aperture alone — so a press now also needs a genuinely extended index finger. A release never
does, or a pinch that curls as it closes would stick down.

`--scroll-gain` (24 ticks per full sweep of the region) and `--invert-scroll` are the two knobs
for scrolling itself; which way is "down" depends on whether natural scrolling is on.

## Why it lives in `spikes/` and not in the platform

Because nothing here asks anybody's permission, and the platform's central guarantee is that
**nothing acts on the host except through `DoGateway`**. A fingertip is not a principal holding
a token: there is no `SkillRequest` to evaluate, no capability to narrow, no confirmation to
answer and no audit line to write. `docs/computer-use/07-cast-shell-extension.md` §5 records
that decision for touch-through on a cast pane, and it applies unchanged here.

So this directory is outside every package — no `__init__.py`, which also keeps
`tests/test_stage6a_import_graph.py::test_the_top_level_package_set_is_the_tree` true — ships in
no edition, and is imported by nothing under `core/`, `apps/`, `providers/` or `devices/`. The
arrow points one way: the spike reads the platform.

What it does reuse is deliberate, so its measurements transfer:

* `providers.vision.hands.MediaPipeHandDetector` — the real adapter, in `VIDEO`-equivalent mode
* `devices.sensors.base.Observation` — the real frame type
* `providers.pointer.macos.QuartzPointer` — the real sink, for every event it implements
* `core.telemetry.LatencyRecorder` / `StageTimer` — the real instruments

`spikes/hand_mouse/handmouse.py` is the part worth keeping: pure, clock-free, camera-free, and
tested with dictionaries of floats. If any of this is ever promoted, that file is the
`core.interaction.gestures`-shaped half and everything else is scaffolding.

## What it cannot do

**Point at your monitor and have the cursor go where you are aiming.** That needs a ray from
your finger in world coordinates, which needs `MultiViewHandTriangulator` over **two calibrated
cameras** — one camera can never earn `has_3d` (`docs/hands.md`). What this spike gives you is
an air trackpad: your hand's place inside a central rectangle of the camera frame maps to a
place on the screen. Related, and not the same thing.

Also absent, on purpose: typing (`QuartzPointer.type_text` raises, and `input.type` on the
platform is content-free by design), any window move or resize, and any right or middle button.

## Prerequisites

```bash
python3 -m pip install '.[computer]'    # pyobjc — not currently installed
```

Then grant your terminal **Accessibility** permission (System Settings → Privacy & Security →
Accessibility) or `--arm` will post events nothing receives. macOS also asks for Camera access
on the first run. Without the extra, `--show` and the dry run still work: the logic, the
detector and the timings need no Quartz — only actuation does.

## What to write down after a run

The harness prints frame-latency p50/p95 against 33.3 ms, the frames with a hand in them, and
the dry-run counters. What a bench should record beyond that:

* **Jitter.** Rest your hand still and watch the cursor. `--alpha` lower is calmer and laggier.
* **Reachability.** Can you get to all four screen corners without leaving the frame? If not,
  raise `--margin`.
* **Click reliability.** Out of twenty deliberate pinches, how many pressed once? A miss is a
  `PINCH_CLOSED` that is too tight; a double is `PINCH_OPEN` too close to it.
* **False engagement.** How often did an open palm take the mouse when you did not mean it?

Those four numbers are the ones an integration plan would need, and none of them is knowable
without a hand in front of a camera — which is the entire reason this exists.

## Where this stops being the answer

The moment the projector is on the desk. The platform's cursor story is not "the webcam sees
your hand, so drive the mouse"; it is a calibrated desk in millimetres
(`core/desk_sense/autocal.py` needs the projector to calibrate at all), a commissioned station
(`core.computer.commissioning`, seven checks), a measured `PointerMapping` with a basis, and a
click that arrives through the gateway with an `ActionResult`. This spike is how you learn what
that will feel like before building it — nothing more, and it should be deleted rather than
grown.
