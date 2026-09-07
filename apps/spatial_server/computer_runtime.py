"""What the desk reads of the machine beside it: one screen model, on the slow loop.

One `ServerContext` field, `computer`, following `do`, `listen`, `guidance`, `verify`, `advisor`,
`shell`, `cast` and `agent` for the same reason those are fields rather than `cached_property`s:
`context.py` is at its size limit.

Four seams are deliberately explicit, and three of them are the ones `cast_runtime.py` states:

- **`core.computer` and `providers.accessibility` are imported inside the functions that need
  them.** The industrial manifest excludes both and `scripts/build_edition.py` does not copy them,
  while this module ships in every edition because `routes/__init__.py` imports the route that
  reads it. Deferred behind `computer_use_enabled`, an industrial station that turned computer use
  on gets an `ImportError` at start-up rather than a desk that half works — the fail-closed seam
  the build lists.

- **It rides the slow loop, and nothing else.** `refresh_screen` is called from
  `perception_cycle`, before `refresh_agent` so a turn is shown this cycle's screen rather than
  the last one's, and never from `fast_loop`: a grab is tens of milliseconds and `fast_loop`'s
  budgets are single-digit. On top of that it is rate-limited by `computer_screen_interval_s` —
  reading somebody's screen thirty times a second is a recording, whatever it is called.

- **There is no second grabber.** The one capture path is `core.cast.source.CaptureSource`, so a
  screen is read through whatever casting already opened. Which means a desk with casting off
  reads nothing, and says which of the two reasons it is: "computer use is off", "casting is off"
  and "this machine has no accessibility adapter" are three situations an operator acts on
  differently, so each is a sentence rather than a flag.

- **Nothing here drives anything.** No broker is built and no skill is registered *by this module*.
  The three adapters that could drive — `providers/pointer/macos.py`, `providers/desktop/macos.py`,
  `providers/browser/cdp.py` — are composed into brokers elsewhere (`pointer_runtime.pointer_group`,
  `desktop_runtime.window_group`, `browser_runtime.browser_group`), each only when its own setting
  and its own adapter are both there; Stage 7's `core.input.host` still has no implementation at
  all. What this module owns of them is two memoised accessors, `accessibility_tree` and
  `window_host`, so a tree and a window host are built once per process behind one permission
  prompt however many callers ask — `cast_runtime` is the second caller and is why they exist.
  `record_action` is likewise the `OutcomeSink` a `PointerBroker` will be built with and is called
  by nothing on this desk: an outcome is decided inside `core.computer.outcome`, by the handler
  that drove, and this module only ever counts one. Which is why the three counters read zero here
  rather than being absent — a station that drove nothing has driven nothing, and that is a
  measurement.

`computer_screen` is deliberately absent from `STAGE0_BUDGETS`, which stays at seven rows: a slow
screen does not make a slower desk acceptable, the same reason `network_camera_capture` is not in
it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from apps.spatial_server.host_adapters import (
    NO_HOST,
    NO_TREE,
    build_accessibility_tree,
    build_host,
)
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has these packages
    from apps.spatial_server.context import ServerContext
    from core.agent.context import ScreenView
    from core.cast.source import CaptureSource
    from core.computer.apps import WindowHost
    from core.computer.commissioning import CommissioningRecord
    from core.computer.displays import DisplayTargetHost
    from core.computer.mapping import PointerMapping
    from core.computer.models import ScreenSnapshot
    from core.computer.outcome import ActionResult
    from core.computer.revoke import EmergencyStop, StopSource
    from core.computer.screen import ScreenModel
    from core.computer.serialize import ActionLock
    from core.computer.tree import AccessibilityTree

#: How much of what a window says reaches the agent's context block. A bound rather than a
#: preference: the text belongs to an application nobody here controls, and `SpatialContext` is
#: capped by bytes as well, so an unbounded summary would push the desk itself out of it.
MAX_SCREEN_SUMMARY_CHARS = 500

DISABLED = "computer use is off on this desk (computer_use_enabled)"
NO_CAPTURE = "no capture source: this desk reads a screen through casting, which is off"
NO_STOP = (
    "this desk has no emergency stop to engage, which cannot happen after ComputerRuntime.ensure"
)


@dataclass
class ComputerRuntime:
    """What the desk can read of the machine, and why it cannot when it cannot.

    The counters are the falsifiable half: a desk with computer use off reaches zero observations
    and zero tree reads, and a desk with it on reaches more than zero, so neither can be mistaken
    for the other by a test or by an operator.
    """

    model: ScreenModel | None = None
    tree: AccessibilityTree | None = None
    unavailable: str | None = None
    #: Why there is no accessibility tree, when there is none. Separate from `unavailable`: a desk
    #: that can see a window and cannot read its controls is still reading the screen.
    tree_unavailable: str | None = None
    #: A latch, and not `tree is None`: a station with no binding answers `None` for ever, and
    #: re-asking a declined permission every cycle is a prompt the operator already answered.
    tree_built: bool = False
    #: This platform's window host, built once by `window_host` and not by `ensure`: reading a
    #: screen needs no window list, and a desk that never names a window must never ask for one.
    host: WindowHost | None = None
    host_unavailable: str | None = None
    host_built: bool = False
    built: bool = False
    #: Snapshots taken. Zero on a desk with computer use off, which is what makes "it reads
    #: nothing" a measurement rather than a default.
    observations: int = 0
    #: Snapshots that carried a `ScreenUnknown` instead of describing a screen.
    unknowns: int = 0
    #: Cycles inside `computer_screen_interval_s` that did not grab.
    throttled: int = 0
    #: Reads of the accessibility tree, counted apart from `observations` — a tree is a
    #: measurement and pixels are an inference, and a desk should be able to say how often it had
    #: the better of the two.
    tree_reads: int = 0
    last_observed_at_s: float | None = None
    last_snapshot: ScreenSnapshot | None = None
    #: Actions that worked, counted apart from failed and unobserved. Zero on a desk with computer
    #: use off, which is what makes "it drove nothing" a measurement rather than a default.
    actions_worked: int = 0
    #: Actions that never reached the host — refused or unmapped.
    actions_failed: int = 0
    #: Actions that landed and could not be observed, on the machine_pass/operator_resolved
    #: precedent. The ratio of this to the other two is the number that says whether this desk can
    #: see what it is doing.
    actions_unobserved: int = 0
    # Built inside `ensure` behind the same deferred import as `model`, for the reason
    # every other `core.computer` name in this module is deferred: an import at module
    # scope would put an excluded package in the industrial artefact's import graph.
    commissioning: CommissioningRecord | None = None
    display_host: DisplayTargetHost | None = None
    mapping: PointerMapping | None = None
    lock: ActionLock | None = None
    stop: EmergencyStop | None = None

    def record_action(self, result: ActionResult) -> None:
        """Count one action's outcome. This is the `OutcomeSink` a `PointerBroker` takes.

        Three counters and not two, on the `machine_pass` / `operator_resolved`
        precedent: the ratio of `unobserved` to the other two is the number that says
        whether this station can see what it is doing, and folding it into
        `actions_failed` destroys exactly that. Nothing here decides an outcome —
        `core.computer.outcome` did, from two readings of the screen's own version.
        """
        from core.computer.outcome import ActionOutcome

        if result.outcome is ActionOutcome.worked:
            self.actions_worked += 1
        elif result.outcome is ActionOutcome.failed:
            self.actions_failed += 1
        else:
            self.actions_unobserved += 1

    def accessibility_tree(self) -> AccessibilityTree | None:
        """This platform's tree, built at most once. `None` when this station has no binding.

        Memoised here rather than in `ensure` because `ensure` is not the only caller any more:
        `cast_runtime` needs the same adapter to say where a window is, and a second one would be a
        second permission prompt for the identical access.
        """
        if not self.tree_built:
            self.tree_built = True
            self.tree, self.tree_unavailable = build_accessibility_tree()
        return self.tree

    def window_host(self) -> WindowHost | None:
        """This platform's window host, built at most once, or `None` with the reason recorded.

        Two callers: `desktop_runtime.window_group`, which puts three skills over it, and
        `cast_runtime`, which asks it which windows exist. One adapter for both, so that a window a
        skill can focus is the same window, by the same handle, that a pane can show.
        """
        if not self.host_built:
            self.host_built = True
            self.host, self.host_unavailable = build_host()
        return self.host

    def ensure(self, context: ServerContext, *, now_s: float | None = None) -> ScreenModel | None:
        """Build the screen model once, or answer `None` and record why there is none."""
        # Build commissioning first, even if ensure has already run
        from core.computer.commissioning import CommissioningCheck, CommissioningRecord

        if self.commissioning is None:
            self.commissioning = CommissioningRecord()

        # Build lock once, before all early returns
        if self.lock is None:
            from core.computer.serialize import ActionLock

            self.lock = ActionLock(timeout_s=settings.computer_action_lock_timeout_s)

        # Build stop once, after lock (it needs the lock to clear it)
        if self.stop is None:
            from core.computer.revoke import EmergencyStop

            self.stop = EmergencyStop(lock=self.lock)

        # Build display host and record if a display is detected
        if self.display_host is None:
            from core.computer.displays import ConfiguredDisplays, DisplayTargetHost

            display_source = ConfiguredDisplays(
                settings.computer_display_width_px, settings.computer_display_height_px
            )
            self.display_host = DisplayTargetHost(display_source)
            if self.display_host.targets():
                import time

                timestamp = now_s if now_s is not None else time.monotonic()
                self.commissioning.record(CommissioningCheck.display_configured, timestamp)

        # Build mapping once. No station in this repository has measured one yet (Task 9).
        if self.mapping is None:
            from core.computer.mapping import unknown_mapping

            self.mapping = unknown_mapping()

        # `identity_verified` and nothing weaker. `configured_scale` is a number somebody typed,
        # and a check named *verified* recorded from it would assert a measurement nobody made —
        # one of the seven gates that let a mouse move, falling to an `.env` line. This is latent
        # today (the mapping built above is always `unknown_mapping()`), which is precisely why
        # it is written this way now rather than when a station first configures a scale.
        from core.computer.mapping import MappingBasis

        if self.mapping.basis is MappingBasis.identity_verified:
            import time

            timestamp = now_s if now_s is not None else time.monotonic()
            self.commissioning.record(CommissioningCheck.coordinate_mapping_verified, timestamp)

        if self.built:
            return self.model
        self.built = True

        if not settings.computer_use_enabled:
            self.unavailable = DISABLED
            return None
        self.accessibility_tree()
        source = _capture_source(context)
        if source is None:
            # No model at all rather than one that would answer `ScreenUnknown.no_source` every
            # cycle: an observation counter that moved on a desk with nothing to observe would
            # make "reads nothing" unfalsifiable.
            self.unavailable = NO_CAPTURE
            return None
        from core.computer.screen import ScreenModel

        # The same object twice, and deliberately: the accessibility API is what knows whether a
        # tree can be read *and* where the window is, so there is one adapter, one permission and
        # one refusal. A second geometry port would be a second thing that could disagree about
        # whether this station can see the machine at all.
        self.model = ScreenModel(source=source, tree=self.tree, geometry=self.tree)
        self.unavailable = None
        return self.model


def _capture_source(context: ServerContext) -> CaptureSource | None:
    """The one capture path this desk has: whatever casting already opened.

    Deliberately not a second grabber. A second capture path would be a second permission
    prompt, a second throttle and a second thing to audit — the reason `core/computer/screen.py`
    holds no `mss` import either.

    A *display* source in preference to a window source, which is why this is not simply "the
    first source". Since `cast_runtime` began offering one source per castable window, the first
    would often be one application's rectangle — `ScreenModel` would describe that window as the
    screen, `screen_version` would move only when those pixels moved, and every Stage 13 coordinate
    would be checked against an observation of part of the display it names. A window is a thing
    *on* the screen; the screen is the display.
    """
    controller = context.cast.ensure(context)
    if controller is None:
        return None
    from core.cast.window import WINDOW_SOURCE_PREFIX

    fallback: CaptureSource | None = None
    for source_id in controller.sources():
        source = controller.source(source_id)
        if source is None:  # pragma: no cover - a listed source is a registered source
            continue
        if not source_id.startswith(WINDOW_SOURCE_PREFIX):
            return source
        if fallback is None:
            fallback = source
    # No display source at all: a station whose only sources are windows reads one rather than
    # nothing, because `ScreenUnknown.no_source` would say this desk cannot see, which is false.
    return fallback


async def refresh_screen(context: ServerContext, *, now_s: float) -> None:
    """Read the screen at most once per `computer_screen_interval_s`. Never raises into the loop.

    Called from `perception_cycle`. Costs one comparison until `computer_use_enabled`: an
    unconfigured desk builds no model, opens no capture source and asks no accessibility API
    anything, which is what makes zero observations a measurement.
    """
    runtime = context.computer
    if not settings.computer_use_enabled:
        runtime.unavailable = DISABLED
        return
    model = runtime.ensure(context, now_s=now_s)
    if model is None:
        return
    last = runtime.last_observed_at_s
    if last is not None and now_s - last < settings.computer_screen_interval_s:
        runtime.throttled += 1
        return
    runtime.last_observed_at_s = now_s
    try:
        snapshot = model.observe(now_s)
    # Narrow deliberately, and for the reason `refresh_understanding` narrows: a vanished window,
    # a withdrawn permission and a missing binding are what a read absorbs. A programming error is
    # not, and one hidden here would leave the desk reporting a merely degraded screen.
    except (RuntimeError, ValueError, OSError, ImportError) as error:
        runtime.unavailable = f"the screen could not be read ({type(error).__name__})"
        return
    runtime.observations += 1
    runtime.last_snapshot = snapshot
    if snapshot.describing:
        runtime.unavailable = None
        return
    runtime.unknowns += 1
    # The enumerated reason, which is what `ScreenUnknown` exists for: "we could not look" never
    # collapses into a screen with nothing on it.
    runtime.unavailable = str(snapshot.unknown)


def screen_view(context: ServerContext) -> ScreenView | None:
    """The agent's `screen` block, or `None` when nobody has read a screen.

    `None` rather than an empty `ScreenView`: a block naming no application, with no text in it,
    is a description of a blank desktop, and "we did not look" is not that. `basis` is the field
    that says which kind of claim this is — a tree read what an application says about itself,
    pixels are an inference about some colours — and it is never guessed.
    """
    from core.agent.context import ScreenView
    from core.computer.tree import read_window_text

    runtime = context.computer
    snapshot = runtime.last_snapshot
    if snapshot is None or not snapshot.describing:
        return None
    claim = None
    if runtime.tree is not None and snapshot.focused_window is not None:
        runtime.tree_reads += 1
        claim = read_window_text(snapshot.focused_window, tree=runtime.tree)
    window = snapshot.windows[0] if snapshot.windows else None
    return ScreenView(
        # Display text on both, because an application wrote them: `SpatialContext` fences every
        # string it shows a model, and these two are the ones somebody else composed.
        app_name=None if snapshot.app_name is None else snapshot.app_name.as_display_text(),
        window_title=None if window is None else window.title.as_display_text(),
        summary=(
            None if claim is None else claim.text.as_display_text()[:MAX_SCREEN_SUMMARY_CHARS]
        ),
        # A tree said so, or pixels did. The snapshot's own basis is the fallback rather than a
        # default: a claim with no tree behind it is an inference and says so.
        basis=(snapshot.basis if claim is None else claim.basis).value,
        observed_at_s=snapshot.observed_at_s,
        source_name="none" if runtime.model is None else runtime.model.source_name,
    )


def stop_host_control(context: ServerContext, *, source: StopSource, now_s: float) -> None:
    """Withdraw host control from outside the gateway.

    The stop exists on every desk: `ensure` builds it before it checks anything, so
    there is no "nothing to stop" state to report."""
    runtime = context.computer
    # Ensure the runtime is built, so stop is never None
    runtime.ensure(context, now_s=now_s)
    stop = runtime.stop
    if stop is None:
        # An explicit raise rather than an `assert`: under `python -O` the assertion vanishes and
        # the spoken emergency stop would fail with an `AttributeError` on `None` instead of
        # stopping. `ensure` builds the stop before any early return, so reaching here is a
        # programming error — and it must still be loud in an optimised build.
        raise RuntimeError(NO_STOP)
    stop.engage(now_s, source)


__all__ = [
    "DISABLED",
    "MAX_SCREEN_SUMMARY_CHARS",
    "NO_CAPTURE",
    "NO_HOST",
    "NO_STOP",
    "NO_TREE",
    "ComputerRuntime",
    "refresh_screen",
    "screen_view",
    "stop_host_control",
]
