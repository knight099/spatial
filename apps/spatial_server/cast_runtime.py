"""Cast panes inside the server: what holds them, and what the perception loop calls.

One `ServerContext` field, `cast`, following `do`, `listen`, `guidance`, `verify`, `advisor` and
`shell`. A field rather than a `cached_property` for the reason those are: `context.py` is at its
size limit.

Three seams are deliberately explicit, and they are the same three `shell_runtime.py` states:

- **`core.cast` and `providers.capture` are imported inside the functions that need them.** The
  industrial manifest excludes `core.cast` and `scripts/build_edition.py` does not copy it, while
  this module ships in every edition because `routes/__init__.py` imports the route that reads it.
  Deferred behind `cast_enabled`, an industrial station that turned casting on gets an
  `ImportError` at start-up rather than a desk that half works — the fail-closed seam the build
  lists.

- **A desk with no capture backend has no panes, and says so.** `ensure` catches
  `CaptureUnavailable` and records the reason on the runtime, which the route reports. It does not
  raise into `perception_cycle`: a missing extra must not stop a desk from doing everything else.

- **Nothing here grabs on its own schedule.** `refresh_cast` passes the wall clock to the
  controller, which owns the throttle. There is no thread and no timer, so a cast pane cannot
  outrun the perception loop that draws it.

`cast_frame` and `cast_grabs` are deliberately absent from `STAGE0_BUDGETS`: a slow window does not
make a slower desk acceptable, the same reason `network_camera_capture` is not in it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.config import settings

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - import cycle, and the industrial build has no cast
    from collections.abc import Sequence

    from apps.spatial_server.context import ServerContext
    from core.cast.controller import CastController
    from core.cast.skills import CastBroker
    from core.cast.source import CaptureSource
    from core.cast.store import PaneImageStore
    from core.do.registry import SkillRegistry

#: Said when the desk could name a window but computer use is off. Reading where somebody's window
#: is on their screen is reading their machine, so it asks the same permission `refresh_screen` does
#: rather than arriving free with the `cast` extra.
NO_COMPUTER_USE = "computer use is off, so no individual window can be named (computer_use_enabled)"


class CastSkills:
    """The cast broker and its four skills, in the shape `do_runtime.SkillGroup` asks for.

    The same seam `ShellSkills` is: `do_runtime` ships in every edition and must not name
    `core.cast`, so the import lives here, inside the branch `cast_enabled` guards.
    """

    def __init__(self, broker: CastBroker) -> None:
        self._broker = broker

    @property
    def broker(self) -> CastBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.cast import skills as cast_skills

        cast_skills.register(registry)


@dataclass
class CastRuntime:
    """The panes on the desk, their bytes, and why there are none when there are none.

    `unavailable` is a sentence, not a flag: "this machine has no capture backend" and "casting
    was never turned on" are different situations and an operator acts differently on each.
    """

    controller: CastController | None = None
    store: PaneImageStore | None = None
    group: CastSkills | None = None
    unavailable: str | None = None
    built: bool = False
    #: How many of the controller's sources are one host window rather than a whole display.
    #: Zero on every desk in this repository, and a measurement rather than a default: a station
    #: with the extra, the permission and a window in the right place reaches more than zero.
    window_sources: int = 0
    #: Why there are none, when there are none — off, no adapter, or the host's own answer. A
    #: sentence for the reason `unavailable` is one: "casting cannot see a window" has four causes
    #: and an operator fixes a different thing for each.
    windows_unavailable: str | None = None
    #: `UncastableReason` name → how many windows it accounted for, from the one look taken while
    #: the sources were built. Published so a desk with windows and no pane can say which.
    windows_dropped: dict[str, int] = field(default_factory=dict)

    def ensure(self, context: ServerContext) -> CastController | None:
        """Build the cast controller once, or answer `None` and record why."""
        if self.built:
            return self.controller
        self.built = True
        if not settings.cast_enabled:
            self.unavailable = "casting is off on this desk (cast_enabled)"
            return None
        from core.cast.source import CaptureUnavailable

        try:
            self.controller, self.store, self.group = _build(context)
        except CaptureUnavailable as error:
            # Recorded rather than raised: a station missing an extra should still run.
            self.unavailable = str(error)
            self.controller = None
            self.store = None
            self.group = None
        return self.controller


def _build(context: ServerContext) -> tuple[CastController, PaneImageStore, CastSkills]:
    """The store, the sources and the controller, in one place so they share the pane ids."""
    from core.cast.controller import CastController
    from core.cast.skills import CastBroker
    from core.cast.store import PaneImageStore
    from providers.capture.window import WindowCaptureSource, display_regions

    store = PaneImageStore(max_panes=settings.cast_max_panes)
    # One source per attached display, at the display's full extent. `display_regions` raises
    # `CaptureUnavailable` when the extra is absent, which `ensure` turns into a reason rather than
    # a crash, and it is the one place `mss`'s monitor table is read — the regions it returns are
    # also what places a window inside a display, so both kinds of source agree about where the
    # screen is by construction.
    regions = display_regions()
    sources: list[CaptureSource] = [
        WindowCaptureSource(source_id=f"display-{index}", region=region, display=index)
        for index, region in enumerate(regions, start=1)
    ]
    # Then one source per castable *window*, when this station can name one. A window source is
    # offered alongside the display rather than instead of it: the display is what `ScreenModel`
    # describes as the screen, and `computer_runtime._capture_source` prefers it for that reason.
    sources.extend(_window_sources(context, regions))
    controller = CastController(
        sources,
        store,
        context.scene_store,
        context.surface_hub,
        max_fps=settings.cast_max_fps,
        max_panes=settings.cast_max_panes,
    )
    # The broker reads the controller and queues for it; it never draws. That is what makes a
    # synchronous skill handler safe to reach from a dwell on the desk.
    return controller, store, CastSkills(CastBroker(controller))


def _window_sources(
    context: ServerContext, displays: Sequence[tuple[int, int, int, int]]
) -> tuple[CaptureSource, ...]:
    """One source per host window this desk may show, and the reason when there are none.

    Four reasons, each recorded on the runtime and each fixed by doing something different:
    computer use is off, this platform has no window host, the host would not answer, or every
    window it named was uncastable — and `core.cast.window.UncastableReason` says which, counted.

    The window host and the accessibility tree come from `ComputerRuntime`'s memoised accessors, so
    a window a `computer.*` skill can focus is the same window, under the same handle, that a pane
    can show. Building a second pair here would be a second permission prompt and two window lists
    that need not agree.
    """
    runtime = context.cast
    if not settings.computer_use_enabled:
        runtime.windows_unavailable = NO_COMPUTER_USE
        return ()
    host = context.computer.window_host()
    if host is None:
        runtime.windows_unavailable = context.computer.host_unavailable
        return ()
    from core.cast.window import HostLocator
    from providers.capture.window import WindowRegionSource

    locator = HostLocator(host, context.computer.accessibility_tree(), displays=displays)
    try:
        targets, dropped = locator.resolve()
    # Narrow for the reason `refresh_screen` is narrow: a withdrawn permission and a binding that
    # cannot reach its session bus are what listing windows absorbs. A programming error is not.
    except (RuntimeError, OSError) as error:
        runtime.windows_unavailable = f"the host would not list its windows ({type(error).__name__})"
        return ()
    runtime.windows_dropped = {reason.value: count for reason, count in dropped.items()}
    runtime.window_sources = len(targets)
    if not targets:
        runtime.windows_unavailable = (
            "this host named no castable window"
            if not dropped
            else "no window on this host can be cast: "
            + ", ".join(f"{count} {reason.value}" for reason, count in sorted(dropped.items()))
        )
        return ()
    runtime.windows_unavailable = None
    return tuple(WindowRegionSource(target, locator) for target in targets)


def cast_group(context: ServerContext) -> CastSkills | None:
    """The broker and skills the gateway should register, or `None` on a desk that casts nothing."""
    context.cast.ensure(context)
    return context.cast.group


async def refresh_cast(context: ServerContext) -> bool:
    """One pass over the open panes. Returns whether this desk casts at all.

    Cheap on a desk with casting off by construction: `ensure` answers `None` after one
    comparison and nothing else here runs.
    """
    controller = context.cast.ensure(context)
    if controller is None:
        return False
    # Requested changes first, then the grab pass, so a pane asked for a moment ago is showing a
    # frame by the time this cycle draws — the same order `refresh_guidance` drains `incoming` in.
    await _apply_commands(context)
    await controller.refresh(_now_s())
    return True


async def _apply_commands(context: ServerContext) -> None:
    """Act on what the `cast.*` skills queued. A skill validated; this one carries it out.

    Anything that has become untrue since the skill answered is dropped and logged rather than
    forced: a pane the operator closed in the meantime must not reappear because a queued move
    named it.
    """
    runtime = context.cast
    if runtime.group is None or runtime.controller is None:
        return
    from core.cast.controller import UnknownSource
    from core.cast.pane import TooManyPanes

    controller = runtime.controller
    for command in runtime.group.broker.drain():
        if command.action == "open" and command.bounds_mm is not None:
            try:
                await controller.open(command.source_id, command.bounds_mm)
            except (TooManyPanes, UnknownSource) as error:
                # The handler checked both before queueing, so reaching here means the desk
                # changed in between. Logged rather than raised: a refused pane must not stop
                # the perception cycle that draws the other three.
                logger.info("cast: %s could not be opened: %s", command.source_id, error)
        elif command.action == "move" and command.bounds_mm is not None:
            if await controller.move(command.pane_id, command.bounds_mm) is None:
                logger.info("cast: pane %s was gone before its move ran", command.pane_id)
        elif command.action == "close":
            await controller.close(command.pane_id)


def _now_s() -> float:
    """The wall clock. A grab schedule is measured in seconds of real time, and the fake sources
    the suite uses are driven by a stated `now_s` rather than by this."""
    return time.time()


__all__ = ["NO_COMPUTER_USE", "CastRuntime", "CastSkills", "cast_group", "refresh_cast"]
