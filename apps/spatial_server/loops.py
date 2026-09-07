"""Pipeline loops.

Split deliberately: fingertip tracking and hit-testing run at camera rate, and
nothing slower shares their coroutine. As one loop, the end-to-end budget was
hostage to the slowest perception step.

The loops take their work as parameters rather than reading a hook off the context:
the seam a test needs belongs in the signature, not in shared mutable state.

Nothing here consults a model. The fast loop turns a fingertip position into a
scene element by arithmetic alone; the AI never controls projector pixels.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from typing import Protocol

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from apps.spatial_server.perception import perception_cycle
from core.config import settings
from core.projection.dwell_ring import apply_dwell_rings
from core.simulation import Fingertip, SyntheticHandDriver
from core.surface import RectMM, SceneElement
from core.telemetry import StageTimer

logger = logging.getLogger(LOGGER_NAME)

FAST_LOOP_HZ = 60.0
PERCEPTION_LOOP_HZ = 30.0

POINTER_SIZE_MM = 40.0

# The pointer's appearance, in CSS property names as the wire speaks them. `kind` is
# not a rendering instruction: the client emits it as `data-kind` and takes every
# visual from `style`, so a pointer without a style is a transparent div. Geometry
# stays out of here — the renderer strips position/left/top/width/height from any
# server style, and `bounds` is where the millimetres belong.
POINTER_STYLE: dict[str, str] = {
    "border": "3px solid #39f",
    "border-radius": "50%",
    # Without this the border grows the box past the bounds the server chose.
    "box-sizing": "border-box",
    "background": "rgba(51, 153, 255, 0.15)",
}

# The simulated sweep, in desk millimetres: a slow traverse that keeps producing
# distinct pointer positions so the transport carries a genuine multi-frame stream.
SIM_PATH_START_MM = (60.0, 120.0)
SIM_PATH_END_MM = (360.0, 120.0)
SIM_PATH_DURATION_MS = 4000.0


class TipSource(Protocol):
    def next_tip(self) -> Fingertip | None: ...


class NullTipSource:
    """No tips. Real fingertip input is not yet wired to the fast loop.

    This is a deliberate scope boundary, not an oversight: wiring real fingertips
    into the fast loop is interaction work for a later stage. Inert and audible
    beats a stub that reads as wired.
    """

    def next_tip(self) -> Fingertip | None:
        return None


class LoopingTipSource:
    """Replays a driver's finite path forever.

    `SyntheticHandDriver.frames()` is a finite iterator and `fast_loop` may run
    without an iteration bound, so the path restarts instead of running dry.
    """

    def __init__(self, driver: SyntheticHandDriver) -> None:
        self._driver = driver
        self._frames: Iterator[Fingertip] = driver.frames()

    def next_tip(self) -> Fingertip | None:
        try:
            return next(self._frames)
        except StopIteration:
            self._frames = self._driver.frames()
            return next(self._frames, None)


def default_tip_source() -> TipSource:
    if not settings.simulation:
        logger.info("Fast loop running without a tip source: real hand input is not wired yet")
        return NullTipSource()
    return LoopingTipSource(
        SyntheticHandDriver.line(
            start=SIM_PATH_START_MM,
            end=SIM_PATH_END_MM,
            duration_ms=SIM_PATH_DURATION_MS,
            hz=FAST_LOOP_HZ,
        )
    )


def pointer_element(tip: Fingertip) -> SceneElement:
    """The pointer, centred on the fingertip. Bounds are desk millimetres."""
    return SceneElement(
        id="pointer",
        kind="ring",
        bounds=RectMM(
            x_mm=tip.x_mm - POINTER_SIZE_MM / 2.0,
            y_mm=tip.y_mm - POINTER_SIZE_MM / 2.0,
            w_mm=POINTER_SIZE_MM,
            h_mm=POINTER_SIZE_MM,
        ),
        z=100,
        style=dict(POINTER_STYLE),
    )


async def fast_loop(
    context: ServerContext,
    *,
    tips: TipSource | None = None,
    iterations: int | None = None,
) -> None:
    """Camera-rate interaction: read a tip, write the scene, push the diff."""
    source = tips if tips is not None else default_tip_source()
    period = 1.0 / FAST_LOOP_HZ
    count = 0
    while iterations is None or count < iterations:
        tip = source.next_tip()
        if tip is not None:
            # StageTimer wraps the work and not the sleep: this is a per-iteration work
            # measurement, which is why the split is proven by cadence, not by this series.
            #
            # It also wraps only an iteration that has a tip. Timing the tipless path
            # recorded a sub-microsecond sample per iteration and reported `end_to_end`
            # as met on a projector drawing nothing; with no sample at all,
            # LatencyBudget.check's unmeasured-must-fail rule reports it honestly.
            with StageTimer("end_to_end", context.recorder):
                # The pointer marks where the tip is; the rings show what is charging.
                # Both are written in one commit so a diff never shows the ring at a
                # position the pointer has already left.
                #
                # Dwell state is read, not computed, here: the perception loop already
                # drives the controller with a real calibration and element list, so the
                # fast loop stays a renderer and takes on no perception responsibility.
                scene = apply_dwell_rings(
                    context.scene_store.scene.with_element(pointer_element(tip)),
                    context.planar_interaction.dwell_states(),
                )
                update = context.scene_store.set_scene(scene)
                # The update is still read here, to skip the fan-out when the pointer
                # did not move; the hub itself sends from the store, not from this value.
                if update.ops:
                    await context.surface_hub.broadcast()
        count += 1
        await asyncio.sleep(period)


async def slow_loop(
    context: ServerContext,
    *,
    cycle: Callable[[ServerContext], Awaitable[None]] | None = None,
    iterations: int | None = None,
) -> None:
    """Perception at its own rate. Nothing here blocks the fast loop."""
    work = cycle if cycle is not None else perception_cycle
    period = 1.0 / PERCEPTION_LOOP_HZ
    count = 0
    while iterations is None or count < iterations:
        await work(context)
        count += 1
        await asyncio.sleep(period)


def start_loops(context: ServerContext) -> list[asyncio.Task[None]]:
    return [
        asyncio.create_task(fast_loop(context), name="spatial-fast-loop"),
        asyncio.create_task(slow_loop(context), name="spatial-perception-loop"),
    ]
