"""The spatial agent inside the server: what it is shown, when it wakes, and what it costs.

One `ServerContext` field, `agent`, following `do`, `listen`, `guidance`, `verify`, `shell`,
`cast` and `advisor` for the same reason: `context.py` is at its size limit and the composition
belongs where the decisions are. Five seams are deliberately explicit:

- **It rides the slow loop, and nothing else.** `refresh_agent` is called from
  `perception_cycle`, after `refresh_understanding` / `draw_understanding`, and never from
  `fast_loop`: one turn is a model call plus a gateway call plus two readings of the desk, and
  `fast_loop`'s budgets are single-digit milliseconds. `tests/test_stage9_runtime.py` asserts
  the absence by reading `loops.py` with `ast`.

- **It is asleep until something changes.** `core.agent.triggers.ChangeDetector` compares the
  context this cycle assembled against the previous one. A desk nobody touched produces no
  triggers, and the suppression is *counted* rather than merely silent — a detector that has
  been broken so badly it never fires must not read like a quiet bench.

- **At most one turn is in flight.** A station has one desk and one operator, so a second turn
  starting while the first is still running would let one turn's post-condition read the other
  turn's effect. `AgentLoop.run` refuses re-entry itself; this runtime refuses before that, and
  counts the cycle it declined to start on.

- **The turn is a seam, not a hard-wired model.** `runner` is the one callable that runs a turn.
  It is `None` on every desk in this repository, because a turn needs the gateway (a `503`
  until a station is commissioned) *and* a routed model (`SPATIAL_AGENT_MODEL_ROUTES`, empty by
  default), and `unavailable` says which. Nothing here constructs a client: `core.agent.router`
  names an adapter, and turning a name into a thing that can be called happens at this edge.

- **The phase timings are instruments, not budgets.** `agent_observe`, `agent_plan`, `agent_act`
  and `agent_verify` are recorded into the shared `LatencyRecorder` by `AgentLoop` itself, and
  none of them joins `STAGE0_BUDGETS`. `agent_phases` reports `None` for a phase nobody has
  run — never `0.0`, which would read as an instant desk.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.computer_runtime import screen_view
from apps.spatial_server.fusion_runtime import link_views
from core.agent.context import (
    ContextVersioner,
    DeskSource,
    GuidanceSource,
    SpatialContext,
    assemble,
)
from core.agent.loop import ACT_STAGE, OBSERVE_STAGE, PLAN_STAGE, VERIFY_STAGE, LoopOutcome
from core.agent.memory import InMemoryMemories, MemoryStore
from core.agent.router import ModelRouter, ModelTask, routes_from_settings
from core.agent.triggers import ChangeDetector, Trigger, TriggerKind
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext

logger = logging.getLogger(LOGGER_NAME)

#: The four phases of a turn, in the order they happen. Instruments: a bench can find out what
#: a turn costs, and no row of `STAGE0_BUDGETS` is added by any of them.
PHASE_STAGES = (OBSERVE_STAGE, PLAN_STAGE, ACT_STAGE, VERIFY_STAGE)

#: Why there is no runtime, when there is none. Stated rather than logged once at start-up: a
#: desk that never wakes should be able to say which of the two halves it is missing.
NO_GATEWAY = "no capability gateway on this desk, so no turn could act; see /api/do/state"
NO_ROUTE = f"no model is routed for {ModelTask.planning.value}; set SPATIAL_AGENT_MODEL_ROUTES"
DISABLED = "SPATIAL_AGENT_RUNTIME_ENABLED is off"

#: One turn, given the trigger that woke it and the context it was woken about. Returns nothing
#: the runtime trusts: what happened is read back off the desk by `core.agent.postconditions`,
#: and this is only how the runtime learns the turn finished.
TurnRunner = Callable[[Trigger, SpatialContext], Awaitable[LoopOutcome]]


@dataclass
class AgentRuntime:
    """What the agent has been shown, how often it woke, and the reason it cannot act."""

    #: The three horizons, over the in-memory backend. There is no filesystem backend for the
    #: reason `GuidanceRuntime.content` has none: nothing under `apps/spatial_server/` writes on
    #: its own authority, so memories survive only until restart.
    memories: MemoryStore = field(
        default_factory=lambda: MemoryStore(InMemoryMemories(), subject=settings.desk_id)
    )
    router: ModelRouter | None = None
    detector: ChangeDetector = field(default_factory=ChangeDetector)
    versioner: ContextVersioner = field(default_factory=ContextVersioner)
    #: The last context assembled, which is both what a turn was woken about and what
    #: `GET /api/agent/context` publishes. One holder, so two readers cannot disagree.
    last_context: SpatialContext | None = None
    runner: TurnRunner | None = None
    unavailable: str = DISABLED
    #: Contexts assembled. Zero on a desk with the runtime off, which is the assertion that
    #: makes "asks nobody anything" falsifiable.
    contexts: int = 0
    #: Triggers `detect` produced, across every cycle.
    triggers_seen: int = 0
    #: Turns started. Never more than one per cycle, and never two at once.
    turns: int = 0
    #: Turns that raised. Counted rather than propagated: one bad turn must not stop the desk.
    failures: int = 0
    #: Cycles where a trigger fired and no turn could be started — no runner, or one already
    #: running. Counted for the reason `desk_observation_skips` is: a silent skip reads as a
    #: healthy loop.
    unstarted: int = 0
    #: How many turns were in flight at once, at the most. One is the ceiling, and a test
    #: asserts it is exactly one rather than at most one.
    max_concurrent: int = 0
    in_flight: int = 0
    last_outcome: LoopOutcome | None = None


def agent_router(context: ServerContext) -> ModelRouter:
    """The configured routes, parsed once. An unrouted task refuses; it never falls back."""
    runtime = context.agent
    if runtime.router is None:
        runtime.router = ModelRouter(
            routes_from_settings(settings.agent_model_routes, settings.agent_route_timeout_s)
        )
    return runtime.router


def agent_unavailable(context: ServerContext) -> str:
    """The reason no turn can run, or `""` when one could. Never raises."""
    if not settings.agent_runtime_enabled:
        return DISABLED
    if context.agent.runner is not None:
        return ""
    if context.do.gateway is None:
        return NO_GATEWAY
    if ModelTask.planning not in agent_router(context).tasks:
        return NO_ROUTE
    # Both halves are present and nothing has built a runner over them yet. That is the state
    # Stage 9's carry-forward records: no `SkillRequest` has ever come from a model on a
    # commissioned desk, because no desk in this repository is commissioned.
    return NO_GATEWAY


async def refresh_agent(context: ServerContext, *, now_s: float) -> None:
    """Assemble a context, look for a change, and start at most one turn.

    Called from `perception_cycle`. Costs nothing at all until `agent_runtime_enabled`: an
    unconfigured desk does not even assemble a context, which is what makes "zero contexts
    assembled" a measurement rather than a default.
    """
    runtime = context.agent
    if not settings.agent_runtime_enabled:
        runtime.unavailable = DISABLED
        return

    current = runtime.versioner.next(_assemble(context, now_s=now_s))
    runtime.contexts += 1
    previous = runtime.last_context
    runtime.last_context = current
    runtime.unavailable = agent_unavailable(context)

    triggers = () if previous is None else runtime.detector.detect(previous, current)
    runtime.triggers_seen += len(triggers)
    if not triggers:
        return

    runner = runtime.runner
    if runner is None or runtime.in_flight:
        runtime.unstarted += 1
        return

    # The first trigger only. The rest were counted and are deliberately dropped: a cycle that
    # started four turns would be four turns arguing about the same desk.
    trigger = triggers[0]
    if not runtime.detector.accept(trigger, context_version=current.context_version):
        runtime.unstarted += 1
        return

    runtime.turns += 1
    runtime.in_flight += 1
    runtime.max_concurrent = max(runtime.max_concurrent, runtime.in_flight)
    try:
        runtime.last_outcome = await runner(trigger, current)
    # Narrow deliberately, and for the reason `refresh_understanding` narrows: a broken
    # endpoint, an unreadable reply and a missing model are what a turn absorbs. A programming
    # error is not, and one hidden here would leave the desk reporting a degraded model.
    except (RuntimeError, ValueError, OSError, ImportError, TimeoutError) as error:
        runtime.failures += 1
        logger.warning("agent turn raised %s", type(error).__name__)
    finally:
        runtime.in_flight -= 1


def agent_phases(context: ServerContext) -> dict[str, float | None]:
    """The p95 of each phase, or `None` for a phase nobody has run.

    `None` rather than `0.0`: `LatencyRecorder.percentile` refuses an empty series, and a zero
    would read as a desk that thought instantly.
    """
    recorder = context.recorder
    return {
        stage: (recorder.percentile(stage, 95.0) if recorder.samples(stage) else None)
        for stage in PHASE_STAGES
    }


def agent_suppressed(context: ServerContext) -> dict[str, int]:
    """Per-kind suppressions, with a row for every kind — including the ones nothing emits."""
    counted = context.agent.detector.suppressed
    return {kind.value: counted.get(kind, 0) for kind in TriggerKind}


def _assemble(context: ServerContext, *, now_s: float) -> SpatialContext:
    """One `SpatialContext` out of the owners that already hold the state.

    Neither source is constructed here. `desk_sense` is a `cached_property` whose camera
    resolution opens the camera, so it is read only if something already built it — which
    `perception_cycle` did, four calls earlier, on any desk with a camera. `guidance.controller`
    is `None` until a procedure is loaded, and reading the attribute cannot build one.
    """
    desk: DeskSource | None = context.__dict__.get("desk_sense")
    guidance: GuidanceSource | None = context.guidance.controller
    return assemble(
        world=context.world,
        desk_sense=desk,
        guidance=guidance,
        memory=context.agent.memories.recall(),
        # What the machine beside the desk was last seen showing, or `None` — which is "nobody
        # looked", not "an empty screen". `refresh_screen` ran earlier in this same cycle, so a
        # turn is shown this cycle's screen rather than the last one's.
        screen=screen_view(context),
        # What this desk believes connects the two, each claim carrying its basis and its
        # measured confidence. Empty on every desk that reads no screen.
        links=link_views(context),
        now_s=now_s,
    )


__all__ = [
    "DISABLED",
    "NO_GATEWAY",
    "NO_ROUTE",
    "PHASE_STAGES",
    "AgentRuntime",
    "TurnRunner",
    "agent_phases",
    "agent_router",
    "agent_suppressed",
    "agent_unavailable",
    "refresh_agent",
]
