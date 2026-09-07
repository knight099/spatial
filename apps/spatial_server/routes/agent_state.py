"""What the spatial agent was shown, and what its turns have cost — reads only.

Two endpoints, and what is *not* here is the design:

- **There is no `POST /api/agent/state` and no `POST /api/agent/context`.** Asking the agent
  for something is a spoken turn (`core.listen`) or a `SkillRequest` the gateway may refuse; it
  is never a route that acts. Nothing acts except through `DoGateway` (CLAUDE.md), and
  `routes/do.py` is the only route module that does.
- **There is no way to hand a context in.** `SpatialContext` is *assembled* from state the desk
  owns, once per perception cycle, by `apps.spatial_server.agent_runtime`. A route that accepted
  one would let a caller tell the model what the bench looks like.

These live in a module of their own rather than in `routes/agent.py` because that file is the
Phase-4 scene-agent surface the dashboard still calls (`POST /api/agent/observe`, `plan`,
`application`, `approve`, `DELETE /api/agent`). That surface predates the gateway and is not
this agent; mixing the two in one file would make "which agent does this path belong to" a
question a reader has to answer from the body of a handler. The split is recorded in
`docs/STATUS.md`, and `tests/test_stage9_runtime.py` pins the legacy
verbs by path so a sixth mutating `/api/agent/*` route cannot appear unnoticed.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.agent_runtime import agent_phases, agent_suppressed
from apps.spatial_server.context import ServerContext, get_context
from core.config import settings

router = APIRouter()


@router.get("/api/agent/state")
async def agent_state(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    """The counters, the last outcome, the suppressions and the phase percentiles.

    `200` on a desk with the runtime off, with `enabled: false` and the reason: a desk that has
    not been given an agent is a normal desk, and an error code would read as a fault.
    """
    runtime = context.agent
    return {
        "enabled": settings.agent_runtime_enabled,
        # Why no turn can run. Empty string means one could.
        "unavailable": runtime.unavailable,
        "contexts_assembled": runtime.contexts,
        "context_version": runtime.versioner.version,
        "triggers_seen": runtime.triggers_seen,
        "cycles_compared": runtime.detector.cycles,
        "quiet_cycles": runtime.detector.suppressed_cycles,
        "stale_dropped": runtime.detector.dropped,
        "turns": runtime.turns,
        "failures": runtime.failures,
        "unstarted": runtime.unstarted,
        "max_concurrent_turns": runtime.max_concurrent,
        # The last turn's outcome, in its own words. Never a verdict: no `Outcome` of
        # `core.verify` can be reached from here, and a turn cannot make a step pass.
        "last_outcome": None if runtime.last_outcome is None else runtime.last_outcome.value,
        # A row per trigger kind, including the two nothing emits, so a zero is a measured
        # zero rather than a missing key.
        "suppressed": agent_suppressed(context),
        # `None` for a phase nobody has run. Instruments, not budgets: none of these four is
        # in `STAGE0_BUDGETS`, because a slow model does not make a slower desk acceptable.
        "phases_p95_ms": agent_phases(context),
        "routed_tasks": [task.value for task in (runtime.router.tasks if runtime.router else ())],
    }


@router.get("/api/agent/context")
async def agent_context(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    """The last assembled `SpatialContext`, for a person debugging what the model was shown.

    Whatever `SpatialContext` holds and nothing else: it carries no frame, no path, no token
    and no licence, so there is nothing here to redact — which is a property of the model
    rather than of this handler, and `tests/test_stage9_runtime.py` asserts it over the payload.
    """
    assembled = context.agent.last_context
    if assembled is None:
        return {"assembled": False, "enabled": settings.agent_runtime_enabled}
    return {"assembled": True, "context": assembled.model_dump(mode="json")}
