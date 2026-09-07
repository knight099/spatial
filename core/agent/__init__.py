"""The spatial intelligence runtime: what an agent is shown, and what it may not do.

This package holds the desk's agent — the thing that is shown a picture of the bench,
proposes an action, and finds out whether it worked. It is defined as much by its
absences as by its contents, and every absence below is asserted structurally by
`tests/test_stage9_architecture.py` rather than left to a reviewer:

**It is a requester, not an actor.** No module here imports `core.surface` (a scene or a
scene store), `apps.spatial_server` (a hub), `devices` (a projector) or `transport`. The
only way anything in this package reaches the desk is by naming a registered skill in a
`SkillRequest` that `core.do.gateway.DoGateway` may refuse. There is no second path, and
adding one would not be a feature — it would be the hole Stage 5.8 closed, reopened.

**Nothing it produces can become a fact.** There is nowhere here to construct a `Verdict`,
name an `Outcome`, append to a `Timeline`, mint a `CapabilityToken` or reach `seal`. A step
passes because a deterministic verifier said so; a model may cause something to be drawn
and may never cause a step to pass. That is the Stage 5.5 → 6A gate, and it governs every
line of this package.

**What the model is shown is assembled, never rediscovered.** `context.py` builds a
`SpatialContext` out of state the desk already owns, and marks every field with where it
came from — a measurement and a guess do not look alike in it, and `unknown` never becomes
`free`. A context that could reach a camera would be a context that can be slow, so
`assemble` is pure: no clock, no socket, no file.

**"Did it work" is a read, not a claim.** `postconditions.py` answers it from the desk's own
state. The model is not consulted, and a model saying "done" over an unchanged desk is
reported as `unverified`.

**It is bounded on every axis** — turns, tool calls, tokens, wall clock and recovery
attempts — and none of those bounds joins `STAGE0_BUDGETS`. A slow model does not make a
slower desk acceptable.
"""

from core.agent.context import (
    MAX_MEMORIES_IN_CONTEXT,
    MAX_SERIALISED_BYTES,
    MAX_THINGS_IN_CONTEXT,
    ContextVersioner,
    DropReport,
    LabelSource,
    MemoryEntryView,
    MemoryView,
    OperatorView,
    ProcedureView,
    ScreenView,
    SpatialContext,
    ThingView,
    WorkspaceView,
    assemble,
    state_fingerprint,
)
from core.agent.loop import (
    DEFAULT_LOOP_LIMITS,
    AgentLoop,
    AgentLoopLimits,
    LoopOutcome,
    LoopResult,
    LoopStep,
    TimedRequests,
)
from core.agent.memory import (
    MAX_MEMORY_TEXT_CHARS,
    UNATTRIBUTED,
    Authorship,
    Forgotten,
    InMemoryMemories,
    MemoryBackend,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
    event_key,
)
from core.agent.postconditions import (
    DEFAULT_POST_CONDITIONS,
    DeskReading,
    HandleExists,
    HandleSource,
    NothingObservable,
    PostCondition,
    SceneVersionMoved,
    TimelineEventAppeared,
    TimelineSource,
    VerdictRecorded,
    VerdictSource,
    VersionSource,
    post_condition_for,
    read_desk,
)
from core.agent.router import (
    ACCEPTABLE_PORTS,
    ROUTE_SETTING,
    ROUTE_TIMEOUT_CEILING_S,
    CostTier,
    ModelRouter,
    ModelTask,
    Port,
    Route,
    RouteSpecInvalid,
    RouteUnavailable,
    parse_routes,
    routes_from_settings,
)
from core.agent.triggers import (
    DRIFT_THRESHOLD,
    MOVE_THRESHOLD_MM,
    PRESENCE_CONFIDENCE,
    ChangeDetector,
    Trigger,
    TriggerKind,
    spoken_trigger,
)

__all__ = [
    "ACCEPTABLE_PORTS",
    "DEFAULT_LOOP_LIMITS",
    "DEFAULT_POST_CONDITIONS",
    "DRIFT_THRESHOLD",
    "MAX_MEMORIES_IN_CONTEXT",
    "MAX_MEMORY_TEXT_CHARS",
    "MAX_SERIALISED_BYTES",
    "MAX_THINGS_IN_CONTEXT",
    "MOVE_THRESHOLD_MM",
    "PRESENCE_CONFIDENCE",
    "ROUTE_SETTING",
    "ROUTE_TIMEOUT_CEILING_S",
    "UNATTRIBUTED",
    "AgentLoop",
    "AgentLoopLimits",
    "Authorship",
    "ChangeDetector",
    "ContextVersioner",
    "CostTier",
    "DeskReading",
    "DropReport",
    "Forgotten",
    "HandleExists",
    "HandleSource",
    "InMemoryMemories",
    "LabelSource",
    "LoopOutcome",
    "LoopResult",
    "LoopStep",
    "MemoryBackend",
    "MemoryEntryView",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "MemoryView",
    "ModelRouter",
    "ModelTask",
    "NothingObservable",
    "OperatorView",
    "Port",
    "PostCondition",
    "ProcedureView",
    "Route",
    "RouteSpecInvalid",
    "RouteUnavailable",
    "SceneVersionMoved",
    "ScreenView",
    "SpatialContext",
    "ThingView",
    "TimedRequests",
    "TimelineEventAppeared",
    "TimelineSource",
    "Trigger",
    "TriggerKind",
    "VerdictRecorded",
    "VerdictSource",
    "VersionSource",
    "WorkspaceView",
    "assemble",
    "event_key",
    "parse_routes",
    "post_condition_for",
    "read_desk",
    "routes_from_settings",
    "spoken_trigger",
    "state_fingerprint",
]
