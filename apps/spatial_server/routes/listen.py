"""The `/api/listen/*` surface: six routes, and no audio in any of them.

Three routes are desk-local — state, mute, unmute — and answer normally on a desk with
no gateway, because muting a microphone is not an action on the host and "stop
listening" must not need somebody to be signed in.

Three routes borrow a session — arm, disarm, text — and answer 503 with the same
message `/api/do/*` uses when this desk has no gateway. `POST /api/listen/text` is the
accessibility and test entry point: it goes through the identical pipeline, router,
agent and gateway chain as speech, so there is no second, laxer path into the desk.

Every body here is JSON text. No route takes bytes, an upload, or a sample rate.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from apps.spatial_server.auth import GatewayDep, SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.listen_runtime import ListenRuntime
from core.config import settings
from core.do.gateway import monotonic_s
from core.listen.models import ListenState
from core.listen.pipeline import SPOKEN_STAGES
from core.listen.repair import HELD, acted_of, outcome_of, spoken_of

router = APIRouter()

ContextDep = Annotated[ServerContext, Depends(get_context)]

MAX_TEXT_LENGTH = 500


class TextRequest(BaseModel):
    """What an operator typed. Text only, and bounded — a spoken command is short."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


def _runtime(context: ServerContext) -> ListenRuntime:
    context.listen.ensure(context)
    return context.listen


def _stage_payload(context: ServerContext) -> dict[str, dict[str, object]]:
    """What each leg of a spoken turn has cost so far.

    `None` rather than `0.0` for a stage nobody has run: `LatencyRecorder.percentile`
    refuses an empty series, and a zero here would read as an instant desk. `count` is
    what says whether the two numbers beside it mean anything.
    """
    stages: dict[str, dict[str, object]] = {}
    for stage in SPOKEN_STAGES:
        samples = context.recorder.samples(stage)
        stages[stage] = {
            "count": len(samples),
            "p50_ms": context.recorder.percentile(stage, 50.0) if samples else None,
            "p95_ms": context.recorder.percentile(stage, 95.0) if samples else None,
        }
    return stages


def _state_payload(context: ServerContext) -> dict[str, object]:
    runtime = _runtime(context)
    pipeline = runtime.pipeline
    state = pipeline.state if pipeline is not None else ListenState.idle
    return {
        "enabled": settings.listen_enabled,
        "state": str(state),
        "muted": state is ListenState.muted,
        "armed": runtime.armed_session_id is not None,
        "transcripts": pipeline.transcripts if pipeline is not None else 0,
        "last_said": pipeline.last_said if pipeline is not None else None,
        "wake_word": settings.listen_wake_word,
        # Measured, not budgeted: two of the three wait on a model, and a slow model does
        # not make a slower desk acceptable, so none of them is in `STAGE0_BUDGETS`.
        "stages": _stage_payload(context),
        # Why this desk cannot do everything a listener can do: no model, no speech
        # engine, no gateway. Empty when there is nothing missing.
        "error": runtime.error,
    }


@router.get("/api/listen/state")
async def listen_state(context: ContextDep) -> dict[str, object]:
    return _state_payload(context)


@router.post("/api/listen/mute")
async def listen_mute(context: ContextDep) -> dict[str, object]:
    runtime = _runtime(context)
    if runtime.pipeline is not None:
        runtime.pipeline.mute()
    return _state_payload(context)


@router.post("/api/listen/unmute")
async def listen_unmute(context: ContextDep) -> dict[str, object]:
    runtime = _runtime(context)
    if runtime.pipeline is not None:
        runtime.pipeline.unmute()
    return _state_payload(context)


@router.post("/api/listen/arm")
async def listen_arm(
    context: ContextDep, _gateway: GatewayDep, session: SessionDep
) -> dict[str, object]:
    """Lend this session to the microphone. The desk gets no authority of its own."""
    runtime = _runtime(context)
    runtime.arm(session.id)
    return _state_payload(context)


@router.post("/api/listen/disarm")
async def listen_disarm(
    context: ContextDep, _gateway: GatewayDep, session: SessionDep
) -> dict[str, object]:
    runtime = _runtime(context)
    runtime.disarm(session.id)
    return _state_payload(context)


@router.post("/api/listen/text")
async def listen_text(
    context: ContextDep, gateway: GatewayDep, session: SessionDep, request: TextRequest
) -> dict[str, object]:
    runtime = _runtime(context)
    pipeline = runtime.pipeline
    if pipeline is None:  # pragma: no cover - `ensure` always builds one
        raise HTTPException(status_code=503, detail=runtime.error or "No listener on this desk.")
    now_s = monotonic_s()
    wire = runtime.token(gateway, now_s)
    result = await pipeline.ingest_text(
        request.text, wire, now_s, session_id=runtime.armed_session_id
    )
    outcome = outcome_of(result)
    return {
        "outcome": outcome,
        "spoken_reply": spoken_of(result),
        # What happened on the host, not what was understood. A held action has not
        # happened yet, which is the whole point of holding it.
        "acted": acted_of(result) and wire is not None,
        "held": outcome == HELD,
        "session_id": session.id,
        "state": str(pipeline.state),
    }
