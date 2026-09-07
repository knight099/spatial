"""The Phase-4 projection agent: observe, plan, approve, clear, restore.

This surface predates Stage 3's gateway, and Stage 9's and Stage 10's carry-forwards both asked
whether it should survive now that a model's only route to the desk is a `SkillRequest`. **Settled
here: it survives, and it is no longer anonymous.**

Three things that settlement means, and one it does not.

- **Every verb that changes anything needs a session.** `SessionDep` on all six, so the desk knows
  who asked before it puts light on the bench or appends a record. A dev desk with no gateway
  configured answers `503` and a signed-out browser `401` — the same two answers `routes/do.py`
  gives, for the same reason: an unauthenticated caller is not an operator.
- **Every mutation is audited.** One line per verb in the gateway's own `AuditLog`, which is what
  makes "what happened at this desk" answerable for this surface too. The line carries
  `decided_by: route`, because no `PolicyEngine` decided it and a reader must not mistake the
  entry for one the policy allowed.
- **`GET /api/agent` is left open**, like the reads in `routes/agent_state.py`: it reports the
  drafting state and changes nothing.

What this is *not*: these are not skills, and this is still the one route module besides
`routes/do.py` that touches the desk without the gateway's registry, tiers and reversers. It draws
through `context.planar_surface` rather than through a `surface.*` skill, so it cannot be undone
by `DoGateway.undo` and no capability narrows it beyond "a session exists". Retiring it in favour
of `surface.*` skills is still the right destination — recorded in
`docs/STATUS.md` — and gating it is what stops it being a hole in the
meantime rather than what makes it correct.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from ai.models import (
    GeminiProjectionGuidance,
    SceneAgentPlanRequest,
    SceneAgentStatus,
    SceneApplication,
    SceneApplicationRequest,
    SceneUnderstandingRequest,
)
from apps.spatial_server.auth import GatewayDep, SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.services.calibration import resolve_planar_calibration
from apps.spatial_server.services.projection import (
    agent_layout_bounds,
    agent_projection_elements,
    local_scene_application,
)
from apps.spatial_server.services.records import persist_phase4_record
from core.do.gateway import DoGateway, monotonic_s
from core.do.session import Session

router = APIRouter()

#: Why an entry here is not a policy decision. Written into every line so the one field a reader
#: filters on (`allowed`) cannot be read as "the `PolicyEngine` said yes" — nothing asked it.
ROUTE_DECIDED = "route"

#: What the reason column says. A sentence rather than a code, because the audit log is read by a
#: person asking what happened at this desk.
PHASE4_REASON = "Phase-4 projection agent: a signed-in session, no skill and no capability."


def note(
    gateway: DoGateway, session: Session, event: str, detail: Mapping[str, object]
) -> None:
    """One audit line for one mutation of the projected overlay or the Phase-4 records."""
    entry: dict[str, object] = {
        "at_s": monotonic_s(),
        "event": event,
        "session_id": session.id,
        "principal_id": session.principal.id,
        "role": session.principal.role.value,
        "allowed": True,
        "decided_by": ROUTE_DECIDED,
        "reason": PHASE4_REASON,
    }
    entry.update(detail)
    gateway.audit.append(entry)


@router.get("/api/agent")
async def scene_agent_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.scene_agent.status().model_dump(mode="json")


@router.post("/api/agent/observe")
async def observe_for_scene_agent(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep, request: SceneUnderstandingRequest) -> dict[str, object]:
    goal = request.goal or context.scene_intent.goal
    response = context.scene_planner.understand(goal)
    if request.use_gemini:
        if context.gemini_scene is None:
            raise HTTPException(status_code=409, detail="Enable SPATIAL_GEMINI_SCENE_ENABLED before requesting Gemini scene understanding")
        frame = context.camera.get_rgb_frame()
        if frame is None:
            raise HTTPException(status_code=503, detail="Camera frame unavailable")
        try:
            visual_summary = await context.gemini_scene.describe_scene(frame, goal)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        response = response.model_copy(update={"summary": visual_summary, "source": context.gemini_scene.name})
    note(gateway, session, "phase4_scene_observed", {"source": response.source})
    return context.scene_agent.observe(response).model_dump(mode="json")


@router.post("/api/agent/plan")
async def plan_scene_automation(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep, request: SceneAgentPlanRequest) -> dict[str, object]:
    if request.use_gemini:
        if context.gemini_agent is None:
            raise HTTPException(status_code=409, detail="Enable SPATIAL_GEMINI_AGENT_ENABLED before requesting Gemini agent planning")
        observation = context.scene_agent.status().observation
        if observation is None:
            raise HTTPException(status_code=409, detail="Analyze the scene before asking the agent to plan a projection")
        try:
            result = await context.gemini_agent.plan_with_tools(
                request.instruction,
                observation.summary,
                context.spatial_tools.list_objects,
                context.spatial_tools.find_object,
                context.spatial_tools.measure_object,
            )
            guidance = GeminiProjectionGuidance(
                message=result.message,
                explanation=result.explanation,
                highlight_labels=result.highlight_labels,
            )
            status = context.scene_agent.plan_with_gemini_guidance(request, guidance)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"Gemini agent plan was invalid: {error}") from error
        persist_phase4_record(
            context,
            "audit",
            "gemini_agent_plan_drafted",
            {"instruction": request.instruction, "tool_names": result.tool_names},
        )
        note(
            gateway,
            session,
            "phase4_plan_drafted",
            {"instruction": request.instruction, "planner": "gemini"},
        )
        return status.model_dump(mode="json")
    try:
        drafted = context.scene_agent.plan(request).model_dump(mode="json")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    note(
        gateway,
        session,
        "phase4_plan_drafted",
        {"instruction": request.instruction, "planner": "local"},
    )
    return drafted


@router.post("/api/agent/application")
async def create_scene_application(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep, request: SceneApplicationRequest) -> dict[str, object]:
    observation = context.scene_agent.status().observation
    if observation is None:
        raise HTTPException(status_code=409, detail="Analyze the scene before asking the agent to create an application")
    application = local_scene_application(request.request)
    if request.use_gemini:
        if context.gemini_scene is None:
            raise HTTPException(status_code=409, detail="Enable SPATIAL_GEMINI_SCENE_ENABLED before requesting Gemini application design")
        frame = context.camera.get_rgb_frame()
        if frame is None:
            raise HTTPException(status_code=503, detail="Camera frame unavailable")
        try:
            generated = await context.gemini_scene.design_application(frame, request.request, observation.summary)
            application = SceneApplication.model_validate(json.loads(generated))
        except (RuntimeError, ValueError, json.JSONDecodeError) as error:
            raise HTTPException(status_code=422, detail=f"Gemini application design was invalid: {error}") from error
    try:
        planned = context.scene_agent.plan_application(request, application).model_dump(mode="json")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    note(
        gateway,
        session,
        "phase4_application_drafted",
        {"request": request.request, "designer": "gemini" if request.use_gemini else "local"},
    )
    return planned


@router.post("/api/agent/approve")
async def approve_scene_automation(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep) -> dict[str, object]:
    plan = context.scene_agent.status().plan
    if plan is None:
        raise HTTPException(status_code=409, detail="Create a projection plan before approving it")
    calibration = resolve_planar_calibration(context)
    try:
        elements = agent_projection_elements(context, plan, calibration)
        context.planar_surface.set_agent_elements(elements, agent_layout_bounds(calibration))
        context.scene_agent.approve()
        persist_phase4_record(context, "projection_layout", calibration.id, context.scene_agent.status())
        persist_phase4_record(context, "audit", "projection_approved", {"calibration_id": calibration.id, "instruction": plan.instruction})
        # After the light is on the desk, not before: an audit line for a projection that raised
        # on the way out would record something the operator never saw.
        note(
            gateway,
            session,
            "phase4_projection_approved",
            {"calibration_id": calibration.id, "instruction": plan.instruction},
        )
        return context.scene_agent.status().model_dump(mode="json")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.delete("/api/agent")
async def clear_scene_automation(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep) -> dict[str, object]:
    context.planar_surface.clear_agent_elements()
    note(gateway, session, "phase4_projection_cleared", {})
    return context.scene_agent.clear().model_dump(mode="json")


@router.post("/api/agent/layout/{calibration_id}/restore")
async def restore_projection_layout(context: Annotated[ServerContext, Depends(get_context)], gateway: GatewayDep, session: SessionDep, calibration_id: str) -> dict[str, object]:
    payload_json = context.phase4_repository.latest("projection_layout", calibration_id)
    if payload_json is None:
        raise HTTPException(status_code=404, detail="Saved projection layout was not found")
    calibration = resolve_planar_calibration(context, calibration_id)
    try:
        restored = SceneAgentStatus.model_validate_json(payload_json)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Saved projection layout is invalid: {error}") from error
    if restored.plan is None or restored.plan.status != "applied":
        raise HTTPException(status_code=422, detail="Saved projection layout was not approved")
    elements = agent_projection_elements(context, restored.plan, calibration)
    context.planar_surface.set_agent_elements(elements, agent_layout_bounds(calibration))
    persist_phase4_record(context, "audit", "projection_restored", {"calibration_id": calibration_id})
    note(gateway, session, "phase4_projection_restored", {"calibration_id": calibration_id})
    return restored.model_dump(mode="json")
