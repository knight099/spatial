from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from ai.models import SOPWorkflowRequest
from apps.spatial_server.auth import SessionDep, require_role
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.schemas import WorkflowEvidenceRequest
from apps.spatial_server.services.calibration import resolve_planar_calibration
from apps.spatial_server.services.measurement import visible_object_labels
from apps.spatial_server.services.projection import (
    agent_layout_bounds,
    workflow_projection_elements,
)
from apps.spatial_server.services.records import persist_phase4_record
from core.do.identity import Role

router = APIRouter()


@router.get("/api/workflow")
async def workflow_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.sop_workflow.status().model_dump(mode="json")


@router.post("/api/workflow/sop")
async def load_workflow_sop(context: Annotated[ServerContext, Depends(get_context)], request: SOPWorkflowRequest) -> dict[str, object]:
    try:
        status = context.sop_workflow.load(request)
        persist_phase4_record(context, "sop", request.title, request)
        persist_phase4_record(context, "audit", "sop_loaded", {"title": request.title, "steps": len(status.steps)})
        return status.model_dump(mode="json")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/api/workflow/sop/approve")
async def approve_workflow_sop(context: Annotated[ServerContext, Depends(get_context)], session: SessionDep) -> dict[str, object]:
    # Approval used to trust an `X-Spatial-Role` header, which any caller could set.
    # It now needs a session signed in with an approver's credentials.
    require_role(session, Role.approver)
    role = session.principal.role.value
    status = context.sop_workflow.status()
    if status.title is None or not status.steps:
        raise HTTPException(status_code=409, detail="Load an SOP before approving it")
    persist_phase4_record(context, "sop_approval", status.title, {"title": status.title, "approved": True}, role)
    persist_phase4_record(context, "audit", "sop_approved", {"title": status.title}, role)
    return {"title": status.title, "approved": True, "role": role}


@router.post("/api/workflow/sop/{title}/restore")
async def restore_workflow_sop(context: Annotated[ServerContext, Depends(get_context)], title: str) -> dict[str, object]:
    payload_json = context.phase4_repository.latest("sop", title)
    if payload_json is None:
        raise HTTPException(status_code=404, detail="Saved SOP was not found")
    try:
        status = context.sop_workflow.load(SOPWorkflowRequest.model_validate_json(payload_json))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Saved SOP is invalid: {error}") from error
    persist_phase4_record(context, "audit", "sop_restored", {"title": title, "steps": len(status.steps)})
    return status.model_dump(mode="json")


@router.post("/api/workflow/start")
async def start_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    calibration = resolve_planar_calibration(context)
    title = context.sop_workflow.status().title
    approval = None if title is None else context.phase4_repository.latest("sop_approval", title)
    if approval is None:
        raise HTTPException(status_code=409, detail="An approver must approve this SOP before starting the workflow")
    try:
        status = context.sop_workflow.start(visible_object_labels(context))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    context.planar_surface.set_agent_elements(workflow_projection_elements(context, status, calibration), agent_layout_bounds(calibration))
    persist_phase4_record(context, "workflow_state", status.title or "active", status)
    return status.model_dump(mode="json")


@router.post("/api/workflow/advance")
async def advance_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    calibration = resolve_planar_calibration(context)
    try:
        status = context.sop_workflow.advance(visible_object_labels(context))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if status.stage == "active":
        context.planar_surface.set_agent_elements(workflow_projection_elements(context, status, calibration), agent_layout_bounds(calibration))
    else:
        context.planar_surface.clear_agent_elements()
    persist_phase4_record(context, "workflow_state", status.title or "active", status)
    persist_phase4_record(context, "audit", "workflow_advanced", {"title": status.title, "stage": status.stage})
    return status.model_dump(mode="json")


@router.post("/api/workflow/pause")
async def pause_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    try:
        status = context.sop_workflow.pause()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    context.planar_surface.clear_agent_elements()
    persist_phase4_record(context, "workflow_state", status.title or "active", status)
    return status.model_dump(mode="json")


@router.post("/api/workflow/resume")
async def resume_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    calibration = resolve_planar_calibration(context)
    try:
        status = context.sop_workflow.resume(visible_object_labels(context))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    context.planar_surface.set_agent_elements(workflow_projection_elements(context, status, calibration), agent_layout_bounds(calibration))
    persist_phase4_record(context, "workflow_state", status.title or "active", status)
    return status.model_dump(mode="json")


@router.post("/api/workflow/rollback")
async def rollback_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    calibration = resolve_planar_calibration(context)
    try:
        status = context.sop_workflow.rollback(visible_object_labels(context))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    context.planar_surface.set_agent_elements(workflow_projection_elements(context, status, calibration), agent_layout_bounds(calibration))
    persist_phase4_record(context, "workflow_state", status.title or "active", status)
    persist_phase4_record(context, "audit", "workflow_rolled_back", {"title": status.title, "step": status.current_step.index if status.current_step else None})
    return status.model_dump(mode="json")


@router.post("/api/workflow/evidence")
async def capture_workflow_evidence(context: Annotated[ServerContext, Depends(get_context)], request: WorkflowEvidenceRequest) -> dict[str, object]:
    status = context.sop_workflow.status()
    if status.stage not in {"active", "paused"} or status.current_step is None:
        raise HTTPException(status_code=409, detail="Start a workflow before recording evidence")
    frame = context.camera.get_rgb_frame()
    qr_codes = [] if frame is None else context.qr_scanner.scan(frame)
    if request.require_qr and not qr_codes:
        raise HTTPException(status_code=422, detail="No QR checkpoint was detected")
    evidence: dict[str, object] = {
        "title": status.title,
        "step": status.current_step.index,
        "instruction": status.current_step.instruction,
        "note": request.note.strip(),
        "qr_codes": qr_codes,
    }
    persist_phase4_record(context, "evidence", f"{status.title or 'workflow'}-{status.current_step.index}", evidence)
    persist_phase4_record(context, "audit", "workflow_evidence", evidence)
    return evidence


@router.delete("/api/workflow")
async def clear_workflow(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    context.planar_surface.clear_agent_elements()
    status = context.sop_workflow.clear()
    persist_phase4_record(context, "audit", "workflow_cleared", {})
    return status.model_dump(mode="json")
