from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.services.calibration import resolve_planar_calibration
from apps.spatial_server.services.interaction import interaction_status_payload

router = APIRouter()


@router.get("/api/interaction/status")
async def interaction_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return interaction_status_payload(context)


@router.post("/api/interaction/validation/start")
async def start_interaction_validation(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    resolve_planar_calibration(context)
    context.planar_interaction.reset()
    context.planar_surface.reset()
    context.scene_agent.clear()
    context.sop_workflow.clear()
    context.interaction_validation.start()
    return interaction_status_payload(context)


@router.post("/api/interaction/validation/stop")
async def stop_interaction_validation(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    context.interaction_validation.stop()
    return interaction_status_payload(context)
