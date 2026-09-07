from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.services.calibration import (
    multi_projector_output_diagnostics,
    resolve_planar_calibration,
)
from apps.spatial_server.services.records import persist_phase4_record
from core.projection.planar import PlanarProjectionRenderer

router = APIRouter()


@router.get("/api/projection/preview.svg")
async def projection_preview(context: Annotated[ServerContext, Depends(get_context)], calibration_id: str | None = Query(default=None)) -> Response:
    calibration = resolve_planar_calibration(context, calibration_id)
    renderer = PlanarProjectionRenderer(calibration, context.projector.get_resolution())
    return Response(
        content=renderer.render_svg(context.planar_surface.elements(calibration), context.planar_interaction.hovered_target_ids()),
        media_type="image/svg+xml",
    )


@router.get("/api/projection/multi-projector/diagnostics")
async def multi_projector_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return multi_projector_output_diagnostics(context)


@router.put("/api/projection/multi-projector/{projector_id}/active-calibration/{calibration_id}")
async def select_active_projector_calibration(context: Annotated[ServerContext, Depends(get_context)],
    projector_id: str,
    calibration_id: str,
) -> dict[str, object]:
    try:
        calibration = context.planar_calibration_repository.load(calibration_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Planar calibration not found") from error
    if calibration.projector_id != projector_id:
        raise HTTPException(status_code=422, detail="Planar calibration does not belong to this projector")
    context.active_projector_calibration_ids[projector_id] = calibration_id
    persist_phase4_record(
        context,
        "projector_calibration_selection",
        projector_id,
        {"calibration_id": calibration_id},
    )
    persist_phase4_record(
        context,
        "audit",
        "projector_active_calibration_selected",
        {"projector_id": projector_id, "calibration_id": calibration_id},
    )
    return {
        "projector_id": projector_id,
        "calibration_id": calibration_id,
        "diagnostics": multi_projector_output_diagnostics(context),
    }
