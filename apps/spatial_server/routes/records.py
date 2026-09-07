from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from apps.spatial_server.context import ServerContext, get_context

router = APIRouter()


@router.get("/api/records/{category}")
async def list_phase4_records(context: Annotated[ServerContext, Depends(get_context)], category: str) -> list[dict[str, object]]:
    if category not in {"device_camera_selection", "device_projector_profile", "projection_layout", "projector_calibration_selection", "room_scan_snapshot", "room_snapshot", "room_surface_edit", "sop", "sop_approval", "workflow_state", "evidence", "audit"}:
        raise HTTPException(status_code=404, detail="Unknown record category")
    return [
        {
            "id": record.id,
            "record_id": record.record_id,
            "actor": record.actor,
            "created_at": record.created_at.isoformat(),
            "payload": json.loads(record.payload_json),
        }
        for record in context.phase4_repository.list_latest(category)
    ]


@router.get("/api/records/{category}/{record_id}")
async def get_phase4_record(context: Annotated[ServerContext, Depends(get_context)], category: str, record_id: str) -> dict[str, object]:
    if category not in {"device_camera_selection", "device_projector_profile", "projection_layout", "projector_calibration_selection", "room_scan_snapshot", "room_snapshot", "room_surface_edit", "sop", "sop_approval", "workflow_state", "evidence", "audit"}:
        raise HTTPException(status_code=404, detail="Unknown record category")
    payload_json = context.phase4_repository.latest(category, record_id)
    if payload_json is None:
        raise HTTPException(status_code=404, detail="Record was not found")
    return {"record_id": record_id, "payload": json.loads(payload_json)}
