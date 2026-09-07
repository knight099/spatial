from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.services.records import persist_phase4_record
from core.room.mesh import RoomMeshExporter
from core.room.models import RoomModel
from core.world.models import Surface

router = APIRouter()


@router.get("/api/room")
async def room_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object] | None:
    return None if context.world.room is None else context.world.room.model_dump(mode="json")


@router.post("/api/room/rebuild")
async def rebuild_room(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.rebuild_room().model_dump(mode="json")


@router.post("/api/room/save")
async def save_room_snapshot(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    if context.world.room is None:
        raise HTTPException(status_code=409, detail="Build a room model before saving it")
    persist_phase4_record(context, "room_snapshot", context.world.room.id, context.world.room)
    persist_phase4_record(context, "audit", "room_saved", {"room_id": context.world.room.id})
    return context.world.room.model_dump(mode="json")


@router.post("/api/room/{room_id}/restore")
async def restore_room_snapshot(context: Annotated[ServerContext, Depends(get_context)], room_id: str) -> dict[str, object]:
    payload_json = context.phase4_repository.latest("room_snapshot", room_id)
    if payload_json is None:
        raise HTTPException(status_code=404, detail="Saved room snapshot was not found")
    try:
        room = RoomModel.model_validate_json(payload_json)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Saved room snapshot is invalid: {error}") from error
    restored = context.world.restore_room(room)
    persist_phase4_record(context, "audit", "room_restored", {"room_id": restored.id})
    return restored.model_dump(mode="json")


@router.post("/api/room/snapshots/{snapshot_id}/restore")
async def restore_room_snapshot_version(context: Annotated[ServerContext, Depends(get_context)], snapshot_id: int) -> dict[str, object]:
    record = context.phase4_repository.get_by_id("room_snapshot", snapshot_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Saved room snapshot version was not found")
    try:
        room = RoomModel.model_validate_json(record.payload_json)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Saved room snapshot is invalid: {error}") from error
    restored = context.world.restore_room(room)
    persist_phase4_record(
        context,
        "audit",
        "room_snapshot_version_restored",
        {"room_id": restored.id, "snapshot_id": record.id},
    )
    return restored.model_dump(mode="json")


@router.get("/api/room/snapshots")
async def room_snapshots(context: Annotated[ServerContext, Depends(get_context)]) -> list[dict[str, object]]:
    return [
        {
            "id": record.id,
            "room_id": record.record_id,
            "created_at": record.created_at.isoformat(),
            "room": RoomModel.model_validate_json(record.payload_json).model_dump(mode="json"),
        }
        for record in context.phase4_repository.list_latest("room_snapshot")
    ]


@router.put("/api/room/surfaces/{surface_id}")
async def upsert_room_surface(context: Annotated[ServerContext, Depends(get_context)], surface_id: str, surface: Surface) -> dict[str, object]:
    if surface.id != surface_id:
        raise HTTPException(status_code=422, detail="Surface ID must match the URL")
    saved = context.world.upsert_room_surface(surface)
    persist_phase4_record(context, "room_surface_edit", saved.id, saved)
    persist_phase4_record(context, "audit", "room_surface_updated", {"surface_id": saved.id})
    return saved.model_dump(mode="json")


@router.delete("/api/room/surfaces/{surface_id}")
async def remove_room_surface(context: Annotated[ServerContext, Depends(get_context)], surface_id: str) -> dict[str, object]:
    removed = context.world.remove_room_surface(surface_id)
    if removed is None:
        raise HTTPException(status_code=404, detail="Room surface was not found")
    persist_phase4_record(context, "room_surface_edit", surface_id, {"surface_id": surface_id, "deleted": True})
    persist_phase4_record(context, "audit", "room_surface_removed", {"surface_id": surface_id})
    return removed.model_dump(mode="json")


@router.get("/api/room/diagnostics")
async def room_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_diagnostics().model_dump(mode="json")


@router.get("/api/room/objects")
async def room_object_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_object_diagnostics().model_dump(mode="json")


@router.get("/api/room/occupancy")
async def room_occupancy(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_occupancy().model_dump(mode="json")


@router.get("/api/room/mesh")
async def room_mesh(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_mesh().model_dump(mode="json")


@router.get("/api/room/mesh.obj")
async def room_mesh_obj(context: Annotated[ServerContext, Depends(get_context)]) -> Response:
    try:
        payload = RoomMeshExporter().to_obj(context.world.room_mesh())
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return Response(
        content=payload,
        media_type="text/plain",
        headers={"Content-Disposition": 'attachment; filename="spatial-room-known-surfaces.obj"'},
    )


@router.get("/api/room/safety-zones")
async def room_safety_zones(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_safety_zones().model_dump(mode="json")


@router.get("/api/room/semantic-validation")
async def room_semantic_validation(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_semantic_validation().model_dump(mode="json")
