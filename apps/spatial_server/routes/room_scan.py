from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.schemas import PlanePatchPromotionRequest
from apps.spatial_server.services.records import persist_phase4_record
from core.room.point_cloud_export import RoomPointCloudExporter
from core.room.scan_session import RoomScanSnapshot

router = APIRouter()


@router.post("/api/room/scan/{scan_id}/start")
async def start_room_scan(context: Annotated[ServerContext, Depends(get_context)], scan_id: str) -> dict[str, object]:
    try:
        diagnostics = context.world.start_room_scan(scan_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(context, "audit", "room_scan_started", {"scan_id": diagnostics.scan_id})
    return diagnostics.model_dump(mode="json")


@router.post("/api/room/scan/capture")
async def capture_room_scan(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    try:
        diagnostics = context.world.capture_room_scan()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_scan_captured",
        {
            "scan_id": diagnostics.scan_id,
            "captured_frame_count": diagnostics.captured_frame_count,
            "total_point_count": diagnostics.total_point_count,
        },
    )
    return diagnostics.model_dump(mode="json")


@router.get("/api/room/scan")
async def room_scan_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_diagnostics().model_dump(mode="json")


@router.get("/api/room/scan/coverage")
async def room_scan_coverage(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_coverage().model_dump(mode="json")


@router.get("/api/room/scan/evidence")
async def room_scan_reconstruction_evidence(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_reconstruction_evidence().model_dump(mode="json")


@router.post("/api/room/scan/save")
async def save_room_scan_snapshot(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    try:
        snapshot = context.world.save_room_scan()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(context, "room_scan_snapshot", snapshot.scan_id, snapshot)
    persist_phase4_record(
        context,
        "audit",
        "room_scan_saved",
        {"scan_id": snapshot.scan_id, "captured_frame_count": len(snapshot.frames)},
    )
    return context.world.room_scan_diagnostics().model_dump(mode="json")


@router.post("/api/room/scan/{scan_id}/restore")
async def restore_room_scan_snapshot(context: Annotated[ServerContext, Depends(get_context)], scan_id: str) -> dict[str, object]:
    payload_json = context.phase4_repository.latest("room_scan_snapshot", scan_id)
    if payload_json is None:
        raise HTTPException(status_code=404, detail="Saved room scan snapshot was not found")
    try:
        snapshot = RoomScanSnapshot.model_validate_json(payload_json)
        diagnostics = context.world.restore_room_scan(snapshot)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Saved room scan snapshot is invalid: {error}") from error
    persist_phase4_record(
        context,
        "audit",
        "room_scan_restored",
        {"scan_id": diagnostics.scan_id, "captured_frame_count": diagnostics.captured_frame_count},
    )
    return diagnostics.model_dump(mode="json")


@router.get("/api/room/scan/snapshots")
async def room_scan_snapshots(context: Annotated[ServerContext, Depends(get_context)]) -> list[dict[str, object]]:
    return [
        {
            "id": record.id,
            "scan_id": record.record_id,
            "created_at": record.created_at.isoformat(),
            "scan": RoomScanSnapshot.model_validate_json(record.payload_json).model_dump(mode="json"),
        }
        for record in context.phase4_repository.list_latest("room_scan_snapshot")
    ]


@router.get("/api/room/scan/fused")
async def fused_room_scan(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.fused_room_scan().model_dump(mode="json", exclude={"points"})


@router.get("/api/room/scan/fused.ply")
async def fused_room_scan_ply(context: Annotated[ServerContext, Depends(get_context)]) -> Response:
    try:
        payload = RoomPointCloudExporter().to_ply(context.world.fused_room_scan())
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return Response(
        content=payload,
        media_type="application/x-ply",
        headers={"Content-Disposition": 'attachment; filename="spatial-room-scan.ply"'},
    )


@router.get("/api/room/scan/planes")
async def room_scan_dominant_plane(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_dominant_plane().model_dump(mode="json")


@router.get("/api/room/scan/plane-patch")
async def room_scan_dominant_plane_patch(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_dominant_plane_patch().model_dump(mode="json")


@router.get("/api/room/scan/plane-segments")
async def room_scan_plane_segments(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_plane_segments().model_dump(mode="json")


@router.get("/api/room/scan/plane-segments/semantic-review")
async def room_scan_plane_semantic_review(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_plane_semantic_review().model_dump(mode="json")


@router.get("/api/room/scan/plane-patch/readiness")
async def room_scan_plane_patch_promotion_readiness(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_plane_patch_promotion_readiness().model_dump(mode="json")


@router.get("/api/room/scan/plane-patch/semantic-hint")
async def room_scan_plane_patch_semantic_hint(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_plane_patch_semantic_hint().model_dump(mode="json")


@router.post("/api/room/scan/plane-patch/promote")
async def promote_room_scan_plane_patch(context: Annotated[ServerContext, Depends(get_context)], request: PlanePatchPromotionRequest) -> dict[str, object]:
    if not request.approved:
        raise HTTPException(status_code=409, detail="Explicit operator approval is required")
    try:
        surface = context.world.promote_room_scan_plane_patch(request.surface_id, request.surface_type)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(context, "room_surface_edit", surface.id, surface)
    persist_phase4_record(
        context,
        "audit",
        "room_scan_plane_patch_promoted",
        {"surface_id": surface.id, "surface_type": surface.type},
    )
    return surface.model_dump(mode="json")


@router.post("/api/room/scan/plane-segments/{segment_index}/promote")
async def promote_room_scan_plane_segment(context: Annotated[ServerContext, Depends(get_context)],
    segment_index: int,
    request: PlanePatchPromotionRequest,
) -> dict[str, object]:
    if not request.approved:
        raise HTTPException(status_code=409, detail="Explicit operator approval is required")
    try:
        surface = context.world.promote_room_scan_plane_segment(
            segment_index,
            request.surface_id,
            request.surface_type,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(context, "room_surface_edit", surface.id, surface)
    persist_phase4_record(
        context,
        "audit",
        "room_scan_plane_segment_promoted",
        {
            "segment_index": segment_index,
            "surface_id": surface.id,
            "surface_type": surface.type,
        },
    )
    return surface.model_dump(mode="json")
