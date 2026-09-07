from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.schemas import PlanePatchPromotionRequest
from apps.spatial_server.services.records import persist_phase4_record
from core.room.depth_projection import DepthFrame, DepthFrameProjector
from core.room.point_cloud import RoomPointCloudFrame
from core.room.point_cloud_export import RoomPointCloudExporter
from core.room.stereo_projection import StereoDisparityFrame, StereoDisparityProjector

router = APIRouter()


@router.get("/api/room/depth-ingestion")
async def room_depth_ingestion_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.depth_observation_ingestor.diagnostics().model_dump(mode="json")


@router.get("/api/room/point-cloud-ingestion")
async def room_point_cloud_ingestion_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.point_cloud_observation_ingestor.diagnostics().model_dump(mode="json")


@router.put("/api/room/depth-frames/{sensor_id}/register")
async def register_room_depth_frame(context: Annotated[ServerContext, Depends(get_context)],
    sensor_id: str,
    depth_frame: DepthFrame,
) -> dict[str, object]:
    if depth_frame.sensor_id != sensor_id:
        raise HTTPException(status_code=422, detail="Depth-frame sensor ID must match the URL")
    intrinsics = (
        context.latest_intrinsics
        if sensor_id == context.camera.id and context.latest_intrinsics is not None
        else context.intrinsics_repository.load_optional(sensor_id)
    )
    extrinsics = context.camera_extrinsics.get(sensor_id) or context.extrinsics_repository.load_optional(sensor_id)
    if intrinsics is None or extrinsics is None:
        raise HTTPException(
            status_code=409,
            detail="Save camera intrinsics and WORLD extrinsics before registering depth",
        )
    if extrinsics.world_frame != "WORLD":
        raise HTTPException(
            status_code=409,
            detail="Depth registration requires camera extrinsics targeting WORLD",
        )
    try:
        projection = DepthFrameProjector().project_with_diagnostics(
            depth_frame,
            intrinsics,
            extrinsics.camera_to_world(),
        )
        stored = context.world.ingest_room_point_cloud(projection.point_cloud)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_depth_frame_registered",
        {
            "sensor_id": stored.sensor_id,
            "frame_id": stored.frame_id,
            "point_count": len(stored.points),
            "depth_projection": projection.diagnostics.model_dump(mode="json"),
        },
    )
    return {
        "sensor_id": stored.sensor_id,
        "frame_id": stored.frame_id,
        "point_count": len(stored.points),
        "coordinate_frame": stored.coordinate_frame,
        "depth_projection": projection.diagnostics.model_dump(mode="json"),
    }


@router.put("/api/room/stereo-disparity/{left_sensor_id}/register")
async def register_room_stereo_disparity(context: Annotated[ServerContext, Depends(get_context)],
    left_sensor_id: str,
    disparity_frame: StereoDisparityFrame,
) -> dict[str, object]:
    if disparity_frame.left_sensor_id != left_sensor_id:
        raise HTTPException(status_code=422, detail="Stereo disparity left sensor ID must match the URL")
    left_intrinsics = (
        context.latest_intrinsics
        if left_sensor_id == context.camera.id and context.latest_intrinsics is not None
        else context.intrinsics_repository.load_optional(left_sensor_id)
    )
    right_intrinsics = (
        context.latest_intrinsics
        if disparity_frame.right_sensor_id == context.camera.id and context.latest_intrinsics is not None
        else context.intrinsics_repository.load_optional(disparity_frame.right_sensor_id)
    )
    left_extrinsics = context.camera_extrinsics.get(left_sensor_id) or context.extrinsics_repository.load_optional(left_sensor_id)
    right_extrinsics = context.camera_extrinsics.get(disparity_frame.right_sensor_id) or context.extrinsics_repository.load_optional(
        disparity_frame.right_sensor_id
    )
    if left_intrinsics is None or right_intrinsics is None or left_extrinsics is None or right_extrinsics is None:
        raise HTTPException(
            status_code=409,
            detail="Save rectified intrinsics and WORLD extrinsics for both stereo cameras before registering disparity",
        )
    if left_extrinsics.world_frame != "WORLD" or right_extrinsics.world_frame != "WORLD":
        raise HTTPException(
            status_code=409,
            detail="Stereo registration requires both camera extrinsics to target WORLD",
        )
    try:
        projection = StereoDisparityProjector().project_with_diagnostics(
            disparity_frame,
            left_intrinsics,
            right_intrinsics,
            left_extrinsics.camera_to_world(),
            right_extrinsics.camera_to_world(),
        )
        stored = context.world.ingest_room_point_cloud(projection.point_cloud)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_stereo_disparity_registered",
        {
            "left_sensor_id": disparity_frame.left_sensor_id,
            "right_sensor_id": disparity_frame.right_sensor_id,
            "frame_id": stored.frame_id,
            "point_count": len(stored.points),
            "stereo_projection": projection.diagnostics.model_dump(mode="json"),
        },
    )
    return {
        "sensor_id": stored.sensor_id,
        "frame_id": stored.frame_id,
        "point_count": len(stored.points),
        "coordinate_frame": stored.coordinate_frame,
        "stereo_projection": projection.diagnostics.model_dump(mode="json"),
    }


@router.put("/api/room/point-clouds/{sensor_id}")
async def ingest_room_point_cloud(context: Annotated[ServerContext, Depends(get_context)],
    sensor_id: str,
    point_cloud: RoomPointCloudFrame,
) -> dict[str, object]:
    if point_cloud.sensor_id != sensor_id:
        raise HTTPException(status_code=422, detail="Point-cloud sensor ID must match the URL")
    try:
        stored = context.world.ingest_room_point_cloud(point_cloud)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_point_cloud_ingested",
        {
            "sensor_id": stored.sensor_id,
            "frame_id": stored.frame_id,
            "point_count": len(stored.points),
        },
    )
    return {
        "sensor_id": stored.sensor_id,
        "frame_id": stored.frame_id,
        "point_count": len(stored.points),
    }


@router.put("/api/room/point-clouds/{sensor_id}/register")
async def register_room_point_cloud(context: Annotated[ServerContext, Depends(get_context)],
    sensor_id: str,
    point_cloud: RoomPointCloudFrame,
) -> dict[str, object]:
    if point_cloud.sensor_id != sensor_id:
        raise HTTPException(status_code=422, detail="Point-cloud sensor ID must match the URL")
    extrinsics = context.camera_extrinsics.get(sensor_id)
    if extrinsics is None:
        raise HTTPException(status_code=409, detail="Save camera extrinsics before registering this point cloud")
    try:
        stored = context.world.register_room_point_cloud(point_cloud, extrinsics.camera_to_world())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_point_cloud_registered",
        {
            "sensor_id": stored.sensor_id,
            "frame_id": stored.frame_id,
            "point_count": len(stored.points),
            "source_coordinate_frame": stored.source_coordinate_frame,
        },
    )
    return {
        "sensor_id": stored.sensor_id,
        "frame_id": stored.frame_id,
        "point_count": len(stored.points),
        "coordinate_frame": stored.coordinate_frame,
    }


@router.put("/api/room/lidar-point-clouds/{sensor_id}/register")
async def register_room_lidar_point_cloud(context: Annotated[ServerContext, Depends(get_context)],
    sensor_id: str,
    point_cloud: RoomPointCloudFrame,
) -> dict[str, object]:
    if point_cloud.sensor_id != sensor_id:
        raise HTTPException(status_code=422, detail="Point-cloud sensor ID must match the URL")
    expected_coordinate_frame = f"LIDAR:{sensor_id}"
    if point_cloud.coordinate_frame != expected_coordinate_frame:
        raise HTTPException(
            status_code=422,
            detail=f"LiDAR point cloud must use the native {expected_coordinate_frame} coordinate frame",
        )
    extrinsics = context.sensor_extrinsics.get(sensor_id) or context.sensor_extrinsics_repository.load_optional(sensor_id)
    if extrinsics is None:
        raise HTTPException(status_code=409, detail="Save LiDAR WORLD extrinsics before registering this point cloud")
    if extrinsics.world_frame != "WORLD":
        raise HTTPException(status_code=409, detail="LiDAR registration requires extrinsics targeting WORLD")
    if extrinsics.coordinate_frame != point_cloud.coordinate_frame:
        raise HTTPException(status_code=422, detail="LiDAR point-cloud frame does not match saved sensor extrinsics")
    try:
        stored = context.world.register_room_point_cloud(point_cloud, extrinsics.sensor_to_world())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    persist_phase4_record(
        context,
        "audit",
        "room_lidar_point_cloud_registered",
        {
            "sensor_id": stored.sensor_id,
            "frame_id": stored.frame_id,
            "point_count": len(stored.points),
            "source_coordinate_frame": stored.source_coordinate_frame,
            "registration_error_m": extrinsics.registration_error_m,
        },
    )
    return {
        "sensor_id": stored.sensor_id,
        "frame_id": stored.frame_id,
        "point_count": len(stored.points),
        "coordinate_frame": stored.coordinate_frame,
        "source_coordinate_frame": stored.source_coordinate_frame,
        "registration_error_m": extrinsics.registration_error_m,
    }


@router.get("/api/room/point-clouds")
async def room_point_cloud_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_point_cloud_diagnostics().model_dump(mode="json")


@router.get("/api/room/point-clouds/fused")
async def fused_room_point_cloud(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.fused_room_point_cloud().model_dump(mode="json", exclude={"points"})


@router.get("/api/room/point-clouds/fused.ply")
async def fused_room_point_cloud_ply(context: Annotated[ServerContext, Depends(get_context)]) -> Response:
    try:
        payload = RoomPointCloudExporter().to_ply(context.world.fused_room_point_cloud())
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return Response(
        content=payload,
        media_type="application/x-ply",
        headers={"Content-Disposition": 'attachment; filename="spatial-room-live.ply"'},
    )


@router.get("/api/room/point-clouds/planes")
async def room_dominant_plane(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_dominant_plane().model_dump(mode="json")


@router.get("/api/room/point-clouds/plane-patch")
async def room_dominant_plane_patch(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_dominant_plane_patch().model_dump(mode="json")


@router.get("/api/room/point-clouds/plane-segments")
async def room_plane_segments(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_plane_segments().model_dump(mode="json")


@router.get("/api/room/point-clouds/plane-segments/semantic-review")
async def room_plane_semantic_review(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_plane_semantic_review().model_dump(mode="json")


@router.get("/api/room/point-clouds/readiness")
async def room_scan_readiness(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_scan_readiness().model_dump(mode="json")


@router.get("/api/room/point-clouds/plane-patch/readiness")
async def room_plane_patch_promotion_readiness(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_plane_patch_promotion_readiness().model_dump(mode="json")


@router.get("/api/room/point-clouds/plane-patch/semantic-hint")
async def room_plane_patch_semantic_hint(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.room_plane_patch_semantic_hint().model_dump(mode="json")


@router.post("/api/room/point-clouds/plane-patch/promote")
async def promote_room_plane_patch(context: Annotated[ServerContext, Depends(get_context)], request: PlanePatchPromotionRequest) -> dict[str, object]:
    if not request.approved:
        raise HTTPException(status_code=409, detail="Explicit operator approval is required")
    try:
        surface = context.world.promote_room_plane_patch(request.surface_id, request.surface_type)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(context, "room_surface_edit", surface.id, surface)
    persist_phase4_record(
        context,
        "audit",
        "room_plane_patch_promoted",
        {"surface_id": surface.id, "surface_type": surface.type},
    )
    return surface.model_dump(mode="json")


@router.post("/api/room/point-clouds/plane-segments/{segment_index}/promote")
async def promote_room_plane_segment(context: Annotated[ServerContext, Depends(get_context)],
    segment_index: int,
    request: PlanePatchPromotionRequest,
) -> dict[str, object]:
    if not request.approved:
        raise HTTPException(status_code=409, detail="Explicit operator approval is required")
    try:
        surface = context.world.promote_room_plane_segment(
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
        "room_plane_segment_promoted",
        {
            "segment_index": segment_index,
            "surface_id": surface.id,
            "surface_type": surface.type,
        },
    )
    return surface.model_dump(mode="json")
