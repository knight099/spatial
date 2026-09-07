from __future__ import annotations

import base64
from typing import Annotated

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.schemas import CameraExtrinsicsRequest
from apps.spatial_server.services.calibration import (
    calibration_status,
    fusion_calibration_readiness,
)
from apps.spatial_server.services.records import persist_phase4_record
from apps.spatial_server.services.streaming import camera_mjpeg_stream
from core.calibration.charuco import CharucoCameraCalibrator
from core.calibration.models import PlanarCalibrationRequest, SensorExtrinsics
from core.calibration.planar import PlanarCalibrationService

router = APIRouter()


@router.get("/api/calibration/planar/cameras")
async def camera_planar_calibration_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {
        "world_desk_id": context.fusion_world_projector.world_desk_id,
        "calibrations": {
            camera_id: calibration.model_dump(mode="json")
            for camera_id, calibration in sorted(context.camera_planar_calibrations.items())
        },
    }


@router.get("/api/calibration/extrinsics/cameras")
async def camera_extrinsics_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {
        "extrinsics": {
            camera_id: extrinsics.model_dump(mode="json")
            for camera_id, extrinsics in sorted(context.camera_extrinsics.items())
        }
    }


@router.put("/api/calibration/sensor-extrinsics/{sensor_id}")
async def save_sensor_extrinsics(context: Annotated[ServerContext, Depends(get_context)],
    sensor_id: str,
    extrinsics: SensorExtrinsics,
) -> dict[str, object]:
    if extrinsics.sensor_id != sensor_id:
        raise HTTPException(status_code=422, detail="Sensor extrinsics ID must match the URL")
    if extrinsics.world_frame != "WORLD":
        raise HTTPException(status_code=422, detail="Sensor extrinsics must target WORLD")
    context.sensor_extrinsics[sensor_id] = extrinsics
    context.sensor_extrinsics_repository.save(extrinsics)
    persist_phase4_record(
        context,
        "audit",
        "sensor_extrinsics_saved",
        {
            "sensor_id": sensor_id,
            "coordinate_frame": extrinsics.coordinate_frame,
            "registration_error_m": extrinsics.registration_error_m,
        },
    )
    return extrinsics.model_dump(mode="json")


@router.get("/api/calibration/extrinsics/sensors")
async def sensor_extrinsics_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {
        "extrinsics": {
            sensor_id: extrinsics.model_dump(mode="json")
            for sensor_id, extrinsics in sorted(context.sensor_extrinsics.items())
        }
    }


@router.get("/api/calibration/fusion/readiness")
async def fusion_readiness(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return fusion_calibration_readiness(context)


@router.get("/api/calibration/charuco/board")
async def charuco_board() -> Response:
    board = CharucoCameraCalibrator().render_board()
    ok, encoded = cv2.imencode(".png", board)
    if not ok:
        raise HTTPException(status_code=500, detail="Unable to render ChArUco board")
    return Response(content=encoded.tobytes(), media_type="image/png")


@router.get("/api/calibration/charuco/board.svg")
async def printable_charuco_board() -> Response:
    calibrator = CharucoCameraCalibrator()
    board = calibrator.render_board(1200, 1680, margin_px=0)
    ok, encoded = cv2.imencode(".png", board)
    if not ok:
        raise HTTPException(status_code=500, detail="Unable to render printable ChArUco board")
    width_mm = calibrator.config.squares_x * calibrator.config.square_length_m * 1000
    height_mm = calibrator.config.squares_y * calibrator.config.square_length_m * 1000
    image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" '
        f'viewBox="0 0 {width_mm} {height_mm}">'
        f'<image width="{width_mm}" height="{height_mm}" href="data:image/png;base64,{image_data}"/>'
        "</svg>"
    )
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Content-Disposition": 'inline; filename="charuco-board-40mm.svg"'},
    )


@router.get("/api/calibration/charuco/preview")
async def charuco_preview(context: Annotated[ServerContext, Depends(get_context)]) -> Response:
    frame = context.camera.get_rgb_frame()
    if frame is None:
        return Response(status_code=503, content=b"camera frame unavailable")
    calibrator = context.charuco_calibrator or CharucoCameraCalibrator()
    annotated, _ = calibrator.annotate(frame)
    ok, encoded = cv2.imencode(".jpg", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Unable to encode ChArUco preview")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@router.get("/api/calibration/charuco/stream")
async def charuco_stream(context: Annotated[ServerContext, Depends(get_context)],
    max_frames: int | None = Query(default=None, ge=1, le=300),
) -> StreamingResponse:
    return StreamingResponse(
        camera_mjpeg_stream(context, show_charuco=True, max_frames=max_frames),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/calibration/projector/target.svg")
async def projector_calibration_target(
    width: int = Query(default=1920, ge=320, le=7680),
    height: int = Query(default=1080, ge=240, le=4320),
) -> Response:
    margin = max(24, round(min(width, height) * 0.06))
    points = [
        (margin, margin),
        (width - margin, margin),
        (width - margin, height - margin),
        (margin, height - margin),
        (width // 2, height // 2),
    ]
    targets = "".join(
        (
            f'<g transform="translate({point_x} {point_y})">'
            '<circle r="18" fill="none" stroke="#8ef0bc" stroke-width="4"/>'
            '<path d="M-34 0H34M0-34V34" stroke="#8ef0bc" stroke-width="4"/>'
            f'<text x="26" y="-26" fill="#edf6f1" font-size="28">({point_x}, {point_y})</text>'
            "</g>"
        )
        for point_x, point_y in points
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="#101313"/>'
        f'<text x="{margin}" y="{height - margin}" fill="#a7bcaf" font-size="24">'
        "Record matching desk coordinates and the labeled projector pixels"
        "</text>"
        f"{targets}</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@router.get("/api/calibration/charuco/session")
async def charuco_session(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return calibration_status(context)


@router.post("/api/calibration/charuco/session")
async def start_charuco_session(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    context.charuco_calibrator = CharucoCameraCalibrator()
    context.latest_intrinsics = None
    context.latest_planar_calibration = None
    context.camera_planar_calibrations.pop(context.camera.id, None)
    context.fusion_world_projector.world_desk_id = None
    context.planar_interaction.reset()
    context.planar_surface.reset()
    context.scene_agent.clear()
    context.sop_workflow.clear()
    context.interaction_validation.reset()
    return calibration_status(context)


@router.post("/api/calibration/charuco/session/capture")
async def capture_charuco_frame(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    if context.charuco_calibrator is None:
        raise HTTPException(status_code=409, detail="Start a ChArUco calibration session first")
    frame = context.camera.get_rgb_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="Camera frame unavailable")
    try:
        observation = context.charuco_calibrator.add_frame(frame)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**calibration_status(context), "last_corner_count": observation.corner_count}


@router.post("/api/calibration/charuco/session/finalize")
async def finalize_charuco_session(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    if context.charuco_calibrator is None:
        raise HTTPException(status_code=409, detail="Start a ChArUco calibration session first")
    image_size = context.camera.get_resolution()
    try:
        context.latest_intrinsics = context.charuco_calibrator.estimate_intrinsics(context.camera.id, image_size)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    context.intrinsics_repository.save(context.latest_intrinsics)
    return calibration_status(context)


@router.post("/api/calibration/extrinsics/charuco")
async def estimate_charuco_extrinsics(context: Annotated[ServerContext, Depends(get_context)], request: CameraExtrinsicsRequest) -> dict[str, object]:
    target_camera = next((item for item in context.cameras if item.id == request.camera_id), None)
    if target_camera is None:
        raise HTTPException(status_code=404, detail="Camera is not configured")
    if context.camera_extrinsics and request.world_frame not in {item.world_frame for item in context.camera_extrinsics.values()}:
        raise HTTPException(status_code=422, detail="All fusion cameras must use the same extrinsic world frame")
    intrinsics = context.latest_intrinsics if request.camera_id == context.camera.id and context.latest_intrinsics is not None else context.intrinsics_repository.load_optional(request.camera_id)
    if intrinsics is None:
        raise HTTPException(status_code=409, detail="Save camera intrinsics before estimating extrinsics")
    frame = target_camera.get_rgb_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="Camera frame unavailable")
    try:
        extrinsics = CharucoCameraCalibrator().estimate_extrinsics(
            request.camera_id,
            frame,
            intrinsics,
            request.world_frame,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    context.camera_extrinsics[request.camera_id] = extrinsics
    context.extrinsics_repository.save(extrinsics)
    return extrinsics.model_dump(mode="json")


@router.post("/api/calibration/planar")
async def create_planar_calibration(context: Annotated[ServerContext, Depends(get_context)], request: PlanarCalibrationRequest) -> dict[str, object]:
    camera_id = request.camera_id or context.camera.id
    target_camera = next((item for item in context.cameras if item.id == camera_id), None)
    if target_camera is None:
        raise HTTPException(status_code=404, detail="Camera is not configured")
    if context.fusion_world_projector.world_desk_id is not None and request.desk_id != context.fusion_world_projector.world_desk_id:
        raise HTTPException(status_code=422, detail="All fusion cameras must use the same desk ID")
    intrinsics = (context.latest_intrinsics or context.intrinsics_repository.load_optional(context.camera.id)) if camera_id == context.camera.id else context.intrinsics_repository.load_optional(camera_id)
    if intrinsics is None:
        raise HTTPException(status_code=409, detail="Save camera intrinsics before creating planar calibration")
    try:
        calibration = PlanarCalibrationService().create(
            calibration_id=request.calibration_id,
            camera_id=camera_id,
            desk_id=request.desk_id,
            projector_id=request.projector_id,
            camera_points=request.camera_points,
            desk_points=request.desk_points,
            projector_points=request.projector_points,
            intrinsics=intrinsics,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    context.camera_planar_calibrations[camera_id] = calibration
    context.planar_calibration_repository.save(calibration)
    if camera_id == context.camera.id:
        context.latest_planar_calibration = calibration
        context.fusion_world_projector.world_desk_id = calibration.desk_id
        context.planar_interaction.reset()
        context.planar_surface.reset()
        context.scene_agent.clear()
        context.sop_workflow.clear()
        context.interaction_validation.reset()
    return calibration.model_dump(mode="json")


@router.get("/api/calibration/planar/{calibration_id}")
async def get_planar_calibration(context: Annotated[ServerContext, Depends(get_context)], calibration_id: str) -> dict[str, object]:
    try:
        calibration = context.planar_calibration_repository.load(calibration_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Planar calibration not found") from error
    context.camera_planar_calibrations[calibration.camera_id] = calibration
    if calibration.camera_id == context.camera.id:
        context.latest_planar_calibration = calibration
        context.fusion_world_projector.world_desk_id = calibration.desk_id
    return calibration.model_dump(mode="json")
