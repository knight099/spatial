from __future__ import annotations

from typing import Annotated

import cv2
from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import StreamingResponse

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.services.streaming import camera_mjpeg_stream

router = APIRouter()


@router.get("/api/camera/frame")
async def camera_frame(context: Annotated[ServerContext, Depends(get_context)]) -> Response:
    frame = context.camera.get_rgb_frame()
    if frame is None:
        return Response(status_code=503, content=b"camera frame unavailable")
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return Response(status_code=500, content=b"camera frame encoding failed")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@router.get("/api/camera/stream")
async def camera_stream(context: Annotated[ServerContext, Depends(get_context)],
    max_frames: int | None = Query(default=None, ge=1, le=300),
) -> StreamingResponse:
    return StreamingResponse(
        camera_mjpeg_stream(context, show_charuco=False, max_frames=max_frames),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
