"""MJPEG camera streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import cv2

from apps.spatial_server.context import ServerContext
from core.calibration.charuco import CharucoCameraCalibrator
from core.config import settings


async def camera_mjpeg_stream(
    context: ServerContext,
    *,
    show_charuco: bool,
    max_frames: int | None,
) -> AsyncIterator[bytes]:
    """Yield the latest camera image as a bounded-rate MJPEG stream."""

    calibrator = (context.charuco_calibrator or CharucoCameraCalibrator()) if show_charuco else None
    frame_interval_s = 1 / settings.camera_stream_fps
    emitted_frames = 0
    while max_frames is None or emitted_frames < max_frames:
        frame = context.camera.get_rgb_frame()
        if frame is not None:
            if calibrator is not None:
                frame, _ = calibrator.annotate(frame)
            ok, encoded = cv2.imencode(".jpg", frame)
            if ok:
                payload = encoded.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                    + payload
                    + b"\r\n"
                )
                emitted_frames += 1
        await asyncio.sleep(frame_interval_s)
