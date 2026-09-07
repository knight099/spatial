from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from ai.models import SpatialAIRequest
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.schemas import VisionScanRequest
from apps.spatial_server.services.measurement import measure_object

router = APIRouter()


@router.get("/api/measure/{object_id}")
async def measure_world_object(context: Annotated[ServerContext, Depends(get_context)], object_id: str) -> dict[str, object]:
    try:
        return measure_object(context, object_id)
    except ValueError as error:
        status_code = 404 if str(error) == "Object was not found" else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error


@router.post("/api/ai/query")
async def ai_query(context: Annotated[ServerContext, Depends(get_context)], request: SpatialAIRequest) -> dict[str, object]:
    return (await context.spatial_assistant.respond(request)).model_dump(mode="json")


@router.post("/api/vision/scan")
async def vision_scan(context: Annotated[ServerContext, Depends(get_context)], request: VisionScanRequest) -> dict[str, object]:
    frame = context.camera.get_rgb_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="Camera frame unavailable")
    response: dict[str, object] = {"qr_codes": context.qr_scanner.scan(frame), "text": None, "ocr_provider": None}
    if request.ocr:
        if context.gemini_ocr is None:
            raise HTTPException(status_code=409, detail="Enable SPATIAL_GEMINI_OCR_ENABLED before requesting Gemini OCR")
        try:
            response["text"] = await context.gemini_ocr.extract_text(frame)
            response["ocr_provider"] = context.gemini_ocr.name
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return response
