from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from ai.models import SceneIntentRequest, SceneUnderstandingRequest
from apps.spatial_server.context import ServerContext, get_context

router = APIRouter()


@router.get("/api/scene")
async def scene_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {"goal": context.scene_intent.goal}


@router.post("/api/scene/intent")
async def set_scene_intent(context: Annotated[ServerContext, Depends(get_context)], request: SceneIntentRequest) -> dict[str, object]:
    return {"goal": context.scene_intent.set(request.goal)}


@router.delete("/api/scene/intent")
async def clear_scene_intent(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    context.scene_intent.clear()
    return {"goal": None}


@router.post("/api/scene/understand")
async def understand_scene(context: Annotated[ServerContext, Depends(get_context)], request: SceneUnderstandingRequest) -> dict[str, object]:
    goal = request.goal or context.scene_intent.goal
    response = context.scene_planner.understand(goal)
    if not request.use_gemini:
        return response.model_dump(mode="json")
    if context.gemini_scene is None:
        raise HTTPException(status_code=409, detail="Enable SPATIAL_GEMINI_SCENE_ENABLED before requesting Gemini scene understanding")
    frame = context.camera.get_rgb_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="Camera frame unavailable")
    try:
        visual_summary = await context.gemini_scene.describe_scene(frame, goal)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return response.model_copy(update={"summary": visual_summary, "source": context.gemini_scene.name}).model_dump(mode="json")
