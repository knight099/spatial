from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context
from core.config import settings

router = APIRouter()


@router.get("/health")
@router.get("/api/health")
async def health(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {"status": "ok", "simulation": settings.simulation, "sensors": list(context.world.sensors), "projectors": list(context.world.projectors)}
