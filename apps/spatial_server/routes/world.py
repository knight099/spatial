from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context

router = APIRouter()


@router.get("/api/world")
async def get_world(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.world.snapshot()
