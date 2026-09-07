from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext, get_context

logger = logging.getLogger(LOGGER_NAME)


router = APIRouter()


@router.websocket("/ws/events")
async def events_socket(context: Annotated[ServerContext, Depends(get_context)], websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        async for event in context.events.subscribe():
            await websocket.send_json(event.model_dump(mode="json"))
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
