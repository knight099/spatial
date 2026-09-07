"""The surface transport: a versioned scene pushed as diffs, never as frames.

The client renders what it is told and decides nothing: the only messages accepted
are `hello`, `ack`, and `resync`. Anything else closes the socket with 1008.

`ack` is instrumentation only. It echoes the `server_ms` of the frame it
acknowledges, so `client_ms - server_ms` is the exact transport time for that
frame. This assumes browser and server share a clock, which holds because the
projector browser runs on the desk host.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from typing import Annotated

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.pilot_runtime import pilot_sink
from apps.spatial_server.surface_hub import SurfaceConnection, snapshot_frame
from core.do.gateway import monotonic_s

logger = logging.getLogger(LOGGER_NAME)

router = APIRouter()

ALLOWED_CLIENT_MESSAGES = frozenset({"hello", "ack", "resync"})
INVALID_MESSAGE_CLOSE_CODE = 1008


def _optional_float(value: object) -> float | None:
    """None unless the client sent a real number. bool is not a measurement."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _as_int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def _record_ack(context: ServerContext, message: dict[str, object]) -> None:
    render_ms = _optional_float(message.get("render_ms"))
    if render_ms is not None:
        context.recorder.record("browser_update", render_ms)
    client_ms = _optional_float(message.get("client_ms"))
    server_ms = _optional_float(message.get("server_ms"))
    if client_ms is not None and server_ms is not None:
        transport_ms = max(0.0, client_ms - server_ms)
        context.recorder.record("ws_transport", transport_ms)
        if render_ms is not None:
            # The browser IS the projector here, so projector update time is the
            # whole server-to-pixels path: transport plus the render it triggered.
            context.recorder.record("projector_update", transport_ms + render_ms)


@router.get("/api/surface/snapshot")
async def surface_snapshot(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return snapshot_frame(context.scene_store.snapshot(), context.warp_matrix)


async def _handle_message(
    context: ServerContext, connection: SurfaceConnection, message: dict[str, object]
) -> None:
    kind = message.get("type")
    if kind == "hello":
        await context.surface_hub.send_state(connection, _as_int(message.get("version")))
    elif kind == "resync":
        await context.surface_hub.send_snapshot(connection)
    elif kind == "ack":
        _record_ack(context, message)
    else:  # pragma: no cover - the whitelist above admits nothing else
        raise AssertionError(f"unhandled surface message type: {kind!r}")


@router.websocket("/ws/surface")
async def surface_socket(context: Annotated[ServerContext, Depends(get_context)], websocket: WebSocket) -> None:
    await websocket.accept()
    hub = context.surface_hub
    # Read before `add`, so "the desk has a surface again" is asked of the state the drop left
    # behind: a second display connecting alongside a live one is not a reconnection.
    restored = hub.drops > 0 and hub.connections == 0
    connection = hub.add(websocket, lambda: context.warp_matrix)
    pilot = pilot_sink(context)
    if pilot is not None and restored:
        pilot.note_surface_restored(monotonic_s())
    # Store mutations reach this client through its own watcher, so the store
    # never learns that sockets exist.
    watcher = asyncio.create_task(hub.watch(connection))
    try:
        while True:
            try:
                message: object = await websocket.receive_json()
            except (json.JSONDecodeError, UnicodeDecodeError):
                logger.info("Rejecting malformed surface client frame")
                await websocket.close(code=INVALID_MESSAGE_CLOSE_CODE)
                return
            if not isinstance(message, dict) or message.get("type") not in ALLOWED_CLIENT_MESSAGES:
                logger.info("Rejecting unexpected surface client message")
                await websocket.close(code=INVALID_MESSAGE_CLOSE_CODE)
                return
            await _handle_message(context, connection, message)
    except WebSocketDisconnect:
        logger.info("Surface WebSocket client disconnected")
    finally:
        watcher.cancel()
        # Both of these happen *before* the watcher is awaited, because awaiting anything after
        # a disconnect can end this coroutine: the socket's own cancel scope is unwinding, and a
        # `CancelledError` out of that await used to skip the discard entirely — leaving the
        # closed socket in the hub until some later broadcast happened to fail on it.
        hub.discard(websocket)
        # Exactly once per connection, whether this handler noticed the end or the fan-out's
        # dead-socket guard discarded it first: one socket is one invocation of this function.
        if pilot is not None:
            pilot.note_surface_dropped(monotonic_s())
        with suppress(asyncio.CancelledError):
            await watcher
