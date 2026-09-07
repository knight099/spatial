"""Fan-out of versioned scene state to connected surface clients.

The server is authoritative. A client holds a mirror identified by a version
number; the hub sends it either a full snapshot or the ops that carry it forward,
never a frame. Each connection tracks its own `sent_version`, and every send path
— the per-connection watcher and `broadcast()` — goes through
`_flush_connection()` under that connection's lock, so two paths racing on one
socket can neither double-send nor skip a version.

The warp is per-connection state, not per-frame payload: a snapshot always carries
it, and an `update` carries a `warp` key only when it differs from the one that
socket last received. A client that has been sent no warp yet gets it on its first
update. So a recalibration reaches an already-connected projector on the next frame
without adding 16 floats to every diff.

That has a second consequence, which cost a stage to notice: a warp change is itself a
reason to send a frame. `_flush_connection` used to send only when the store had ops, so
recalibrating a *still* desk delivered nothing until the scene next happened to change.
An ops-empty `update` carrying only the warp is therefore a legitimate frame — and the
client must apply zero ops at an unchanged version without resyncing, which
`src/surface/scene.ts` does.

Timestamps come from one `now_ms()` helper, which returns wall clock milliseconds
so the browser can compare it against `Date.now()`. An ack echoes the `server_ms`
of the frame it acknowledges, so transport time is `client_ms - server_ms`: exact,
per-frame and stateless. That subtraction assumes browser and server share a wall
clock, which holds because the projector browser runs on the desk host.

This module is a leaf: it imports `core.surface`, starlette's socket types and the
package's logger name, and nothing else from `apps.spatial_server`. `ServerContext`
holds a hub, so a hub may not know about the context.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol

from starlette.websockets import WebSocketDisconnect

from apps.spatial_server import LOGGER_NAME
from core.surface import SceneSnapshot, SceneStore, SceneUpdate

logger = logging.getLogger(LOGGER_NAME)

# The scene lives in this process, so the watcher reads an integer, not a frame
# over HTTP. This poll is not the 100 ms JPEG poll Stage 0 removes.
SURFACE_POLL_MS = 5.0

WarpSource = Callable[[], tuple[float, ...] | None]


def now_ms() -> float:
    """Wall clock, not monotonic: the browser compares this against `Date.now()`.

    `time.monotonic()` has a per-process epoch the browser cannot see, so a
    monotonic `server_ms` makes the ack's `client_ms - server_ms` meaningless.
    Wall clock can step under NTP; the ack path clamps at zero.
    """
    return time.time() * 1000.0


class SurfaceSocket(Protocol):
    """The part of `WebSocket` the hub uses; lets tests supply a recording socket."""

    async def send_json(self, data: dict[str, object]) -> None: ...


@dataclass
class SurfaceConnection:
    """One client's mirror state."""

    websocket: SurfaceSocket
    warp_source: WarpSource
    sent_version: int = 0
    # The warp last sent on this socket, tracked beside sent_version for the same
    # reason: a recalibration must reach a client that is already connected, and it
    # used to ride on snapshot frames only. `warp_sent` distinguishes "we have sent
    # this client a warp of None" from "we have never sent it one".
    sent_warp: tuple[float, ...] | None = None
    warp_sent: bool = False
    # False until the client has said hello and been served: a client with no
    # state yet must not be sent ops it cannot apply.
    ready: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


WARP_MATRIX_LENGTH = 16


def warp_payload(warp: tuple[float, ...] | None) -> list[float] | None:
    """The wire form of a warp, length-checked at the one place it leaves the server.

    A wrong-length matrix reaches the client as no transform at all, which renders the
    whole desk unwarped and silently askew — so it is an error here, not there.
    """
    if warp is None:
        return None
    if len(warp) != WARP_MATRIX_LENGTH:
        raise ValueError(f"warp matrix must have {WARP_MATRIX_LENGTH} entries, got {len(warp)}")
    return list(warp)


def snapshot_frame(snapshot: SceneSnapshot, warp: tuple[float, ...] | None) -> dict[str, object]:
    """The snapshot frame, shared by the socket and the diagnostics endpoint."""
    return {
        "type": "snapshot",
        "version": snapshot.version,
        "scene": snapshot.scene.model_dump(mode="json"),
        "warp": warp_payload(warp),
        "server_ms": now_ms(),
    }


class SurfaceHub:
    def __init__(self, store: SceneStore) -> None:
        self._store = store
        self._connections: dict[SurfaceSocket, SurfaceConnection] = {}
        # Malformed warps rejected at the fan-out. A `ValueError` escaping `broadcast()`
        # would take the fast loop down for every client, so it is contained here — and
        # counted, because a warp that vanishes silently is the failure this stage has
        # paid for most. Zero on a healthy desk; a test asserts a non-zero value.
        self.warp_failures = 0
        # How many connections have *ended*, counted here because either the socket route or
        # the fan-out's dead-socket guard may be the one that notices. A projector that comes
        # back is only distinguishable from the first one of the shift by this number, and
        # "the desk had no surface for a while" is the uptime a pilot is asked about.
        self.drops = 0

    @property
    def connections(self) -> int:
        return len(self._connections)

    def add(self, websocket: SurfaceSocket, warp_source: WarpSource) -> SurfaceConnection:
        connection = SurfaceConnection(websocket=websocket, warp_source=warp_source)
        self._connections[websocket] = connection
        return connection

    def discard(self, websocket: SurfaceSocket) -> None:
        if self._connections.pop(websocket, None) is not None:
            self.drops += 1

    def _wire_warp(self, warp: tuple[float, ...] | None) -> tuple[bool, list[float] | None]:
        """`(True, payload)` for a well-formed warp; `(False, None)` for a malformed one.

        `warp_payload` raises, which is right for the HTTP snapshot route where the caller
        gets a 500 it can act on. On a socket frame the raise would leave `_send_update`
        through `asyncio.gather` and out of `broadcast()` into `fast_loop`, which has no
        guard: one bad matrix would stop the desk for every client rather than costing one
        frame's warp. So it is contained at the fan-out, logged and counted.
        """
        try:
            return True, warp_payload(warp)
        except ValueError as error:
            self.warp_failures += 1
            logger.error("Refusing to send a malformed surface warp: %s", error)
            return False, None

    @asynccontextmanager
    async def _dropping_dead_socket(self, connection: SurfaceConnection) -> AsyncIterator[None]:
        """One dead socket must not stop the fan-out to the others."""
        try:
            yield
        except (OSError, RuntimeError, WebSocketDisconnect):
            self.discard(connection.websocket)

    async def broadcast(self) -> None:
        """Flush every connection against the store.

        Takes no argument. It used to accept the `SceneUpdate` that triggered it, which
        read as though that update were the thing sent; it never was — each connection
        is brought forward from its own `sent_version`, so the update was a trigger and
        nothing more. A parameter that looks like the payload but is discarded invites a
        caller to believe a mutation it did not pass will not be delivered.
        """
        await asyncio.gather(
            *(self._flush_connection(connection) for connection in list(self._connections.values()))
        )

    async def watch(self, connection: SurfaceConnection) -> None:
        """Carry store mutations to one client without teaching the store about sockets."""
        while True:
            await asyncio.sleep(SURFACE_POLL_MS / 1000.0)
            if connection.websocket not in self._connections:
                return
            await self._flush_connection(connection)

    async def send_state(self, connection: SurfaceConnection, requested: int) -> None:
        """Serve a `hello`: a snapshot, or the ops that catch this client up.

        A client that replays an old `hello` gets ops it has already applied. That is
        harmless — the ops are idempotent per element id — and `sent_version` never
        rewinds, so the shared flush path stays correct.
        """
        async with self._dropping_dead_socket(connection), connection.lock:
            if requested <= 0:
                await self._send_snapshot(connection)
                return
            updates = self._store.ops_since(requested)
            if updates is None:
                # Unknown or evicted version: the client cannot catch up by ops.
                await self._send_snapshot(connection)
                return
            # Sent even when empty, so a current client learns it is current.
            await self._send_update(connection, updates)

    async def send_snapshot(self, connection: SurfaceConnection) -> None:
        """Serve a `resync`: unconditionally re-seed the client."""
        async with self._dropping_dead_socket(connection), connection.lock:
            await self._send_snapshot(connection)

    async def _flush_connection(self, connection: SurfaceConnection) -> None:
        """The single send path keyed on `sent_version`.

        Read, send and advance happen under one lock, so the watcher and a
        concurrent broadcast serialise instead of interleaving.
        """
        if not connection.ready:
            return
        async with self._dropping_dead_socket(connection), connection.lock:
            if not connection.ready or connection.websocket not in self._connections:
                return
            updates = self._store.ops_since(connection.sent_version)
            if updates is None:
                await self._send_snapshot(connection)
            elif updates or self._warp_changed(connection):
                await self._send_update(connection, updates)

    def _warp_changed(self, connection: SurfaceConnection) -> bool:
        """Whether this socket's warp differs from the one it was last sent."""
        return not connection.warp_sent or connection.warp_source() != connection.sent_warp

    async def _send_snapshot(self, connection: SurfaceConnection) -> None:
        snapshot = self._store.snapshot()
        warp = connection.warp_source()
        # A snapshot must carry a warp key, so a malformed one becomes an explicit null:
        # the desk renders unwarped, which the counter and the log above make visible.
        valid, _ = self._wire_warp(warp)
        await connection.websocket.send_json(snapshot_frame(snapshot, warp if valid else None))
        # Advance only after the send succeeded.
        connection.sent_version = snapshot.version
        connection.sent_warp = warp
        connection.warp_sent = True
        connection.ready = True

    async def _send_update(
        self, connection: SurfaceConnection, updates: tuple[SceneUpdate, ...]
    ) -> None:
        version = updates[-1].version if updates else self._store.version
        ops = [
            operation.model_dump(mode="json") for update in updates for operation in update.ops
        ]
        frame: dict[str, object] = {
            "type": "update",
            "version": version,
            "ops": ops,
            "server_ms": now_ms(),
        }
        # A recalibration must reach a client that is already connected: an update
        # carries the warp when it differs from the one this socket last received, and
        # only then. Sending it on every frame would put 16 floats on every diff.
        warp = connection.warp_source()
        warp_changed = not connection.warp_sent or warp != connection.sent_warp
        if warp_changed:
            valid, payload = self._wire_warp(warp)
            # A malformed warp omits the key rather than sending null: absent means
            # unchanged to the client, so the projector keeps the last good warp instead
            # of blanking. `sent_warp` still advances, so the next distinct warp is sent
            # and one bad value does not log once per frame at 60 Hz.
            if valid:
                frame["warp"] = payload
        await connection.websocket.send_json(frame)
        connection.sent_version = version
        if warp_changed:
            connection.sent_warp = warp
            connection.warp_sent = True
        connection.ready = True
