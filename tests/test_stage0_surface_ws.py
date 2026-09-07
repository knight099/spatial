"""Stage 0 WebSocket surface transport.

The server is authoritative: the client may only say hello, ack, or resync. Every
other message closes the socket.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from apps.spatial_server import loops
from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.dev_scene import apply_dev_scene
from apps.spatial_server.surface_hub import SurfaceHub, snapshot_frame, warp_payload
from core.config import settings
from core.simulation import Fingertip
from core.surface import AddOp, RectMM, Scene, SceneElement, SceneStore

# A protocol regression must fail the suite, not stall it: the whole run has no
# timeout, so a blocked receive_json() hangs CI indefinitely.
RECEIVE_TIMEOUT_S = 3.0
WARP_MATRIX_LENGTH = 16


def recv(socket: WebSocketTestSession, timeout: float = RECEIVE_TIMEOUT_S) -> dict[str, object]:
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        frame: object = pool.submit(socket.receive_json).result(timeout=timeout)
    except FutureTimeoutError:
        pytest.fail(f"no surface frame within {timeout}s")
    finally:
        # Never wait: on timeout the worker is still blocked in receive_json and is
        # freed when the enclosing websocket_connect block closes the socket.
        pool.shutdown(wait=False)
    assert isinstance(frame, dict)
    return frame


def element(element_id: str, x: float = 0.0) -> SceneElement:
    return SceneElement(
        id=element_id,
        kind="rect",
        bounds=RectMM(x_mm=x, y_mm=0.0, w_mm=100.0, h_mm=50.0),
    )


@pytest.fixture()
def context() -> ServerContext:
    return ServerContext.create()


@pytest.fixture()
def client(context: ServerContext, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A live app whose scene truth is whatever the test writes.

    The lifespan now starts a camera-rate fast loop, and under simulation its tip
    source draws a pointer every frame. These are transport tests, so the loop stays
    running — the split is not undone — but its tip source is silenced; otherwise the
    store would mutate underneath every assertion here.
    """
    monkeypatch.setattr(loops, "default_tip_source", loops.NullTipSource)
    with TestClient(create_app(context)) as test_client:
        yield test_client


def test_hello_zero_receives_snapshot(client: TestClient, context: ServerContext) -> None:
    context.scene_store.set_scene(Scene(elements=(element("a"),)))
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        frame = recv(socket)
    assert frame["type"] == "snapshot"
    assert frame["version"] == context.scene_store.version
    scene = frame["scene"]
    assert isinstance(scene, dict)
    elements = scene["elements"]
    assert isinstance(elements, list)
    assert [item["id"] for item in elements] == ["a"]


def test_hello_at_current_version_receives_no_ops(
    client: TestClient, context: ServerContext
) -> None:
    context.scene_store.set_scene(Scene(elements=(element("a"),)))
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": context.scene_store.version})
        frame = recv(socket)
    assert frame["type"] == "update"
    assert frame["ops"] == []


def test_hello_at_stale_but_known_version_receives_catchup_ops(
    client: TestClient, context: ServerContext
) -> None:
    context.scene_store.set_scene(Scene(elements=(element("a"),)))
    context.scene_store.set_scene(Scene(elements=(element("a", x=9.0),)))
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 1})
        frame = recv(socket)
    assert frame["type"] == "update"
    ops = frame["ops"]
    assert isinstance(ops, list)
    assert [op["op"] for op in ops] == ["update"]


def test_hello_at_unknown_version_forces_resync(client: TestClient) -> None:
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 9999})
        frame = recv(socket)
    assert frame["type"] == "snapshot"


def test_mutation_is_broadcast_to_connected_client(
    client: TestClient, context: ServerContext
) -> None:
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        recv(socket)  # snapshot
        context.scene_store.set_scene(Scene(elements=(element("b"),)))
        frame = recv(socket)
    assert frame["type"] == "update"
    ops = frame["ops"]
    assert isinstance(ops, list)
    assert [op["op"] for op in ops] == ["add"]


def test_client_may_only_send_hello_ack_resync(client: TestClient) -> None:
    """The client decides nothing. Any other message type is rejected and closed."""
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        recv(socket)
        socket.send_json({"type": "mutate", "ops": [{"op": "remove", "id": "a"}]})
        with pytest.raises(WebSocketDisconnect):
            recv(socket)


def test_malformed_frame_closes_the_socket(client: TestClient) -> None:
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_text("not json")
        with pytest.raises(WebSocketDisconnect):
            recv(socket)


def test_ack_records_browser_and_end_to_end_latency(
    client: TestClient, context: ServerContext
) -> None:
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        frame = recv(socket)
        server_ms = frame["server_ms"]
        assert isinstance(server_ms, float)
        socket.send_json(
            {
                "type": "ack",
                "version": frame["version"],
                "server_ms": server_ms,
                "client_ms": server_ms + 3.0,
                "render_ms": 4.0,
            }
        )
        socket.send_json({"type": "hello", "version": frame["version"]})
        recv(socket)
    assert context.recorder.samples("browser_update") == [4.0]
    assert context.recorder.samples("ws_transport") == [3.0]


def test_a_malformed_ack_records_no_telemetry(
    client: TestClient, context: ServerContext
) -> None:
    """A fabricated 0.0 would make a blown latency budget look met."""
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        recv(socket)
        socket.send_json({"type": "ack"})
        socket.send_json({"type": "ack", "render_ms": True, "client_ms": 5.0})
        socket.send_json({"type": "hello", "version": 0})
        recv(socket)
    assert context.recorder.samples("browser_update") == []
    assert context.recorder.samples("ws_transport") == []


def test_complete_ack_records_all_three_series(
    client: TestClient, context: ServerContext
) -> None:
    """projector_update is transport plus render: the full server-to-pixels path."""
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        frame = recv(socket)
        server_ms = frame["server_ms"]
        assert isinstance(server_ms, float)
        socket.send_json(
            {
                "type": "ack",
                "version": frame["version"],
                "server_ms": server_ms,
                "client_ms": server_ms + 5.0,
                "render_ms": 8.0,
            }
        )
        socket.send_json({"type": "hello", "version": frame["version"]})
        recv(socket)
    assert context.recorder.samples("browser_update") == [8.0]
    assert context.recorder.samples("ws_transport") == [5.0]
    assert context.recorder.samples("projector_update") == [13.0]


def test_partial_ack_records_no_projector_update(
    client: TestClient, context: ServerContext
) -> None:
    """projector_update needs all three fields; a partial ack cannot measure it."""
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        frame = recv(socket)
        server_ms = frame["server_ms"]
        assert isinstance(server_ms, float)
        socket.send_json(
            {
                "type": "ack",
                "version": frame["version"],
                "server_ms": server_ms,
                "client_ms": server_ms + 5.0,
            }
        )
        socket.send_json({"type": "hello", "version": frame["version"]})
        recv(socket)
    assert context.recorder.samples("ws_transport") == [5.0]
    assert context.recorder.samples("browser_update") == []
    assert context.recorder.samples("projector_update") == []


def test_snapshot_endpoint_matches_socket_snapshot(
    client: TestClient, context: ServerContext
) -> None:
    context.scene_store.set_scene(Scene(elements=(element("a"),)))
    body = client.get("/api/surface/snapshot").json()
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        frame = recv(socket)
    assert frame["type"] == body["type"] == "snapshot"
    # server_ms is per-frame by design; everything else must agree.
    assert {key: value for key, value in frame.items() if key != "server_ms"} == {
        key: value for key, value in body.items() if key != "server_ms"
    }


def test_second_connection_receives_the_same_update(
    client: TestClient, context: ServerContext
) -> None:
    """Fan-out is the whole reason SurfaceHub exists."""
    with client.websocket_connect("/ws/surface") as first:
        first.send_json({"type": "hello", "version": 0})
        recv(first)
        with client.websocket_connect("/ws/surface") as second:
            second.send_json({"type": "hello", "version": 0})
            recv(second)
            assert context.surface_hub.connections == 2
            context.scene_store.set_scene(Scene(elements=(element("b"),)))
            first_frame = recv(first)
            second_frame = recv(second)
    first_ops = first_frame["ops"]
    assert isinstance(first_ops, list)
    assert [op["op"] for op in first_ops] == ["add"]
    assert second_frame["ops"] == first_frame["ops"]
    assert second_frame["version"] == first_frame["version"]


def test_a_client_that_leaves_is_out_of_the_hub_before_anything_is_awaited(
    client: TestClient, context: ServerContext
) -> None:
    """A closed socket must not stay in the fan-out waiting for a send to fail on it.

    The handler used to `await` the cancelled watcher before discarding, and that await can
    end the coroutine: the socket's cancel scope is already unwinding. On a still desk with
    no broadcasts, the dead connection then sat in the hub for the rest of the process.
    """
    with client.websocket_connect("/ws/surface") as socket:
        socket.send_json({"type": "hello", "version": 0})
        recv(socket)
        assert context.surface_hub.connections == 1
    assert context.surface_hub.connections == 0
    assert context.surface_hub.drops == 1


def test_frame_timestamps_are_wall_clock_so_the_browser_can_compare_them() -> None:
    """server_ms must be comparable to the browser's Date.now(), not a per-process epoch."""
    frame = snapshot_frame(SceneStore().snapshot(), None)
    server_ms = frame["server_ms"]
    assert isinstance(server_ms, float)
    assert abs(server_ms - time.time() * 1000.0) < 1000.0


def test_snapshot_frame_rejects_a_wrong_length_warp() -> None:
    with pytest.raises(ValueError, match="16 entries"):
        snapshot_frame(SceneStore().snapshot(), (1.0, 2.0))


def test_the_snapshot_endpoint_carries_the_warp_matrix(
    client: TestClient, context: ServerContext
) -> None:
    # `warp_matrix` is derived from the active calibration since Stage 1, so the
    # development fallback is what a test with no calibration installs.
    context.dev_warp_matrix = tuple(float(index) for index in range(16))
    body = client.get("/api/surface/snapshot").json()
    assert body["warp"] == [float(index) for index in range(16)]


class RecordingSocket:
    """A socket that yields control mid-send, so concurrent senders interleave."""

    def __init__(self) -> None:
        self.frames: list[dict[str, object]] = []

    async def send_json(self, data: dict[str, object]) -> None:
        await asyncio.sleep(0)
        self.frames.append(data)

    async def close(self, code: int = 1000) -> None:
        return None


class DeadSocket:
    """A peer whose connection dropped between frames."""

    async def send_json(self, data: dict[str, object]) -> None:
        raise ConnectionResetError("peer went away")


class OrderRecordingSocket:
    """Records when each send starts and finishes, so interleaving is observable."""

    def __init__(self, name: str, log: list[str], delay: float) -> None:
        self.name = name
        self.log = log
        self.delay = delay

    async def send_json(self, data: dict[str, object]) -> None:
        self.log.append(f"start-{self.name}")
        await asyncio.sleep(self.delay)
        self.log.append(f"end-{self.name}")


def frame_versions(frames: list[dict[str, object]]) -> list[int]:
    return [version for frame in frames if isinstance(version := frame.get("version"), int)]


def op_names(frames: list[dict[str, object]]) -> list[str]:
    names: list[str] = []
    for frame in frames:
        ops = frame.get("ops")
        if not isinstance(ops, list):
            continue
        for operation in ops:
            if isinstance(operation, dict):
                name = operation.get("op")
                if isinstance(name, str):
                    names.append(name)
    return names


async def test_watcher_and_broadcast_never_duplicate_or_skip_a_version() -> None:
    """Both send paths key on the same per-connection sent_version, under one lock."""
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: None)
    await hub.send_state(connection, 0)
    assert socket.frames[0]["type"] == "snapshot"
    watcher = asyncio.create_task(hub.watch(connection))
    try:
        for index in range(20):
            store.mutate(AddOp(element=element(f"e{index}", x=float(index))))
            # The watcher is polling at the same time as these two broadcasts.
            await asyncio.gather(hub.broadcast(), hub.broadcast())
        await asyncio.sleep(0.05)
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    updates = socket.frames[1:]
    assert [frame["type"] for frame in updates] == ["update"] * len(updates)
    versions = frame_versions(updates)
    assert len(versions) == len(updates)
    assert versions == sorted(versions)
    # Every op reached the client exactly once, in order: no duplicate, no gap.
    assert op_names(updates) == ["add"] * 20
    assert connection.sent_version == store.version == 20


async def test_evicted_history_falls_back_to_a_snapshot() -> None:
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: (1.0,) * 16)
    await hub.send_state(connection, 0)
    connection.sent_version = -1  # as if history had aged past this client
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    assert socket.frames[-1]["type"] == "snapshot"
    assert socket.frames[-1]["warp"] == [1.0] * 16
    assert connection.sent_version == store.version


async def test_a_dead_socket_does_not_stop_the_fan_out() -> None:
    store = SceneStore()
    hub = SurfaceHub(store)
    dead, alive = DeadSocket(), RecordingSocket()
    dead_connection = hub.add(dead, lambda: None)
    alive_connection = hub.add(alive, lambda: None)
    dead_connection.ready = alive_connection.ready = True
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    assert op_names(alive.frames) == ["add"]
    assert hub.connections == 1


async def test_a_slow_peer_does_not_delay_the_healthy_one() -> None:
    """Fan-out is concurrent: Task 12 broadcasts from the perception loop, so one
    wedged projector browser must not stall every other client and the caller."""
    store = SceneStore()
    hub = SurfaceHub(store)
    log: list[str] = []
    slow = OrderRecordingSocket("slow", log, 0.05)
    fast = OrderRecordingSocket("fast", log, 0.0)
    for socket in (slow, fast):
        hub.add(socket, lambda: None).ready = True
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    # The fast peer's send both begins and completes while the slow one is still
    # in flight. A sequential loop would order these end-slow before start-fast.
    assert log.index("start-fast") < log.index("end-slow")
    assert log.index("end-fast") < log.index("end-slow")


async def test_broadcast_before_hello_sends_nothing() -> None:
    """A client with no base state cannot apply ops."""
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: None)
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    assert socket.frames == []
    assert connection.sent_version == 0


async def test_a_flush_stops_if_the_client_left_while_it_waited_for_the_lock() -> None:
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: None)
    await hub.send_state(connection, 0)
    store.mutate(AddOp(element=element("a")))
    await connection.lock.acquire()
    flush = asyncio.create_task(hub.broadcast())
    await asyncio.sleep(0)  # the flush is now blocked on the lock
    hub.discard(socket)  # ...and the client disconnects meanwhile
    connection.lock.release()
    await flush
    assert len(socket.frames) == 1  # the original snapshot, and nothing after it


WARP_A = tuple(float(index) for index in range(WARP_MATRIX_LENGTH))
WARP_B = tuple(float(index) * 2.0 for index in range(WARP_MATRIX_LENGTH))


async def test_a_recalibration_reaches_an_already_connected_client() -> None:
    """The warp used to ride on snapshots only, so a recalibration never arrived."""
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    warp: list[tuple[float, ...] | None] = [WARP_A]
    connection = hub.add(socket, lambda: warp[0])
    await hub.send_state(connection, 0)
    assert socket.frames[0]["warp"] == list(WARP_A)

    warp[0] = WARP_B  # a recalibration, mid-connection
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    frame = socket.frames[-1]
    assert frame["type"] == "update"
    assert frame["warp"] == list(WARP_B)
    assert connection.sent_warp == WARP_B


async def test_an_unchanged_warp_is_not_resent_on_every_update() -> None:
    """The other half: without this the warp becomes a 16-float per-frame payload."""
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: WARP_A)
    await hub.send_state(connection, 0)
    for index in range(3):
        store.mutate(AddOp(element=element(f"e{index}")))
        await hub.broadcast()
    updates = [frame for frame in socket.frames if frame["type"] == "update"]
    assert len(updates) == 3
    assert [frame for frame in updates if "warp" in frame] == []
    assert connection.sent_warp == WARP_A


async def test_a_client_served_ops_without_a_snapshot_still_learns_the_warp() -> None:
    """A reconnect that catches up by ops gets no snapshot, so the first update carries
    the warp rather than leaving the projector unwarped until it happens to resync."""
    store = SceneStore()
    hub = SurfaceHub(store)
    store.mutate(AddOp(element=element("a")))
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: WARP_A)
    await hub.send_state(connection, 1)
    frame = socket.frames[0]
    assert frame["type"] == "update"
    assert frame["warp"] == list(WARP_A)
    assert connection.warp_sent is True


async def test_a_warp_that_becomes_none_is_sent_as_null_once() -> None:
    """Losing a calibration is a change too, and null is not the same as absent."""
    store = SceneStore()
    hub = SurfaceHub(store)
    socket = RecordingSocket()
    warp: list[tuple[float, ...] | None] = [WARP_A]
    connection = hub.add(socket, lambda: warp[0])
    await hub.send_state(connection, 0)
    warp[0] = None
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()
    assert socket.frames[-1]["warp"] is None
    store.mutate(AddOp(element=element("b")))
    await hub.broadcast()
    assert "warp" not in socket.frames[-1]


async def test_a_malformed_warp_is_dropped_and_counted_without_stopping_the_fan_out() -> None:
    """One bad warp costs that socket its warp key, not the whole fan-out.

    `warp_payload` still raises for the HTTP snapshot route, where a 500 is actionable.
    Inside the hub the raise would leave `broadcast()` and reach `fast_loop`, which has no
    guard, so it is contained here — and counted, so it cannot vanish silently.
    """
    store = SceneStore()
    hub = SurfaceHub(store)
    bad_socket = RecordingSocket()
    good_socket = RecordingSocket()
    bad = hub.add(bad_socket, lambda: (1.0, 2.0))
    good = hub.add(good_socket, lambda: WARP_A)
    for connection in (bad, good):
        connection.ready = True
        connection.warp_sent = True
    store.mutate(AddOp(element=element("a")))
    await hub.broadcast()

    assert hub.warp_failures == 1
    # The frame still arrived, and without a warp key: absent means unchanged, so the
    # projector keeps its last good warp rather than blanking.
    assert bad_socket.frames[-1]["type"] == "update"
    assert "warp" not in bad_socket.frames[-1]
    # The other socket is untouched by its neighbour's bad matrix.
    assert good_socket.frames[-1]["warp"] == list(WARP_A)
    assert hub.connections == 2


async def test_a_malformed_warp_leaves_the_fast_loop_running(caplog: pytest.LogCaptureFixture) -> None:
    """The path that made this worth fixing: every update frame now reads the warp."""

    class MovingTips:
        def __init__(self) -> None:
            self.count = 0

        def next_tip(self) -> Fingertip:
            self.count += 1
            return Fingertip(x_mm=float(self.count), y_mm=0.0, t_ms=0.0)

    context = ServerContext.create()
    # A deliberately wrong-length warp, through the development fallback: since Stage 1
    # `warp_matrix` is derived and has no setter, and a real calibration cannot produce a
    # malformed matrix — only a wrong-length fallback can.
    context.dev_warp_matrix = (1.0, 2.0)
    hub = context.surface_hub
    socket = RecordingSocket()
    connection = hub.add(socket, lambda: context.warp_matrix)
    connection.ready = True

    with caplog.at_level(logging.ERROR):
        await loops.fast_loop(context, tips=MovingTips(), iterations=5)

    # The loop ran every iteration rather than dying on the first bad warp.
    assert len(socket.frames) == 5
    assert all("warp" not in frame for frame in socket.frames)
    # Observable, twice over: counted once for the value, and logged.
    assert hub.warp_failures == 1
    assert any("malformed surface warp" in record.message for record in caplog.records)


def test_warp_payload_still_raises_for_its_http_caller() -> None:
    """The containment above is in the hub, not in `warp_payload`."""
    with pytest.raises(ValueError, match="16 entries"):
        warp_payload((1.0, 2.0))


def test_every_allowed_message_type_has_a_handler() -> None:
    """The whitelist and the dispatcher must not drift apart."""
    import ast
    import inspect

    from apps.spatial_server.routes import surface

    source = ast.parse(inspect.getsource(surface._handle_message))
    compared = {
        node.comparators[0].value
        for node in ast.walk(source)
        if isinstance(node, ast.Compare)
        and isinstance(node.comparators[0], ast.Constant)
        and isinstance(node.comparators[0].value, str)
    }
    assert compared == set(surface.ALLOWED_CLIENT_MESSAGES)


def test_the_dev_scene_is_not_applied_by_default(client: TestClient) -> None:
    """Seeding by default would change every test app's initial scene version."""
    assert settings.surface_dev_scene is False
    body = client.get("/api/surface/snapshot").json()
    assert body["scene"]["elements"] == []
    assert body["warp"] is None


def test_the_dev_scene_and_its_warp_are_well_formed() -> None:
    context = ServerContext.create()
    apply_dev_scene(context)
    assert context.warp_matrix is not None
    assert len(context.warp_matrix) == WARP_MATRIX_LENGTH
    # An identity warp would be invisible to getComputedStyle, so the renderer's
    # test could not tell an applied warp from a missing one.
    assert context.warp_matrix != tuple(float(value) for value in np.eye(4).flatten())
    assert {item.id for item in context.scene_store.snapshot().scene.elements} == {
        "dev-backdrop",
        "dev-target",
        "dev-label",
        # Stage 1's ring seed: the browser's arc test needs a charging ring to draw
        # without a calibrated camera and a real hand.
        "dev-dwell-ring",
    }
    ring = context.scene_store.snapshot().scene.by_id["dev-dwell-ring"]
    # The arc fraction the browser asserts comes from here, so pin it from both sides:
    # a seed with no progress renders an empty arc and the browser test reads as coverage.
    assert ring.kind == "ring"
    assert isinstance(ring.style["progress"], float)
    assert 0.0 < ring.style["progress"] < 1.0
