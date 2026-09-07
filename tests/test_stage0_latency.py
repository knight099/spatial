"""The spec §3.4 latency budgets, asserted.

Four of the seven budgets are measurable from Python. `ws_transport`,
`browser_update` and `projector_update` need a real browser to send an ack, so they
are asserted in apps/spatial-web/tests/renderer.spec.ts against this module's
diagnostics endpoint. A Python assertion over those three would be measuring an
empty series.
"""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.loops import LoopingTipSource, NullTipSource, fast_loop
from core.simulation import SyntheticHandDriver
from core.surface import RectMM, Scene, SceneElement
from core.telemetry import STAGE0_BUDGETS, LatencyBudget, LatencyRecorder
from tests.test_stage0_surface_ws import recv

PYTHON_MEASURED = frozenset({"scene_diff", "end_to_end", "full_snapshot", "reconnect_resync"})
BROWSER_MEASURED = frozenset({"ws_transport", "browser_update", "projector_update"})


def big_scene(count: int, *, first_x_mm: float = 0.0) -> Scene:
    return Scene(
        elements=tuple(
            SceneElement(
                id=f"e{index}",
                kind="rect",
                bounds=RectMM(
                    x_mm=first_x_mm if index == 0 else float(index),
                    y_mm=0.0,
                    w_mm=10.0,
                    h_mm=10.0,
                ),
            )
            for index in range(count)
        )
    )


def test_scene_diff_generation_within_budget() -> None:
    """200 mutations over a 200-element scene: p95 scene diff time must stay under 10 ms."""
    app = create_app()
    TestClient(app)
    app.state.context.scene_store.set_scene(big_scene(200))
    for iteration in range(200):
        app.state.context.scene_store.set_scene(big_scene(200, first_x_mm=float(iteration)))
    budget = LatencyBudget("scene_diff", 10.0)
    result = budget.check(app.state.context.recorder)
    assert result.ok, f"scene_diff p95 {result.measured_ms:.2f} ms exceeds {result.limit_ms} ms"


async def test_end_to_end_within_budget_under_simulation() -> None:
    """200 fast loop iterations: p95 end-to-end time must stay under 100 ms."""
    context = ServerContext.create()
    await fast_loop(context, iterations=200)
    budget = LatencyBudget("end_to_end", 100.0)
    result = budget.check(context.recorder)
    assert result.ok, f"end_to_end p95 {result.measured_ms:.2f} ms exceeds {result.limit_ms} ms"


async def latency_rows(context: ServerContext) -> dict[str, dict[str, object]]:
    """Read /api/diagnostics/latency without a lifespan.

    TestClient would start the real loops, which under simulation record
    `end_to_end` samples of their own and make the tipless case unobservable.
    """
    transport = ASGITransport(app=create_app(context))
    async with AsyncClient(transport=transport, base_url="http://surface.test") as client:
        response = await client.get("/api/diagnostics/latency")
    assert response.status_code == 200
    body = response.json()
    rows: dict[str, dict[str, object]] = {row["name"]: row for row in body["budgets"]}
    return rows


async def test_end_to_end_reads_not_ok_while_no_tip_is_wired() -> None:
    """The default desk configuration has no tip source, so nothing is measured.

    The endpoint used to report `ok: true` here off a timed empty branch. This is the
    zero direction; the test below is the other one, and neither alone is enough.
    """
    context = ServerContext.create()
    await fast_loop(context, tips=NullTipSource(), iterations=5)
    row = (await latency_rows(context))["end_to_end"]
    assert row["ok"] is False
    assert row["samples"] == 0
    # inf is not JSON; a number here would mean a measurement was invented.
    assert row["measured_ms"] is None
    assert context.recorder.samples("end_to_end") == []


async def test_end_to_end_reads_ok_once_tips_flow() -> None:
    context = ServerContext.create()
    source = LoopingTipSource(
        SyntheticHandDriver.line(start=(0.0, 0.0), end=(300.0, 0.0), duration_ms=200.0, hz=30.0)
    )
    await fast_loop(context, tips=source, iterations=6)
    row = (await latency_rows(context))["end_to_end"]
    assert row["samples"] == 6
    measured = row["measured_ms"]
    assert isinstance(measured, float)
    assert 0.0 < measured < 100.0
    assert row["ok"] is True


async def test_sustained_rate_at_least_30_fps() -> None:
    """The fast loop must hold 30 Hz: 200 iterations in under 6.67 seconds.

    This asserts the per-iteration work leaves the pace achievable; it is a floor,
    not a throughput measurement. The loop paces itself at FAST_LOOP_HZ.
    """
    context = ServerContext.create()
    start = time.perf_counter()
    await fast_loop(context, iterations=200)
    elapsed = time.perf_counter() - start
    assert elapsed < 6.67, f"200 iterations took {elapsed:.2f}s; cannot sustain 30 Hz"


def test_full_snapshot_within_budget() -> None:
    """20 GETs over a 500-element scene: p95 snapshot time must stay under 500 ms."""
    recorder = LatencyRecorder()
    app = create_app()
    client = TestClient(app)
    app.state.context.scene_store.set_scene(big_scene(500))
    for _ in range(20):
        start_ms = time.perf_counter() * 1000.0
        response = client.get("/api/surface/snapshot")
        elapsed_ms = time.perf_counter() * 1000.0 - start_ms
        assert response.status_code == 200
        recorder.record("full_snapshot", elapsed_ms)
    budget = LatencyBudget("full_snapshot", 500.0)
    result = budget.check(recorder)
    assert result.ok, f"full_snapshot p95 {result.measured_ms:.2f} ms exceeds {result.limit_ms} ms"


def test_reconnect_resync_within_budget() -> None:
    """10 connect/hello/snapshot cycles over a 500-element scene: p95 under 1000 ms."""
    recorder = LatencyRecorder()
    app = create_app()
    client = TestClient(app)
    app.state.context.scene_store.set_scene(big_scene(500))
    for _ in range(10):
        start_ms = time.perf_counter() * 1000.0
        with client.websocket_connect("/ws/surface") as socket:
            socket.send_json({"type": "hello", "version": 0})
            frame = recv(socket)
            assert frame["type"] == "snapshot"
        elapsed_ms = time.perf_counter() * 1000.0 - start_ms
        recorder.record("reconnect_resync", elapsed_ms)
    budget = LatencyBudget("reconnect_resync", 1000.0)
    result = budget.check(recorder)
    assert result.ok, f"reconnect_resync p95 {result.measured_ms:.2f} ms exceeds {result.limit_ms} ms"


def test_diagnostics_endpoint_reports_every_budget() -> None:
    """The endpoint must expose all seven budgets by name."""
    client = TestClient(create_app())
    body = client.get("/api/diagnostics/latency").json()
    reported = {row["name"] for row in body["budgets"]}
    expected = {budget.name for budget in STAGE0_BUDGETS}
    assert reported == expected


def test_an_unmeasured_budget_is_reported_as_not_ok() -> None:
    """Guards the failure mode that let the JPEG transport miss its budget unnoticed."""
    client = TestClient(create_app())
    body = client.get("/api/diagnostics/latency").json()
    assert body["ok"] is False
    rows = {row["name"]: row for row in body["budgets"]}
    assert rows["browser_update"]["samples"] == 0
    # inf is not JSON, so FastAPI's encoder emits null. A number here would mean
    # something invented a measurement.
    assert rows["browser_update"]["measured_ms"] is None


def test_every_budget_is_owned_by_a_measurement() -> None:
    """A budget nothing measures can never pass, and must not be added unnoticed."""
    assert PYTHON_MEASURED | BROWSER_MEASURED == {budget.name for budget in STAGE0_BUDGETS}
    assert not PYTHON_MEASURED & BROWSER_MEASURED
