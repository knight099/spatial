"""The Stage 0 pipeline under simulation: deterministic, no camera, no projector."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from itertools import pairwise

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from apps.spatial_server import perception as perception_module
from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.loops import (
    POINTER_SIZE_MM,
    LoopingTipSource,
    NullTipSource,
    default_tip_source,
    fast_loop,
    slow_loop,
    start_loops,
)
from apps.spatial_server.perception import perception_cycle, triangulate_live_hands
from core.config import settings
from core.simulation import Fingertip, SimClock, SyntheticHandDriver
from devices.cameras.diagnostics import CameraDiagnostics
from devices.sensors.base import Observation, SensorCapabilities
from providers.vision.contours import ContourObjectDetector
from tests.test_stage0_surface_ws import RecordingSocket


class FakeCamera:
    """One deterministic high-contrast frame, so a contour detector finds one object.

    Enough of the camera surface for `perception_cycle`: no OpenCV device, no weights.
    """

    capabilities = SensorCapabilities(rgb=True)

    def __init__(self, camera_id: str = "fake-camera", *, failing: bool = False) -> None:
        self.id = camera_id
        self.width, self.height = 320, 240
        self._failing = failing
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[80:160, 100:200] = 255
        self._frame = frame

    def get_observation(self) -> Observation | None:
        if self._failing:
            raise RuntimeError("camera exploded")
        stamp = datetime.now(UTC)
        return Observation(
            sensor_id=self.id,
            timestamp=stamp,
            sensor_timestamp=stamp,
            capture_timestamp=stamp,
            processing_timestamp=stamp,
            rgb=self._frame,
        )

    def get_resolution(self) -> tuple[int, int]:
        return self.width, self.height

    def get_fps(self) -> float:
        return 30.0

    def diagnostics(self) -> CameraDiagnostics:
        return CameraDiagnostics(
            camera_id=self.id, connected=True, resolution=self.get_resolution(), fps=30.0
        )


def context_with_camera(camera: FakeCamera) -> ServerContext:
    """Substitute the lazy hardware members. `cached_property` is the seam."""
    context = ServerContext.create()
    context.__dict__["camera"] = camera
    context.__dict__["cameras"] = [camera]
    context.__dict__["detector"] = ContourObjectDetector()
    context.__dict__["hand_detectors"] = {}
    return context


def test_sim_clock_advances_deterministically() -> None:
    clock = SimClock()
    assert clock.now_ms() == 0.0
    clock.advance(16.67)
    assert clock.now_ms() == pytest.approx(16.67)


def test_sim_clock_refuses_to_move_backwards() -> None:
    """A clock that can rewind makes a latency measurement meaningless."""
    clock = SimClock(start_ms=100.0)
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(-1.0)
    assert clock.now_ms() == 100.0


def test_line_driver_produces_expected_frame_count_and_endpoints() -> None:
    driver = SyntheticHandDriver.line(
        start=(0.0, 0.0), end=(300.0, 0.0), duration_ms=1000.0, hz=30.0
    )
    frames = list(driver.frames())
    assert len(frames) == 30
    # Closed at both ends: a driver that never visits its start point cannot be
    # used to assert where an interaction began.
    assert frames[0].x_mm == pytest.approx(0.0)
    assert frames[0].t_ms == pytest.approx(0.0)
    assert frames[-1].x_mm == pytest.approx(300.0)
    assert frames[-1].t_ms == pytest.approx(1000.0)


def test_line_driver_interpolates_both_axes() -> None:
    frames = list(
        SyntheticHandDriver.line(
            start=(0.0, 100.0), end=(200.0, 300.0), duration_ms=100.0, hz=30.0
        ).frames()
    )
    midpoint = frames[len(frames) // 2]
    assert midpoint.x_mm == pytest.approx(100.0, abs=20.0)
    assert midpoint.y_mm == pytest.approx(200.0, abs=20.0)
    assert frames[-1].y_mm == pytest.approx(300.0)


def test_a_single_sample_line_is_its_endpoint() -> None:
    """max(1, ...) makes count == 1 reachable, and it must not divide by zero."""
    frames = list(
        SyntheticHandDriver.line(
            start=(0.0, 0.0), end=(5.0, 7.0), duration_ms=10.0, hz=30.0
        ).frames()
    )
    assert frames == [Fingertip(x_mm=5.0, y_mm=7.0, t_ms=10.0)]


def test_line_driver_timestamps_are_monotonic() -> None:
    frames = list(
        SyntheticHandDriver.line(
            start=(0.0, 0.0), end=(10.0, 10.0), duration_ms=500.0, hz=60.0
        ).frames()
    )
    times = [frame.t_ms for frame in frames]
    assert times == sorted(times)
    assert len(set(times)) == len(times)


def test_a_clock_offsets_the_driver_timeline() -> None:
    """Two drivers on one clock lay end to end without hand-computed offsets."""
    clock = SimClock()
    first = list(
        SyntheticHandDriver.line(
            start=(0.0, 0.0), end=(10.0, 0.0), duration_ms=100.0, hz=30.0, clock=clock
        ).frames()
    )
    clock.advance(100.0)
    second = list(
        SyntheticHandDriver.dwell(at=(10.0, 0.0), duration_ms=100.0, hz=30.0, clock=clock).frames()
    )
    assert first[0].t_ms == pytest.approx(0.0)
    assert first[-1].t_ms == pytest.approx(100.0)
    assert second[0].t_ms >= first[-1].t_ms
    assert second[-1].t_ms == pytest.approx(200.0)


def test_dwell_driver_stays_within_jitter_of_target() -> None:
    frames = list(
        SyntheticHandDriver.dwell(
            at=(150.0, 150.0), duration_ms=800.0, hz=30.0, jitter_mm=2.0
        ).frames()
    )
    assert len(frames) == 24
    for frame in frames:
        assert abs(frame.x_mm - 150.0) <= 2.0
        assert abs(frame.y_mm - 150.0) <= 2.0


def test_dwell_with_no_jitter_holds_exactly_still() -> None:
    frames = list(
        SyntheticHandDriver.dwell(at=(10.0, 20.0), duration_ms=100.0, hz=30.0).frames()
    )
    assert {(frame.x_mm, frame.y_mm) for frame in frames} == {(10.0, 20.0)}


def test_dwell_jitter_is_reproducible() -> None:
    """Deterministic simulation: same construction, same samples."""
    def samples() -> list[Fingertip]:
        return list(
            SyntheticHandDriver.dwell(
                at=(10.0, 10.0), duration_ms=100.0, hz=30.0, jitter_mm=1.0
            ).frames()
        )

    assert samples() == samples()


def test_a_different_seed_gives_different_jitter() -> None:
    """Separates 'seeding works' from 'jitter is silently zero'."""
    def samples(seed: int) -> list[Fingertip]:
        return list(
            SyntheticHandDriver.dwell(
                at=(10.0, 10.0), duration_ms=100.0, hz=30.0, jitter_mm=1.0, seed=seed
            ).frames()
        )

    assert samples(1) != samples(2)


def test_explicit_path_is_preserved() -> None:
    path = (Fingertip(x_mm=1.0, y_mm=2.0, t_ms=0.0), Fingertip(x_mm=3.0, y_mm=4.0, t_ms=33.0))
    assert list(SyntheticHandDriver(path).frames()) == list(path)


async def test_the_fast_loop_mutates_the_scene_each_iteration() -> None:
    context = ServerContext.create()
    before = context.scene_store.version
    await fast_loop(context, iterations=5)
    assert context.scene_store.version > before


async def test_the_fast_loop_records_end_to_end_latency_per_iteration() -> None:
    context = ServerContext.create()
    await fast_loop(context, iterations=10)
    assert len(context.recorder.samples("end_to_end")) == 10


async def test_the_fast_loop_draws_the_pointer_in_millimetres() -> None:
    context = ServerContext.create()
    await fast_loop(context, iterations=3)
    pointer = next(
        item for item in context.scene_store.scene.elements if item.id == "pointer"
    )
    assert pointer.kind == "ring"
    assert pointer.bounds.w_mm == POINTER_SIZE_MM
    assert pointer.bounds.h_mm == POINTER_SIZE_MM


async def test_the_pointer_carries_the_style_that_draws_it() -> None:
    """`kind` is not a rendering instruction: the client draws only from `style`.

    Without a style the pointer is a transparent 40x40 div, which every presence
    check in the browser suite still passes. The visible-ring assertion itself lives
    in renderer.spec.ts against the computed style; this guards the server half.
    """
    context = ServerContext.create()
    await fast_loop(context, iterations=1)
    pointer = next(item for item in context.scene_store.scene.elements if item.id == "pointer")
    assert "border" in pointer.style
    assert "border-radius" in pointer.style
    # Geometry must stay in `bounds`: the renderer refuses these keys by design.
    assert not {"position", "left", "top", "width", "height"} & set(pointer.style)


async def test_a_null_tip_source_leaves_the_scene_alone() -> None:
    """Real hand input is not wired yet; the fast loop must draw nothing, not guess."""
    context = ServerContext.create()
    await fast_loop(context, tips=NullTipSource(), iterations=5)
    assert context.scene_store.version == 0
    assert context.scene_store.scene.elements == ()


async def test_a_null_tip_source_records_no_end_to_end_sample() -> None:
    """An idle iteration must not be timed.

    Timing the tipless path made `end_to_end` read as met while the scene never
    changed: a sub-microsecond sample lies inside the 100 ms budget. No sample is
    the only honest reading, and LatencyBudget.check turns that into ok: false.
    """
    context = ServerContext.create()
    await fast_loop(context, tips=NullTipSource(), iterations=5)
    assert context.recorder.samples("end_to_end") == []


async def test_a_yielding_tip_source_records_one_end_to_end_sample_per_iteration() -> None:
    """The other direction: without this, deleting the timer entirely would pass."""
    context = ServerContext.create()
    source = LoopingTipSource(
        SyntheticHandDriver.line(start=(0.0, 0.0), end=(300.0, 0.0), duration_ms=200.0, hz=30.0)
    )
    await fast_loop(context, tips=source, iterations=6)
    samples = context.recorder.samples("end_to_end")
    assert len(samples) == 6
    # Bounded from both sides: a zero sample would mean the timer wrapped nothing.
    assert all(0.0 < sample < 100.0 for sample in samples)


async def test_the_fast_loop_broadcasts_only_when_the_scene_changed() -> None:
    context = ServerContext.create()
    socket = RecordingSocket()
    connection = context.surface_hub.add(socket, lambda: None)
    await context.surface_hub.send_state(connection, 0)
    sent_before = len(socket.frames)
    await fast_loop(context, iterations=4)
    assert len(socket.frames) > sent_before
    # A second run with the pointer already where it is must send nothing new.
    still = len(socket.frames)
    await fast_loop(context, tips=NullTipSource(), iterations=4)
    assert len(socket.frames) == still


async def test_the_loops_stop_cleanly_on_cancellation() -> None:
    context = ServerContext.create()
    task = asyncio.create_task(fast_loop(context))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_slow_perception_cycle_does_not_stall_the_fast_loop() -> None:
    """The reason for splitting. A coupled loop fails this; a split one passes."""
    context = ServerContext.create()

    async def slow_cycle(_: ServerContext) -> None:
        await asyncio.sleep(0.2)

    stamps: list[float] = []

    class StampingTips:
        def next_tip(self) -> Fingertip | None:
            stamps.append(time.perf_counter())
            return Fingertip(x_mm=float(len(stamps)), y_mm=0.0, t_ms=0.0)

    fast = asyncio.create_task(fast_loop(context, tips=StampingTips(), iterations=20))
    slow = asyncio.create_task(slow_loop(context, cycle=slow_cycle, iterations=2))
    await asyncio.gather(fast, slow)
    # `pairwise`, not `zip(stamps, stamps[1:], strict=True)`: ruff's RUF007 is on in
    # this tree and rejects the zip form. Same pairs, no length mismatch possible.
    gaps = [second - first for first, second in pairwise(stamps)]
    # The fast loop's period is 1/60 s. A coupled loop would show a gap of 200 ms;
    # a split one shows the period plus scheduler noise.
    assert max(gaps) < 0.1
    assert len(stamps) == 20


async def test_a_perception_cycle_changes_the_world() -> None:
    """The slow loop's whole body, driven once. Nothing else in the suite calls it.

    Asserts the world changed rather than that the call returned: with every
    exception swallowed, "it returned" is exactly what a total failure looks like.
    """
    context = context_with_camera(FakeCamera())
    assert list(context.world.objects.all()) == []
    await perception_cycle(context)
    detected = list(context.world.objects.all())
    assert len(detected) == 1
    # The white patch spans 100..200 x 80..160 of a 320x240 frame; its centre is
    # therefore just right of and just below the middle, in normalised coordinates.
    assert detected[0].position_2d is not None
    assert detected[0].position_2d[0] == pytest.approx(150.0 / 320.0, abs=0.02)
    assert detected[0].position_2d[1] == pytest.approx(120.0 / 240.0, abs=0.02)
    # A counter nothing reads is the defect this counter exists to expose.
    assert context.perception_failures == 0


async def test_a_failing_camera_is_swallowed_but_counted() -> None:
    """The loop must survive a broken frame, and must not do it silently."""
    context = context_with_camera(FakeCamera(failing=True))
    await perception_cycle(context)
    await perception_cycle(context)
    assert context.perception_failures == 2
    assert list(context.world.objects.all()) == []


async def test_the_perception_log_throttle_lives_on_the_context() -> None:
    """A process-wide global made test order decide which app logs."""
    assert not hasattr(perception_module, "_last_report")
    context = context_with_camera(FakeCamera())
    assert context.perception_last_report_s == 0.0
    await perception_cycle(context)
    assert context.perception_last_report_s > 0.0
    # A second context starts its own throttle, not the first one's.
    assert context_with_camera(FakeCamera()).perception_last_report_s == 0.0


def test_triangulate_live_hands_yields_nothing_without_a_calibrated_rig() -> None:
    """Its signature was three implicit `Any`s; this at least executes it.

    Multi-camera triangulation needs intrinsics and extrinsics for two cameras: with
    none installed the function must return no hands rather than raise. The
    triangulating path itself still has no test — it needs a calibrated rig, which is
    calibration work rather than Stage 0's.
    """
    camera = FakeCamera()
    context = context_with_camera(camera)
    observation = camera.get_observation()
    assert observation is not None
    assert triangulate_live_hands(context, {camera.id: []}, [observation]) == []


async def test_the_slow_loop_drives_perception_by_default() -> None:
    """`slow_loop` with no cycle argument must run the real perception cycle."""
    context = context_with_camera(FakeCamera())
    await slow_loop(context, iterations=1)
    assert len(list(context.world.objects.all())) == 1
    assert context.perception_failures == 0


async def test_a_non_zero_perception_failure_count_is_visible_over_http() -> None:
    """A camera failing every cycle must be observable from outside the process.

    Driven through the real `perception_cycle`, and asserted as the exact count, because
    the counter starts at 0: `>= 0` against a fresh app is satisfied by a hardcoded
    literal, which is no evidence that the route reads the counter at all.
    """
    context = context_with_camera(FakeCamera(failing=True))
    await perception_cycle(context)
    await perception_cycle(context)
    await perception_cycle(context)
    assert context.perception_failures == 3

    app = create_app(context)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/diagnostics/fusion")
        assert response.status_code == 200
        body = response.json()
        assert body["perception_failures"] == 3

    # And a second app with its own healthy context reports zero over the same route, so
    # the 3 above is this context's count and not a constant either way.
    healthy = context_with_camera(FakeCamera())
    await perception_cycle(healthy)
    healthy_app = create_app(healthy)
    async with AsyncClient(
        transport=ASGITransport(app=healthy_app), base_url="http://test"
    ) as client:
        healthy_body = (await client.get("/api/diagnostics/fusion")).json()
        assert healthy_body["perception_failures"] == 0


async def test_the_slow_loop_runs_its_cycle_once_per_iteration() -> None:
    context = ServerContext.create()
    calls: list[int] = []

    async def cycle(_: ServerContext) -> None:
        calls.append(len(calls))

    await slow_loop(context, cycle=cycle, iterations=3)
    assert calls == [0, 1, 2]


def test_the_simulated_tip_source_never_runs_dry() -> None:
    source = LoopingTipSource(
        SyntheticHandDriver.line(start=(0.0, 0.0), end=(300.0, 0.0), duration_ms=100.0, hz=30.0)
    )
    tips = [source.next_tip() for _ in range(20)]
    assert all(tip is not None for tip in tips)


def test_the_default_tip_source_is_inert_without_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real fingertip input is a later stage: outside simulation the loop draws nothing."""
    monkeypatch.setattr(settings, "simulation", False)
    assert isinstance(default_tip_source(), NullTipSource)
    monkeypatch.setattr(settings, "simulation", True)
    assert not isinstance(default_tip_source(), NullTipSource)


async def test_the_fast_loop_streams_a_changing_scene_not_a_single_frame() -> None:
    """A null tip source used to leave the whole Python suite green; this test fails on it."""
    context = ServerContext.create()
    tasks = start_loops(context)
    try:
        first = context.scene_store.version
        await asyncio.sleep(0.2)
        assert context.scene_store.version > first + 1, (
            f"scene advanced {context.scene_store.version - first} version(s) in 200 ms; "
            "the fast loop is not streaming"
        )
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
