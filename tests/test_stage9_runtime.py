"""Stage 9 Task 6 — the runtime on the slow loop, and the two reads over it.

The trap this file is written against is the one a disabled feature always sets: every counter
on `AgentRuntime` starts at zero, and a runtime that was never wired reads exactly like a
runtime that correctly declined to do anything. So every "it did nothing" assertion below is
paired with the same three cycles under a desk that *did* change, and the turn counts are exact
rather than bounded from one side.

The second trap is the phase percentiles. A phase nobody has run must publish `None`, because a
`0.0` would read as a desk that thought instantly — and `0.0` is what a naive
`recorder.percentile(...) if ... else 0.0` produces for every phase of every desk forever.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.spatial_server.agent_runtime import (
    DISABLED,
    NO_GATEWAY,
    PHASE_STAGES,
    AgentRuntime,
    agent_phases,
    agent_suppressed,
    refresh_agent,
)
from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from core.agent.loop import PLAN_STAGE, LoopOutcome
from core.agent.triggers import Trigger, TriggerKind
from core.config import settings
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.world.models import WorldObject

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"
ROUTES = SERVER / "routes"

#: The Phase-4 scene-agent surface that already occupied `/api/agent/*` before this stage, and
#: which the dashboard still calls. Pinned by path so a sixth mutating route cannot appear
#: unnoticed under the same prefix as Stage 9's two reads.
LEGACY_MUTATING = {
    ("/api/agent/observe", "POST"),
    ("/api/agent/plan", "POST"),
    ("/api/agent/application", "POST"),
    ("/api/agent/approve", "POST"),
    ("/api/agent/layout/{calibration_id}/restore", "POST"),
    ("/api/agent", "DELETE"),
}

STAGE9_ROUTES = {("/api/agent/state", "GET"), ("/api/agent/context", "GET")}


class _DeskSense:
    """The `DeskSource` seam, held where `ServerContext`'s `cached_property` would cache it.

    Set through `context.__dict__` deliberately: the real `DeskSenseService` needs the camera's
    resolution, which opens the camera, and `refresh_agent` reads the cache rather than the
    property for exactly that reason.
    """

    def __init__(self, state: DeskSenseState) -> None:
        self.state = state


def _desk_state() -> DeskSenseState:
    return DeskSenseState(
        desk_id=settings.desk_id,
        calibration_id="cal-1",
        accuracy=CalibrationAccuracy(rms_mm=1.0, p95_mm=2.0, inlier_count=30, sample_count=35),
        scale_source=ScaleSource.assumed,
        regions=(
            SurfaceRegion(
                id="cell-0", bounds_m=(0.0, 0.0, 0.1, 0.1), occupancy=Occupancy.free, legibility=0.8
            ),
            SurfaceRegion(
                id="cell-1",
                bounds_m=(0.1, 0.0, 0.1, 0.1),
                occupancy=Occupancy.unknown,
                legibility=0.2,
            ),
        ),
        drift_score=0.25,
    )


def _object(object_id: str, *, x_mm: float = 120.0) -> WorldObject:
    return WorldObject(
        id=object_id,
        label="bracket",
        confidence=0.9,
        position_2d=(x_mm, 80.0),
        dimensions_2d=(30.0, 15.0),
    )


class Runner:
    """A turn that records what it was given, and how many turns were in flight when it ran."""

    def __init__(self, *, raises: int = 0) -> None:
        self.calls: list[Trigger] = []
        self.concurrency: list[int] = []
        self.raises = raises
        self.runtime: AgentRuntime | None = None

    async def __call__(self, trigger: Trigger, context: object) -> LoopOutcome:
        self.calls.append(trigger)
        if self.runtime is not None:
            self.concurrency.append(self.runtime.in_flight)
        # A real turn awaits a model, so this one yields: a runtime that started two turns at
        # once would interleave here, and `concurrency` would record a 2.
        await asyncio.sleep(0)
        if len(self.calls) <= self.raises:
            raise RuntimeError("the model endpoint is not there")
        return LoopOutcome.completed


def desk(*, enabled: bool, runner: Runner | None, monkeypatch: pytest.MonkeyPatch) -> ServerContext:
    context = ServerContext.create()
    monkeypatch.setattr(settings, "agent_runtime_enabled", enabled)
    if runner is not None:
        context.agent.runner = runner
        runner.runtime = context.agent
    return context


async def cycles(context: ServerContext, count: int, *, changing: bool) -> None:
    """`count` perception cycles' worth of `refresh_agent`, on a desk that does or does not move."""
    for index in range(count):
        if changing:
            context.world.objects.upsert(_object(f"obj-{index:03d}"))
        await refresh_agent(context, now_s=float(index))


def test_the_runtime_never_runs_in_the_fast_loop() -> None:
    """`loops.py` does not name it; `perception.py` calls it exactly once."""
    loop_names: set[str] = set()
    for node in ast.walk(ast.parse((SERVER / "loops.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            loop_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            loop_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            loop_names.add(node.module)
            loop_names.update(alias.name for alias in node.names)
    for forbidden in ("refresh_agent", "agent", "agent_runtime", "AgentLoop", "AgentRuntime"):
        assert forbidden not in loop_names, forbidden
    # Paired positive over the same walk: the loop does call the cycle that owns the agent, so a
    # parse that found nothing at all could not satisfy the assertions above.
    assert "perception_cycle" in loop_names
    assert "apps.spatial_server.perception" in loop_names

    perception = ast.parse((SERVER / "perception.py").read_text(encoding="utf-8"))
    called = [
        node
        for node in ast.walk(perception)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "refresh_agent"
    ]
    assert len(called) == 1
    imported = {
        alias.name
        for node in ast.walk(perception)
        if isinstance(node, ast.ImportFrom)
        and node.module == "apps.spatial_server.agent_runtime"
        for alias in node.names
    }
    assert imported == {"refresh_agent"}


def test_a_desk_with_the_runtime_off_asks_nobody_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    quiet_runner = Runner()
    off = desk(enabled=False, runner=quiet_runner, monkeypatch=monkeypatch)
    asyncio.run(cycles(off, 3, changing=True))

    assert quiet_runner.calls == []
    assert off.agent.contexts == 0
    assert off.agent.turns == 0
    assert off.agent.triggers_seen == 0
    # The detector's own clock is untouched, which is what says no context was even assembled:
    # a runtime that assembled and then declined would have compared three times.
    assert off.agent.detector.cycles == 0
    assert off.agent.versioner.version == 0
    assert off.agent.last_context is None
    assert off.agent.unavailable == DISABLED
    # Every phase is `None`, not `0.0`.
    assert agent_phases(off) == {stage: None for stage in PHASE_STAGES}
    assert len(PHASE_STAGES) == 4

    # Paired positive: the same three cycles on the same changing desk, enabled.
    loud_runner = Runner()
    on = desk(enabled=True, runner=loud_runner, monkeypatch=monkeypatch)
    asyncio.run(cycles(on, 3, changing=True))

    assert on.agent.contexts == 3
    assert on.agent.detector.cycles == 2
    # The first cycle has nothing to compare against, so two of the three woke a turn.
    assert len(loud_runner.calls) == 2
    assert on.agent.turns == 2
    assert on.agent.failures == 0
    assert on.agent.unstarted == 0
    assert on.agent.last_outcome is LoopOutcome.completed
    assert {trigger.kind for trigger in loud_runner.calls} == {TriggerKind.thing_appeared}
    assert on.agent.versioner.version == 2

    # And a desk that is enabled but has nothing to run a turn with says which half is missing.
    bare = desk(enabled=True, runner=None, monkeypatch=monkeypatch)
    asyncio.run(cycles(bare, 3, changing=True))
    assert bare.agent.contexts == 3
    assert bare.agent.turns == 0
    assert bare.agent.unstarted == 2
    assert bare.agent.unavailable == NO_GATEWAY


def test_the_two_routes_are_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    # This app's own context, never the process-wide one from `main`: these tests put an object
    # on the world and a state on Desk Sense, and a shared world would make another suite's
    # assertions depend on test order — which is the thing `ServerContext` exists to prevent.
    context = ServerContext.create()
    app = create_app(context)
    actual = {
        (route.path, method)
        for route in app.routes
        if isinstance(route, __import__("fastapi").routing.APIRoute)
        for method in route.methods
    }
    agent_paths = {(path, method) for path, method in actual if path.startswith("/api/agent")}
    assert STAGE9_ROUTES <= agent_paths
    for path, _ in STAGE9_ROUTES:
        methods = {method for candidate, method in actual if candidate == path}
        assert methods == {"GET"}, (path, methods)

    # No mutating verb at either Stage 9 path, and the legacy Phase-4 surface is exactly the six
    # this stage inherited — a seventh would have to be added here deliberately.
    mutating = {
        (path, method)
        for path, method in agent_paths
        if method in {"POST", "PUT", "PATCH", "DELETE"}
    }
    assert mutating == LEGACY_MUTATING
    assert not any(path in {"/api/agent/state", "/api/agent/context"} for path, _ in mutating)

    # The module this stage added declares no mutating decorator at all.
    module = ast.parse((ROUTES / "agent_state.py").read_text(encoding="utf-8"))
    verbs = {
        node.func.attr
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "router"
    }
    assert verbs == {"get"}

    # Both are in the server suite's exact inventory, so a third `/api/agent/*` read would fail
    # there rather than pass quietly here.
    inventory = (REPO / "tests" / "test_server.py").read_text(encoding="utf-8")
    assert '("/api/agent/state", "GET")' in inventory
    assert '("/api/agent/context", "GET")' in inventory

    # And what the state route publishes: `None` per phase until something ran, a float after.
    with TestClient(app) as client:
        payload = client.get("/api/agent/state").json()
        assert payload["enabled"] is False
        assert payload["phases_p95_ms"] == {stage: None for stage in PHASE_STAGES}
        assert payload["suppressed"] == {kind.value: 0 for kind in TriggerKind}
        assert len(payload["suppressed"]) == len(TriggerKind) == 12
        context.recorder.record(PLAN_STAGE, 812.5)
        measured = client.get("/api/agent/state").json()["phases_p95_ms"]
        assert measured[PLAN_STAGE] == pytest.approx(812.5)
        assert 0.0 < measured[PLAN_STAGE] < 100_000.0
        assert measured["agent_act"] is None


def test_the_context_route_never_publishes_a_secret_or_a_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = ServerContext.create()
    app = create_app(context)
    monkeypatch.setattr(settings, "agent_runtime_enabled", True)
    context.world.objects.upsert(_object("obj-visible"))
    # Desk Sense as the perception cycle leaves it, so the regions in the payload are the
    # desk's own answer rather than the empty default a never-observed desk publishes.
    monkeypatch.setitem(context.__dict__, "desk_sense", _DeskSense(_desk_state()))

    with TestClient(app) as client:
        before = client.get("/api/agent/context").json()
        assert before == {"assembled": False, "enabled": True}
        asyncio.run(refresh_agent(context, now_s=5.0))
        payload = client.get("/api/agent/context").json()

    assert payload["assembled"] is True
    body = json.dumps(payload)
    for forbidden in (
        "secret",
        "token",
        "signature",
        "licence",
        "license",
        "password",
        "data:image",
        "base64",
        str(REPO),
    ):
        assert forbidden not in body.lower(), forbidden

    def strings(value: object) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [item for child in value.values() for item in strings(child)]
        if isinstance(value, list):
            return [item for child in value for item in strings(child)]
        return []

    found = strings(payload)
    assert found, payload
    for text in found:
        # No absolute path, and nothing long enough to be an encoded frame: the longest string a
        # `SpatialContext` may carry is a truncated label or memory, both capped in `context.py`.
        assert not text.startswith("/"), text
        assert len(text) <= 400, text[:60]

    # Paired positive: it really does hold the desk and the things, so the absences above are
    # absences from a populated payload rather than from an empty one.
    assembled = payload["context"]
    assert assembled["workspace"]["desk_id"] == settings.desk_id
    assert assembled["workspace"]["unknown_regions"] == ["cell-1"]
    assert assembled["workspace"]["clear_regions"] == ["cell-0"]
    assert [thing["id"] for thing in assembled["things"]] == ["obj-visible"]
    assert assembled["things"][0]["position_mm"] == [120.0, 80.0]
    assert assembled["context_version"] == 0
    assert assembled["observed_at_s"] == pytest.approx(5.0)


def test_one_turn_per_cycle_at_most(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    context = desk(enabled=True, runner=runner, monkeypatch=monkeypatch)
    # One baseline cycle with nothing to compare against, then ten cycles that each change.
    asyncio.run(cycles(context, 1, changing=False))
    assert context.agent.turns == 0

    async def ten() -> None:
        for index in range(10):
            context.world.objects.upsert(_object(f"moving-{index:03d}"))
            await refresh_agent(context, now_s=float(index))

    asyncio.run(ten())

    assert len(runner.calls) == 10
    assert context.agent.turns == 10
    # Never two at once, measured inside the turn rather than inferred from the counter.
    assert runner.concurrency == [1] * 10
    assert context.agent.max_concurrent == 1
    assert context.agent.in_flight == 0
    assert context.agent.unstarted == 0
    # Ten cycles produced ten triggers and no more: one per cycle, not one per changed thing.
    assert context.agent.triggers_seen == 10


def test_a_failing_turn_is_counted_and_the_desk_keeps_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = Runner(raises=1)
    context = desk(enabled=True, runner=runner, monkeypatch=monkeypatch)
    asyncio.run(cycles(context, 3, changing=True))

    assert len(runner.calls) == 2
    assert context.agent.turns == 2
    assert context.agent.failures == 1
    # The turn that raised left nothing behind: no outcome from it, and the second turn's
    # outcome is the one on record.
    assert context.agent.last_outcome is LoopOutcome.completed
    assert context.agent.in_flight == 0
    # And the desk kept perceiving: three contexts assembled, two comparisons made.
    assert context.agent.contexts == 3
    assert context.agent.detector.cycles == 2
    assert agent_suppressed(context)[TriggerKind.thing_moved.value] == 0
