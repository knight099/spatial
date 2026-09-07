"""Stage 5.8 Task 5: the advisor on the slow loop, and where its answer lands.

Everything here is about containment rather than capability. A vision advisor is a thing that
takes hundreds of milliseconds, sometimes fails, and is occasionally confidently wrong, so the
questions worth testing are: how often is it asked, what happens when it does not answer, and
can what it said ever be mistaken for something the desk measured.

Two traps this file is written against:

- **A test that only ever sees an empty understanding asserts nothing.** Every case below has a
  paired case where the model really did report something, because "no things" is the value a
  never-called advisor produces.
- **An elapsed-time assertion bounded on one side asserts an initialiser.** The slow-model test
  bounds the cycle from above *and* below: above, so the loop was not held; below, so the timeout
  was really waited on rather than the provider never being called at all.
"""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path

import pytest

from apps.spatial_server.advisor_runtime import (
    NEVER_ASKED_S,
    AdvisorRuntime,
    advisor_provider,
    refresh_understanding,
)
from apps.spatial_server.context import ServerContext
from apps.spatial_server.main import app
from core.calibration.models import PlanarCalibration
from core.config import settings
from core.desk_sense.normalize import NormalizedFrame
from core.do.untrusted import UntrustedSource, UntrustedText
from core.surface.scene import RectMM
from core.world.models import WorldObject
from core.world.understanding import PerceivedThing, SceneUnderstanding
from providers.vision.understanding import refusal
from tests.test_stage5_5_base import calibration, frame

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"


def thing(label: str = "bolt", *, x_mm: float = 100.0) -> PerceivedThing:
    return PerceivedThing(
        label=UntrustedText(value=label, source=UntrustedSource.vision_model),
        bounds_mm=RectMM(x_mm=x_mm, y_mm=50.0, w_mm=40.0, h_mm=25.0),
        confidence=0.8,
        provider="fake",
        observed_at_s=1.0,
        reliable_fraction=1.0,
    )


class FakeAdvisor:
    """A `SceneUnderstandingProvider` that counts how often it was asked."""

    name = "fake"

    def __init__(
        self, *, things: tuple[PerceivedThing, ...] = (), sleep_s: float = 0.0, raises: bool = False
    ) -> None:
        self._things = things
        self._sleep_s = sleep_s
        self._raises = raises
        self.asked = 0

    async def understand(
        self, frame: NormalizedFrame, calibration: PlanarCalibration
    ) -> SceneUnderstanding:
        self.asked += 1
        if self._sleep_s:
            await asyncio.sleep(self._sleep_s)
        if self._raises:
            raise RuntimeError("the endpoint hung up")
        return SceneUnderstanding(
            things=self._things, provider=self.name, observed_at_s=1.0, latency_ms=12.0
        )


def desk(provider: FakeAdvisor | None = None) -> ServerContext:
    context = ServerContext.create()
    if provider is not None:
        context.advisor = AdvisorRuntime(provider=provider)
    return context


async def ask(context: ServerContext) -> None:
    await refresh_understanding(context, frame=frame(), calibration=calibration())


def test_the_advisor_never_runs_in_the_fast_loop() -> None:
    """`loops.py` does not name it; `perception.py` does. The precedent is Stage 5's guidance."""
    loop_names: set[str] = set()
    for node in ast.walk(ast.parse((SERVER / "loops.py").read_text())):
        if isinstance(node, ast.Name):
            loop_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            loop_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            loop_names.add(node.module)
            loop_names.update(alias.name for alias in node.names)
    for forbidden in ("refresh_understanding", "advisor", "advisor_runtime", "understanding"):
        assert forbidden not in loop_names, forbidden
    # Paired positive over the same walk: the loop does call the cycle that owns the advisor, so
    # a parse that found nothing at all could not satisfy the assertions above.
    assert "perception_cycle" in loop_names
    assert "apps.spatial_server.perception" in loop_names

    perception = (SERVER / "perception.py").read_text()
    called = [
        node
        for node in ast.walk(ast.parse(perception))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "refresh_understanding"
    ]
    assert len(called) == 1
    # Where it comes from, asked of the tree rather than of the file's text: Stage 5.95 added
    # `draw_understanding` to the same import line, and a substring match on the old spelling
    # failed for a reason that had nothing to do with what this test is about.
    imported = {
        alias.name
        for node in ast.walk(ast.parse(perception))
        if isinstance(node, ast.ImportFrom)
        and node.module == "apps.spatial_server.advisor_runtime"
        for alias in node.names
    }
    assert "refresh_understanding" in imported


async def test_the_cadence_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ten perception cycles inside 200 ms, a cadence of a second, one question asked."""
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 1.0)
    provider = FakeAdvisor(things=(thing(),))
    context = desk(provider)
    assert context.advisor.last_asked_s == NEVER_ASKED_S

    started = time.perf_counter()
    for _ in range(10):
        await ask(context)
        await asyncio.sleep(0.02)
    elapsed_s = time.perf_counter() - started

    # Both sides: the ten cycles really happened, and they fitted inside the cadence, so
    # "asked once" is a rate limit rather than a loop that ran once.
    assert 0.2 <= elapsed_s < 1.0
    assert provider.asked == 1
    assert context.advisor.calls == 1
    assert context.advisor.failures == 0
    assert context.advisor.last_asked_s > NEVER_ASKED_S
    understanding = context.world.understanding
    assert understanding is not None
    assert len(understanding.things) == 1

    # And the paired positive for the rate limit itself: past the cadence it asks again.
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 0.0)
    await ask(context)
    assert provider.asked == 2


async def test_a_slow_model_does_not_hold_the_perception_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that would take five seconds costs the cycle the timeout and nothing more."""
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 0.0)
    monkeypatch.setattr(settings, "vision_advisor_timeout_s", 0.05)
    provider = FakeAdvisor(things=(thing(),), sleep_s=5.0)
    context = desk(provider)

    started = time.perf_counter()
    await ask(context)
    elapsed_s = time.perf_counter() - started

    # Above the timeout, so the call really was made and really was waited on; well under the
    # five seconds the provider wanted, so the loop was not held.
    assert 0.05 <= elapsed_s < 1.0
    assert provider.asked == 1
    assert context.advisor.failures == 1
    understanding = context.world.understanding
    assert understanding is not None
    assert understanding.refusal is not None
    assert "timed out" in understanding.refusal
    # A refusal carries no things, so a timeout cannot be read as a clear desk.
    assert understanding.things == ()

    # Paired positive: the same desk, a provider that answers, and the cycle is quick.
    fast = FakeAdvisor(things=(thing(), thing("nut", x_mm=300.0)))
    context.advisor.provider = fast
    started = time.perf_counter()
    await ask(context)
    assert time.perf_counter() - started < 0.05
    after = context.world.understanding
    assert after is not None
    assert after.refusal is None
    assert len(after.things) == 2
    assert context.advisor.failures == 1


async def test_a_failing_provider_increments_the_counter_and_the_desk_keeps_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising advisor is counted and published, and the next cycle still observes."""
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 0.0)
    broken = FakeAdvisor(raises=True)
    context = desk(broken)

    await ask(context)
    await ask(context)

    assert broken.asked == 2
    assert context.advisor.calls == 2
    assert context.advisor.failures == 2
    failed = context.world.understanding
    assert failed is not None
    assert failed.refusal == "advisor raised RuntimeError"
    assert failed.things == ()

    # The next cycle, with the advisor working again: the understanding is replaced and the
    # failure count keeps what happened rather than being reset by a success.
    context.advisor.provider = FakeAdvisor(things=(thing(),))
    await ask(context)
    recovered = context.world.understanding
    assert recovered is not None
    assert recovered.refusal is None
    assert len(recovered.things) == 1
    assert context.advisor.failures == 2
    assert context.advisor.calls == 3

    # And nothing to show the model is a skip, not a call: counted separately, because "the
    # camera saw nothing" and "the model answered nothing" are different facts.
    await refresh_understanding(context, frame=None, calibration=calibration())
    assert context.advisor.skipped == 1
    assert context.advisor.calls == 3
    skipped = context.world.understanding
    assert skipped is not None
    assert skipped.refusal is not None
    assert "no normalized frame" in skipped.refusal


async def test_the_understanding_reaches_the_world_as_advisory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The things land on the world, in a slot no calibrated observation is ever read from."""
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 0.0)
    context = desk(FakeAdvisor(things=(thing(), thing("nut", x_mm=300.0))))
    context.world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))

    await ask(context)

    understanding = context.world.understanding
    assert understanding is not None
    assert len(understanding.things) == 2
    # The advisor added nothing to the registry the world model is read from: exactly the one
    # object that was measured, and it is a `WorldObject`.
    objects = list(context.world.objects.all())
    assert len(objects) == 1
    assert isinstance(objects[0], WorldObject)
    assert context.world.objects.find("bolt") == []
    # Distinguishable by type, not by convention: a `PerceivedThing` is not a `WorldObject` and
    # has none of the fields the world model decides anything from.
    for perceived in understanding.things:
        assert not isinstance(perceived, WorldObject)
        assert not hasattr(perceived, "visibility")
        assert not hasattr(perceived, "identity")
        # And its label still cannot be interpolated anywhere, on the world or off it.
        with pytest.raises(TypeError):
            _ = f"{perceived.label}"
    assert understanding.things[0].label.as_display_text() == "bolt"

    # The runtime holds no second copy: one understanding, one holder, so the route and the
    # world cannot disagree about what the model said.
    assert not hasattr(context.advisor, "understanding")


def test_the_route_is_a_read() -> None:
    """One path, one verb. A detection reaching the desk is a skill, so there is no POST."""
    from apps.spatial_server.app import create_app

    actual = {
        (getattr(route, "path", ""), method)
        for route in create_app().routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    understanding_routes = {
        (path, verb) for path, verb in actual if path.startswith("/api/understanding")
    }
    assert understanding_routes == {("/api/understanding/state", "GET")}
    for verb in ("POST", "PUT", "PATCH", "DELETE"):
        assert ("/api/understanding/state", verb) not in actual
    assert ("/api/understanding/things", "POST") not in actual


def test_the_state_route_shows_the_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured advisor that failed says why, rather than reading as an empty desk."""
    from fastapi.testclient import TestClient

    context: ServerContext = app.state.context
    monkeypatch.setattr(settings, "vision_advisor", "remote")
    monkeypatch.setattr(context, "advisor", AdvisorRuntime(calls=3, failures=2, skipped=1))
    monkeypatch.setattr(
        context.world,
        "understanding",
        refusal("remote", "advisor timed out after 2s", now_s=5.0, latency_ms=2000.0),
    )

    with TestClient(app) as client:
        payload = client.get("/api/understanding/state").json()
    assert payload["configured"] is True
    assert payload["advisor"] == "remote"
    assert payload["asked"] is True
    assert payload["refusal"] == "advisor timed out after 2s"
    assert payload["things"] == []
    assert payload["calls"] == 3
    assert payload["failures"] == 2
    assert payload["skipped"] == 1
    assert payload["latency_ms"] == 2000.0

    # Paired positive: the same route, an advisor that answered. The thing is rendered, its
    # label is named as model-sourced, and there is no refusal to confuse it with.
    monkeypatch.setattr(
        context.world,
        "understanding",
        SceneUnderstanding(
            things=(thing(),), provider="remote", observed_at_s=6.0, latency_ms=140.0
        ),
    )
    with TestClient(app) as client:
        answered = client.get("/api/understanding/state").json()
    assert answered["refusal"] is None
    assert len(answered["things"]) == 1
    assert answered["things"][0]["label"] == "bolt"
    assert answered["things"][0]["label_source"] == UntrustedSource.vision_model.value
    assert answered["things"][0]["bounds_mm"]["x_mm"] == 100.0
    assert answered["things"][0]["confidence"] == 0.8
    assert answered["latency_ms"] == 140.0


async def test_no_provider_configured_asks_nobody_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default desk: `advisor_provider` builds nothing and the world stays untouched."""
    monkeypatch.setattr(settings, "vision_advisor", "")
    monkeypatch.setattr(settings, "vision_advisor_interval_s", 0.0)
    context = desk()

    assert advisor_provider(context) is None
    for _ in range(3):
        await ask(context)
    assert context.world.understanding is None
    assert context.advisor.calls == 0
    assert context.advisor.skipped == 0
    # Not even the cadence clock moved: an unconfigured desk does no advisor work at all.
    assert context.advisor.last_asked_s == NEVER_ASKED_S

    # Paired positive: with a provider installed, the same three cycles do reach it.
    context.advisor.provider = FakeAdvisor(things=(thing(),))
    for _ in range(3):
        await ask(context)
    assert context.advisor.calls == 3
