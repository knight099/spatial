"""Stage 5.95 Task 2: a spoken turn's legs are measured, not assumed.

Stage 4 shipped an end-to-end spoken number that was a *budget* — nothing timed the
legs, so the figure in the plan was arithmetic over three guesses. This file is what
turns each of them into a sample.

Every assertion is bounded both sides. A recorder that was never called reports no
samples at all, so `len(samples) == 1` is what proves a stage really ran, and the upper
bound is what stops a stopped clock from passing.

The rig is the Stage 4 pipeline rig, deliberately: a real VAD, a real router, a real
gateway and a scripted transcriber. Writing a second set of fakes here would measure
the fakes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.listen_runtime import ListenRuntime
from core.listen.pipeline import DECIDE_STAGE, REPLY_STAGE, SPOKEN_STAGES, TRANSCRIBE_STAGE
from core.telemetry import STAGE0_BUDGETS, LatencyRecorder
from tests.test_stage4_pipeline import Rig
from tests.test_stage4_sop_skills import Desk


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(Desk(tmp_path), recorder=LatencyRecorder())


def test_a_spoken_turn_records_every_leg_once(rig: Rig) -> None:
    """Wake word, phrase, silence — the whole chain, through `ingest`."""
    assert rig.recorder is not None
    result = asyncio.run(rig.utter(wire_token=rig.desk.wire))
    assert result is not None, "the turn never closed, so nothing below proves anything"
    assert rig.pipeline.transcripts == 1
    for stage in SPOKEN_STAGES:
        samples = rig.recorder.samples(stage)
        assert len(samples) == 1, f"{stage} was not measured"
        assert 0.0 < samples[0] < 2_000.0, f"{stage} measured {samples[0]} ms"


def test_a_typed_turn_measures_the_two_legs_it_really_has(rig: Rig) -> None:
    """A typed turn was never transcribed, so it has no transcribe leg.

    `ingest_text` builds its own `Utterance` rather than calling `_transcribe` — that is
    the whole point of the typed path — so recording a `listen_transcribe` sample for it
    would be an invented measurement. The last assertion is what stops the first two
    from being satisfied by moving the timer somewhere it fits.
    """
    assert rig.recorder is not None
    asyncio.run(rig.pipeline.ingest_text("next step", rig.desk.wire, 2.0))
    for stage in (DECIDE_STAGE, REPLY_STAGE):
        samples = rig.recorder.samples(stage)
        assert len(samples) == 1, f"{stage} was not measured"
        assert 0.0 < samples[0] < 2_000.0, f"{stage} measured {samples[0]} ms"
    assert rig.recorder.samples(TRANSCRIBE_STAGE) == []


def test_a_transcriber_that_fails_still_costs_what_it_cost(tmp_path: Path) -> None:
    """An empty script exhausts, which is how a real engine reports it could not read
    the audio. The leg is still recorded, because the desk still waited — a leg that
    counted successes only would report a desk speeding up as its engine got worse."""
    recorder = LatencyRecorder()
    rig = Rig(Desk(tmp_path), script=(), recorder=recorder)
    assert asyncio.run(rig.utter(wire_token=rig.desk.wire)) is None
    assert rig.pipeline.transcripts == 0
    assert len(recorder.samples(TRANSCRIBE_STAGE)) == 1
    assert 0.0 < recorder.samples(TRANSCRIBE_STAGE)[0] < 2_000.0
    # It said so, so the reply leg ran; and it never decided anything, so that one did not.
    assert len(recorder.samples(REPLY_STAGE)) == 1
    assert recorder.samples(DECIDE_STAGE) == []


def test_the_legs_are_not_a_stage_zero_budget() -> None:
    """Two of the three wait on a model. A slow model does not make a slower desk
    acceptable, so `STAGE0_BUDGETS` keeps its seven rows and its seven values."""
    named = {budget.name for budget in STAGE0_BUDGETS}
    assert len(STAGE0_BUDGETS) == 7
    assert len(named) == 7
    for stage in SPOKEN_STAGES:
        assert stage not in named, stage
    # The paired positive: the tuple really is the desk's budget list, not an empty one
    # that every `not in` would satisfy.
    assert "end_to_end" in named
    assert "projector_update" in named


def test_the_state_route_publishes_each_leg_and_says_when_it_has_none() -> None:
    """A fresh desk has run no turns, so every leg reports `count == 0` and no number.

    `None` rather than `0.0` on purpose: a zero there is indistinguishable from an
    instant desk, and `LatencyRecorder.percentile` refuses an empty series anyway. The
    second half drives a real typed turn through the *same* context, so the counts moving
    is what proves the payload is reading the recorder the pipeline writes to and not a
    dictionary built once at import.
    """
    app = create_app()
    app.state.context.do = DoRuntime()
    app.state.context.listen = ListenRuntime()
    context: ServerContext = app.state.context
    with TestClient(app) as client:
        stages = client.get("/api/listen/state").json()["stages"]
        assert set(stages) == set(SPOKEN_STAGES)
        for stage in SPOKEN_STAGES:
            assert stages[stage] == {"count": 0, "p50_ms": None, "p95_ms": None}, stage
        pipeline = context.listen.pipeline
        assert pipeline is not None
        asyncio.run(pipeline.ingest_text("what step am i on", None, 1.0))
        after = client.get("/api/listen/state").json()["stages"]
    # Unarmed, so it never transcribed and it never reached a skill — but it decided that,
    # and it said so, which is exactly the two legs a typed turn has.
    assert after[TRANSCRIBE_STAGE]["count"] == 0
    for stage in (DECIDE_STAGE, REPLY_STAGE):
        assert after[stage]["count"] == 1, stage
        assert 0.0 < after[stage]["p50_ms"] < 2_000.0, stage
        assert after[stage]["p95_ms"] == after[stage]["p50_ms"]  # one sample, both ends


def test_the_three_stage_names_are_distinct_and_namespaced() -> None:
    assert len(set(SPOKEN_STAGES)) == 3
    assert all(stage.startswith("listen_") for stage in SPOKEN_STAGES)
