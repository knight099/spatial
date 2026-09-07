"""Stage 4 Task 8: the pipeline, and the six routes over it.

The frames are synthetic but the VAD is the real one: a 200 Hz tone is loud with a low
zero-crossing rate, which is what voiced speech looks like to `core.listen.vad`, and
silence closes the utterance only after the real hangover has run out. A fake detector
here would prove the wiring and nothing about the gate.

Two assertions are about what does not happen and are written to be able to fail.
`test_speech_before_the_wake_word_is_discarded` counts transcripts as well as gateway
calls, because a pipeline that never transcribed anything would satisfy the second
half on its own. And `test_listen_disabled_by_default` drives `perception_cycle` with
the setting off *and* on, so "the drain never runs" cannot pass by the drain being
broken.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.listen_runtime import ListenRuntime
from apps.spatial_server.perception import perception_cycle
from apps.spatial_server.routes import listen as listen_routes
from core.config import Settings, settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.do.registry import SkillRequest, SkillResult
from core.listen.buffer import RingBuffer
from core.listen.models import FRAME_SAMPLES, SAMPLE_RATE_HZ, AudioFrame, ListenState, Utterance
from core.listen.pipeline import ListenPipeline
from core.listen.repair import TurnLike
from core.listen.router import FastPathRouter, RouteOutcome, RouteResult
from core.listen.speak import RecordingSpeaker
from core.listen.stt import ScriptedSTT
from core.listen.vad import VoiceActivityDetector
from core.listen.wake import FakeWakeWord
from core.telemetry import LatencyRecorder
from tests.test_stage4_router import FakeStatus
from tests.test_stage4_sop_skills import Desk

SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"
CHEAP = 12
SERVER = Path(__file__).resolve().parent.parent / "apps" / "spatial_server"
# Speech frames, then enough silence to exhaust the VAD's eight-frame hangover.
SPEECH_FRAMES = 6
SILENCE_FRAMES = 12
PRE_WAKE_SECONDS = 3.0


def tone_frame(t_s: float) -> AudioFrame:
    """A 200 Hz tone: loud, and low enough in zero crossings to read as voiced."""
    start = round(t_s * SAMPLE_RATE_HZ)
    index = np.arange(start, start + FRAME_SAMPLES, dtype=np.float64)
    samples: NDArray[np.float32] = (
        0.35 * np.sin(2.0 * np.pi * 200.0 * index / SAMPLE_RATE_HZ)
    ).astype(np.float32)
    return AudioFrame(samples=samples, t_s=t_s)


def silent_frame(t_s: float) -> AudioFrame:
    return AudioFrame(samples=np.zeros(FRAME_SAMPLES, dtype=np.float32), t_s=t_s)


class ExecuteSpy:
    def __init__(self, desk: Desk) -> None:
        self._real = desk.gateway.execute
        self.calls: list[str] = []

    def __call__(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult:
        self.calls.append(request.skill)
        return self._real(wire_token, request, now_s)


class Rig:
    """A pipeline over a real VAD, a real router, and a real gateway."""

    def __init__(
        self,
        desk: Desk,
        *,
        script: tuple[str, ...] = ("next step",),
        wake_at: int = 0,
        recorder: LatencyRecorder | None = None,
    ) -> None:
        self.desk = desk
        self.states: list[ListenState] = []
        self.speaker = RecordingSpeaker()
        self.status = FakeStatus()
        self.stt = ScriptedSTT(script)
        self.buffer = RingBuffer()
        self.recorder = recorder
        router = FastPathRouter(desk.gateway, self.status, _NoControl())
        self.pipeline = ListenPipeline(
            self.buffer,
            VoiceActivityDetector(),
            FakeWakeWord(trigger_at_frame=wake_at),
            self.stt,
            router,
            None,
            self.speaker,
            on_state=self.states.append,
            recorder=recorder,
        )
        router.attach_control(self.pipeline)

    async def utter(
        self, *, wire_token: str | None, session_id: str | None = None, at_s: float = 1.0
    ) -> TurnLike | None:
        """One wake word, one phrase, then silence. Returns the closing result.

        It stops on the closing frame rather than draining the rest: closing an
        utterance resets the wake word, so a real caller's next frames start the next
        turn, and feeding them here would fold two turns into one assertion.
        """
        frames = [tone_frame(at_s)] * (SPEECH_FRAMES + 1)
        frames += [silent_frame(at_s)] * SILENCE_FRAMES
        for frame in frames:
            result = await self.pipeline.ingest(frame, wire_token, at_s, session_id=session_id)
            if result is not None:
                return result
        return None


class _NoControl:
    """Only alive between the router's construction and the pipeline's."""

    def stop(self) -> None: ...

    def cancel_turn(self) -> None: ...

    def mute(self) -> None: ...

    def unmute(self) -> None: ...

    def repeat(self) -> str | None:
        return None


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


@pytest.fixture
def do_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    return root


def fresh_context() -> ServerContext:
    """An app's context with both runtimes replaced, so no test inherits another's."""
    app = create_app()
    app.state.context.do = DoRuntime()
    app.state.context.listen = ListenRuntime()
    context: ServerContext = app.state.context
    return context


@pytest.fixture
def client(do_root: Path) -> Iterator[TestClient]:
    write_credential(
        settings.do_credentials_path, "ada", SECRET, Role.operator, iterations=CHEAP
    )
    app = create_app()
    app.state.context.do = DoRuntime()
    app.state.context.listen = ListenRuntime()
    with TestClient(app) as opened:
        yield opened


def sign_in(client: TestClient) -> dict[str, str]:
    response = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['session_id']}"}


def test_wake_word_then_phrase_produces_a_gateway_call(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    rig = Rig(desk)
    result = asyncio.run(rig.utter(wire_token=desk.wire))
    assert isinstance(result, RouteResult)
    assert result.outcome is RouteOutcome.fast_path
    assert spy.calls == ["sop.advance"]
    assert desk.run("sop.describe", 5.0)[2] == 1
    assert rig.speaker.spoken == ["Step 2 of 3: Torque to 38 Nm"]
    assert rig.pipeline.transcripts == 1


def test_speech_before_the_wake_word_is_discarded(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    # The wake word fires only after three seconds of speech have gone past.
    frames_before = round(PRE_WAKE_SECONDS * 1000 / 20)
    rig = Rig(desk, wake_at=frames_before)
    for index in range(frames_before):
        assert asyncio.run(rig.pipeline.ingest(tone_frame(index * 0.02), desk.wire, 1.0)) is None
    # Held and bounded: three seconds of speech, one second of buffer, nothing older.
    assert rig.buffer.filled_samples == rig.buffer.capacity_samples
    assert float(np.abs(rig.buffer.snapshot()).max()) > 0.1
    assert spy.calls == []
    assert rig.pipeline.transcripts == 0
    assert rig.stt.remaining == 1  # the scripted line is still unspent
    # The wake word fires on the next frame, and the held audio goes with it. Without
    # this the pre-wake seconds would be the first thing the transcriber ever saw.
    assert asyncio.run(rig.pipeline.ingest(tone_frame(PRE_WAKE_SECONDS), desk.wire, 1.0)) is None
    assert rig.pipeline.state is ListenState.armed
    assert rig.buffer.filled_samples == 0
    assert rig.buffer.snapshot().size == 0
    # And the gate opens: the same pipeline works once the wake word has fired.
    assert asyncio.run(rig.utter(wire_token=desk.wire)) is not None
    assert spy.calls == ["sop.advance"]


def test_state_transitions_are_observable(desk: Desk) -> None:
    rig = Rig(desk)
    asyncio.run(rig.utter(wire_token=desk.wire))
    assert rig.states == [
        ListenState.idle,
        ListenState.armed,
        ListenState.capturing,
        ListenState.thinking,
        ListenState.speaking,
        ListenState.idle,
    ]


def test_an_unarmed_desk_hears_but_does_not_act(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    rig = Rig(desk)
    result = asyncio.run(rig.utter(wire_token=None))
    assert isinstance(result, RouteResult)
    assert result.outcome is RouteOutcome.unarmed
    assert rig.pipeline.transcripts == 1  # it heard, and said so
    assert spy.calls == []
    assert desk.run("sop.describe", 5.0)[2] == 0
    assert "sign in" in (rig.speaker.last or "").casefold()


def test_arm_binds_the_calling_session_and_logout_clears_it(client: TestClient) -> None:
    headers = sign_in(client)
    armed = client.post("/api/listen/arm", headers=headers)
    assert armed.status_code == 200, armed.text
    assert armed.json()["armed"] is True
    runtime = client.app.state.context.listen  # type: ignore[attr-defined]
    assert runtime.armed_session_id is not None
    assert client.post("/api/do/logout", headers=headers).status_code == 200
    assert runtime.armed_session_id is None
    # A new session that has not armed cannot act, and the reply says why.
    again = sign_in(client)
    spoken = client.post("/api/listen/text", headers=again, json={"text": "next step"})
    assert spoken.status_code == 200, spoken.text
    assert spoken.json()["outcome"] == RouteOutcome.unarmed.value
    assert spoken.json()["acted"] is False


def test_listen_runtime_builds_without_a_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "do_token_secret", None)
    app = create_app()
    app.state.context.do = DoRuntime()
    app.state.context.listen = ListenRuntime()
    with TestClient(app) as client:
        state = client.get("/api/listen/state")
        assert state.status_code == 200
        assert "SPATIAL_DO_TOKEN_SECRET" in state.json()["error"]
        assert client.post("/api/listen/mute").status_code == 200
        assert client.get("/api/listen/state").json()["muted"] is True
        for path in ("/api/listen/text", "/api/listen/arm"):
            refused = client.post(path, json={"text": "stop"})
            assert refused.status_code == 503, path
    runtime = app.state.context.listen
    assert runtime.pipeline is not None  # control phrases still have somewhere to go


def test_text_endpoint_requires_a_session(client: TestClient) -> None:
    """401, not 503: this app has a gateway, so the missing thing is the session."""
    anonymous = client.post("/api/listen/text", json={"text": "next step"})
    assert anonymous.status_code == 401
    assert "Bearer" in anonymous.json()["detail"]
    assert client.post("/api/listen/arm").status_code == 401


def test_text_endpoint_uses_the_same_chain_as_speech(desk: Desk) -> None:
    rig = Rig(desk, script=("next step",))
    seen: list[Utterance] = []
    real = rig.pipeline._router.route  # the shared seam both paths must cross

    def spy(utterance: Utterance, wire_token: str | None, now_s: float) -> RouteResult:
        seen.append(utterance)
        return real(utterance, wire_token, now_s)

    rig.pipeline._router.route = spy  # type: ignore[method-assign]
    asyncio.run(rig.utter(wire_token=desk.wire))
    asyncio.run(rig.pipeline.ingest_text("next step", desk.wire, 2.0))
    assert len(seen) == 2
    spoken_first, typed_second = seen
    assert spoken_first.text == typed_second.text
    assert spoken_first.text.source is typed_second.text.source
    assert spoken_first.engine != typed_second.engine  # the only difference


def test_listen_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().listen_enabled is False
    context = fresh_context()
    frames = [tone_frame(0.0)]
    ingested: list[AudioFrame] = []

    async def spy(
        frame: AudioFrame,
        wire_token: str | None,
        now_s: float,
        *,
        session_id: str | None = None,
    ) -> None:
        ingested.append(frame)

    context.listen.ensure(context)
    assert context.listen.pipeline is not None
    monkeypatch.setattr(context.listen.pipeline, "ingest", spy)
    context.listen.frames = lambda: list(frames)
    asyncio.run(perception_cycle(context))
    assert ingested == []
    assert context.perception_failures == 0  # the cycle really ran
    # The other half: with the setting on, the same context does drain.
    monkeypatch.setattr(settings, "listen_enabled", True)
    asyncio.run(perception_cycle(context))
    assert len(ingested) == 1
    assert context.listen.frames_drained == 1


def test_the_pipeline_is_absent_from_the_fast_loop() -> None:
    tree = ast.parse((SERVER / "loops.py").read_text(encoding="utf-8"))
    fast = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name == "fast_loop"
    )
    body = ast.dump(fast)
    for forbidden in ("listen", "Listen", "drain_microphone"):
        assert forbidden not in body, forbidden
    # And the drain is where it belongs, so this is not passing by absence everywhere.
    assert "drain_microphone(context)" in (SERVER / "perception.py").read_text(encoding="utf-8")


def test_mute_survives_a_reconnect(client: TestClient) -> None:
    assert client.post("/api/listen/mute").json()["muted"] is True
    app = client.app
    with TestClient(app) as reconnected:
        assert reconnected.get("/api/listen/state").json()["muted"] is True
        assert reconnected.post("/api/listen/unmute").json()["muted"] is False
        assert reconnected.get("/api/listen/state").json()["state"] == ListenState.idle.value


def test_no_audio_reaches_a_route(client: TestClient) -> None:
    for name, function in vars(listen_routes).items():
        if not name.startswith("listen_") or not callable(function):
            continue
        for parameter in inspect.signature(function).parameters.values():
            annotation = str(parameter.annotation)
            for forbidden in ("bytes", "UploadFile", "bytearray", "ndarray", "AudioFrame"):
                assert forbidden not in annotation, f"{name}({parameter.name})"
    headers = sign_in(client)
    client.post("/api/listen/arm", headers=headers)
    typed = client.post("/api/listen/text", headers=headers, json={"text": "is it calibrated"})
    assert typed.status_code == 200, typed.text
    assert isinstance(typed.json()["spoken_reply"], str)
    # A body that is not JSON text is refused rather than interpreted as samples.
    raw = client.post(
        "/api/listen/text",
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=b"\x00\x01\x02",
    )
    assert raw.status_code == 422
