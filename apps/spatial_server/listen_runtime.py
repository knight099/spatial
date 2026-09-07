"""Composing the listener for this server, and the seam a microphone plugs into.

This lives outside `context.py` for the reason `do_runtime.py` does: that file is at
its 400-line limit, and a pipeline needs seven collaborators. The context keeps one
field, `listen`.

Two things are deliberately absent. There is **no microphone driver** — this desk has
none, so `frames` is a seam the way `desk_capture` is, and with nothing plugged in the
drain does nothing rather than pretending. And the runtime holds **no authority of its
own**: a turn borrows the session an operator armed, minting a fresh wire token per
turn through `DoGateway.issue_token`. Unarmed, the router refuses and says why.

A desk with no gateway still builds a pipeline. "Stop", "mute" and the status
questions are desk-local, and they are the phrases that matter most when something is
wrong — refusing them because nobody has signed in would be exactly backwards.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.pilot_runtime import pilot_sink
from apps.spatial_server.proactive_accept import offer_answers
from core.config import Settings, settings
from core.do.gateway import DoGateway, monotonic_s
from core.do.session import SessionExpired
from core.do.tokens import InvalidToken
from core.listen.agent import AgentLimits, BoundedAgent
from core.listen.buffer import RingBuffer
from core.listen.models import AudioFrame, ListenState
from core.listen.notice import SceneStorePresenter
from core.listen.pipeline import ListenPipeline
from core.listen.repair import RepairPolicy
from core.listen.router import FastPathRouter, StatusUnavailable
from core.listen.speak import LocalSpeaker, RecordingSpeaker, Speaker, SpeakerUnavailable
from core.listen.stt import LocalSTT, ScriptedSTT, SpeechToText, STTUnavailable
from core.listen.vad import VoiceActivityDetector
from core.listen.wake import FakeWakeWord, KeywordWakeWord, WakeWordDetector, WakeWordUnavailable
from devices.microphones.local import LocalMicrophone, MicrophoneUnavailable
from providers.language.base import LanguageModel

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext

logger = logging.getLogger(LOGGER_NAME)

STATES_KEPT = 20
NO_DESK_STATE = "I have not looked at the desk yet, so I cannot tell you."
NOT_CALIBRATED = "The desk is not calibrated, so I cannot measure anything."


class DeskStatusReader:
    """`StatusReader` over the state Desk Sense already owns.

    Reading the desk's own state is not acting on the host, so there is no capability
    here — but there is a refusal: with no observation yet, saying "everything is
    fine" would be the most expensive kind of wrong answer.
    """

    def __init__(self, context: ServerContext) -> None:
        self._context = context

    def calibration_summary(self) -> str:
        state = self._context.desk_sense.state
        if state is None:
            raise StatusUnavailable(NO_DESK_STATE)
        if state.needs_recalibration:
            return (
                f"Calibration has drifted by {state.drift_score:.1f} millimetres. "
                "I need to recalibrate before I can point at anything precisely."
            )
        return (
            f"Calibration holds: {state.accuracy.p95_mm:.1f} millimetres at the "
            f"95th percentile, from {state.accuracy.inlier_count} points."
        )

    def problem_summary(self) -> str:
        state = self._context.desk_sense.state
        problems: list[str] = []
        if state is None:
            problems.append("I have no view of the desk yet")
        elif state.needs_recalibration:
            problems.append("the calibration has drifted")
        if self._context.perception_failures:
            problems.append(f"{self._context.perception_failures} perception cycles failed")
        if self._context.desk_observation_skips:
            problems.append(
                f"{self._context.desk_observation_skips} desk observations were skipped"
            )
        if not problems:
            return "Nothing is wrong that I can see."
        return "Problems: " + "; ".join(problems) + "."

    def accuracy_summary(self) -> str:
        state = self._context.desk_sense.state
        if state is None:
            raise StatusUnavailable(NOT_CALIBRATED)
        return (
            f"Measurements are good to about {state.accuracy.p95_mm:.1f} millimetres, "
            f"scaled from {state.scale_source.value}."
        )


def build_stt(config: Settings) -> tuple[SpeechToText, str]:
    """A local engine when one is configured, and a truthful refusal otherwise."""
    path = config.listen_stt_model_path
    if path is None:
        return ScriptedSTT(()), "No speech model configured; POST /api/listen/text still works."
    try:
        return LocalSTT(path), ""
    except STTUnavailable as error:
        return ScriptedSTT(()), str(error)


def build_wake(config: Settings) -> tuple[WakeWordDetector, str]:
    """A keyword engine when one is installed. The fake never fires by itself."""
    try:
        return KeywordWakeWord(config.listen_wake_word), ""
    except (WakeWordUnavailable, ValueError) as error:
        # `trigger_at_frame` past any real frame count: with no engine the desk does
        # not arm itself, rather than arming on the first frame of room noise.
        return FakeWakeWord(trigger_at_frame=2**31), str(error)


def build_speaker() -> tuple[Speaker, str]:
    try:
        return LocalSpeaker(), ""
    except SpeakerUnavailable as error:
        return RecordingSpeaker(), str(error)


def build_microphone(config: Settings) -> tuple[LocalMicrophone | None, str]:
    """A capture device, or the reason there is none. Never raises.

    Gated on `microphone_enabled` rather than on `listen_enabled`, so a desk can be
    listening to typed text with no capture device and a desk with a dead capture device
    reports the failure instead of reading as a desk nobody spoke to.
    """
    if not config.microphone_enabled:
        return None, ""
    mic = LocalMicrophone(config.microphone_queue_frames, device=config.microphone_device)
    try:
        mic.start()
    except MicrophoneUnavailable as error:
        return None, str(error)
    return mic, ""


def build_language_model() -> tuple[LanguageModel | None, str]:
    """The model, or the reason there is none. Never an import error at start-up."""
    key = settings.gemini_api_key
    if key is None or not settings.gemini_agent_enabled:
        return None, "No language model is enabled; only the fast phrases are understood."
    try:
        from providers.language.gemini import GeminiLanguageModel, LanguageModelUnavailable
    except ImportError as error:  # pragma: no cover - the module imports unconditionally
        return None, str(error)
    try:
        return GeminiLanguageModel(key.get_secret_value(), model=settings.gemini_model), ""
    except LanguageModelUnavailable as error:
        return None, str(error)


@dataclass
class ListenRuntime:
    """Where the server keeps its listener, and whose session a turn borrows.

    On `ServerContext` rather than a module global because two apps in one process
    (which the tests build) must not share a mute, a wake word or an armed session.
    """

    pipeline: ListenPipeline | None = None
    repair: RepairPolicy | None = None
    armed_session_id: str | None = None
    error: str = ""
    built: bool = False
    # The microphone seam. `None` on a desk with no capture device; the drain then does
    # nothing and says so through `frames_drained`. Stage 5.95 Task 1 fills it from
    # `build_microphone` when `microphone_enabled` is set.
    frames: Callable[[], list[AudioFrame]] | None = None
    microphone: LocalMicrophone | None = None
    frames_drained: int = 0
    states: list[ListenState] = field(default_factory=list)

    def ensure(self, context: ServerContext) -> ListenPipeline | None:
        if self.built:
            return self.pipeline
        self.built = True
        gateway = context.do.ensure(context)
        stt, stt_error = build_stt(settings)
        wake, wake_error = build_wake(settings)
        speaker, speak_error = build_speaker()
        microphone, mic_error = build_microphone(settings)
        if microphone is not None:
            # `drain`, not the microphone itself: the pipeline consumes frames and has no
            # business starting or stopping a device.
            self.frames = microphone.drain
            self.microphone = microphone
        model, model_error = build_language_model()
        agent = (
            None
            if gateway is None or model is None
            else BoundedAgent(
                gateway,
                model,
                limits=AgentLimits(
                    max_turns=settings.listen_max_turns,
                    deadline_s=settings.listen_deadline_s,
                ),
            )
        )
        router = FastPathRouter(
            gateway,
            DeskStatusReader(context),
            _Deferred(),
            recorder=context.recorder,
            # How often the phrase table answered without a model — spec §13.1's voice
            # number. `None` on every desk in this repository, which is what keeps
            # `core/listen/` free of any knowledge that a telemetry file exists.
            sink=pilot_sink(context),
        )
        # The repair policy owns the turn once it exists: it shows the transcript before
        # deciding, holds a mutating phrase for its window, and falls back to the table
        # when the model is slow. `desk_state` is a callable rather than a value because
        # `desk_sense` opens the camera, and building a listener must not.
        repair = RepairPolicy(
            gateway,
            router,
            agent,
            desk_state=lambda: context.desk_sense.state,
            # How "go ahead" reaches `core.proactive.accept`. `None` unless `proactive_enabled`,
            # in which case the phrase is not recognised as an answer at all — which is what an
            # unrelated "go ahead" said to a colleague deserves.
            offers=offer_answers(context),
            presenter=SceneStorePresenter(context.scene_store),
            cloud_deadline_s=settings.listen_cloud_deadline_s,
            hold_s=settings.listen_hold_s,
        )
        # Wire the stop callback to withdraw host control when "stop" is said
        def on_stop() -> None:
            from apps.spatial_server.computer_runtime import stop_host_control
            from core.computer.revoke import StopSource

            stop_host_control(context, source=StopSource.spoken, now_s=monotonic_s())

        pipeline = ListenPipeline(
            RingBuffer(),
            VoiceActivityDetector(),
            wake,
            stt,
            router,
            agent,
            speaker,
            on_state=self.record_state,
            on_stop=on_stop,
            repair=repair,
            # The same recorder the router and the scene store already write to, so a
            # spoken turn's legs sit beside the desk's own stages rather than in a second
            # collection of numbers nobody compares.
            recorder=context.recorder,
        )
        router.attach_control(pipeline)
        self.pipeline = pipeline
        self.repair = repair
        self.error = "; ".join(
            item
            for item in (
                "" if gateway is not None else (context.do.error or "This desk has no gateway."),
                stt_error,
                wake_error,
                speak_error,
                mic_error,
                model_error,
            )
            if item
        )
        return self.pipeline

    def record_state(self, state: ListenState) -> None:
        """Keep the last few transitions, bounded — an unbounded log of a loop's
        states is a memory leak with a plausible-sounding name."""
        self.states.append(state)
        del self.states[:-STATES_KEPT]

    def arm(self, session_id: str) -> None:
        self.armed_session_id = session_id

    def disarm(self, session_id: str | None = None) -> None:
        """Unbind. With a session id, only that session's arming is cleared."""
        if session_id is None or session_id == self.armed_session_id:
            self.armed_session_id = None

    def token(self, gateway: DoGateway | None, now_s: float) -> str | None:
        """A fresh wire token for this turn, or `None` when nobody armed the desk."""
        if gateway is None or self.armed_session_id is None:
            return None
        try:
            _token, wire = gateway.issue_token(self.armed_session_id, now_s)
        except (InvalidToken, SessionExpired, LookupError, ValueError):
            # The armed session went away — a logout, or a expiry. Forget it rather
            # than refusing every turn from now on with a stale id.
            self.armed_session_id = None
            return None
        return wire

    async def drain(self, gateway: DoGateway | None, now_s: float) -> int:
        """Feed this cycle's frames through the pipeline. Zero without a microphone."""
        if self.pipeline is None or self.frames is None:
            return 0
        wire = self.token(gateway, now_s)
        drained = 0
        for frame in self.frames():
            await self.pipeline.ingest(
                frame, wire, now_s, session_id=self.armed_session_id
            )
            drained += 1
        self.frames_drained += drained
        return drained


class _Deferred:
    """A `ControlSink` that exists only between the router's construction and the
    pipeline's. Every method is a no-op, and it is replaced before any route can
    reach it — if one ever did, muting would silently do nothing, so it counts."""

    def stop(self) -> None:
        logger.warning("A control phrase reached the placeholder sink")

    def cancel_turn(self) -> None:
        logger.warning("A control phrase reached the placeholder sink")

    def mute(self) -> None:
        logger.warning("A control phrase reached the placeholder sink")

    def unmute(self) -> None:
        logger.warning("A control phrase reached the placeholder sink")

    def repeat(self) -> str | None:
        return None


async def drain_microphone(context: ServerContext) -> int:
    """The one call `perception_cycle` makes. Off by default, and never in `fast_loop`."""
    if not settings.listen_enabled:
        return 0
    pipeline = context.listen.ensure(context)
    if pipeline is None:  # pragma: no cover - `ensure` always builds one
        return 0
    gateway = context.do.ensure(context)
    return await context.listen.drain(gateway, monotonic_s())
