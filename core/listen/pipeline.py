"""Frames in, one answer out — and the order the stages run in.

The gate is the point of this module. Audio enters a ring buffer that overwrites
itself; the wake word decides whether anything is ever transcribed; the buffer is
cleared *on* the wake word, so what an operator said before it existed nowhere by
the time a transcript could have been made.

After the transcript, the fast path is tried first and the model only sees what the
table did not match. `thinking` covers both, because from outside the desk the
difference between a table lookup and a model turn is a few hundred milliseconds,
not a different state.

The pipeline is the `ControlSink` the router calls: it owns mute, it owns the cancel
event handed to the agent, and it owns the last thing said. The router changes none
of that itself, so there is one place that knows whether the desk is listening.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.agent import BoundedAgent
from core.listen.buffer import RingBuffer
from core.listen.models import AudioFrame, ListenState, Utterance
from core.listen.repair import RepairPolicy, TurnLike, spoken_of
from core.listen.router import FastPathRouter, RouteOutcome
from core.listen.speak import Speaker
from core.listen.stt import ScriptExhausted, SpeechToText, STTUnavailable
from core.listen.vad import VoiceActivityDetector
from core.listen.wake import WakeWordDetector
from core.telemetry import LatencyRecorder, StageTimer

TEXT_ENGINE = "typed"
NO_TRANSCRIPT = "I heard something but could not make out any words."

#: The three legs of a spoken turn, measured but deliberately **not** budgeted. Two of them
#: wait on a model — a transcriber and, when one is configured, a language model — and a slow
#: model does not make a slower desk acceptable, so `STAGE0_BUDGETS` stays at seven rows.
#: A typed turn has only the last two: `ingest_text` builds its own `Utterance` because
#: nothing was transcribed, and recording a transcribe sample for it would be an invention.
TRANSCRIBE_STAGE = "listen_transcribe"
DECIDE_STAGE = "listen_decide"
REPLY_STAGE = "listen_reply"
SPOKEN_STAGES = (TRANSCRIBE_STAGE, DECIDE_STAGE, REPLY_STAGE)


class ListenPipeline:
    """One turn at a time, from audio frames or from typed text."""

    def __init__(
        self,
        buffer: RingBuffer,
        vad: VoiceActivityDetector,
        wake: WakeWordDetector,
        stt: SpeechToText,
        router: FastPathRouter,
        agent: BoundedAgent | None,
        speaker: Speaker,
        *,
        on_state: Callable[[ListenState], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        repair: RepairPolicy | None = None,
        recorder: LatencyRecorder | None = None,
    ) -> None:
        self._buffer = buffer
        self._vad = vad
        self._wake = wake
        self._stt = stt
        self._router = router
        self._agent = agent
        self._speaker = speaker
        self._on_state = on_state
        self._on_stop = on_stop
        self._repair = repair
        # `StageTimer` already tolerates a `None` recorder, so a pipeline nobody is
        # measuring costs three context managers and records nothing.
        self._recorder = recorder
        self._state = ListenState.idle
        self._armed = False
        self._heard_speech = False
        self._last_said: str | None = None
        self._cancel = asyncio.Event()
        self._transcripts = 0
        # An observer is told the state it is starting from, so a caller that only
        # ever sees changes cannot mistake "no transitions yet" for "idle".
        self._notify()

    @property
    def state(self) -> ListenState:
        return self._state

    @property
    def muted(self) -> bool:
        return self._state is ListenState.muted

    @property
    def last_said(self) -> str | None:
        return self._last_said

    @property
    def transcripts(self) -> int:
        """How many utterances were transcribed. Zero is a provable claim."""
        return self._transcripts

    async def ingest(
        self,
        frame: AudioFrame,
        wire_token: str | None,
        now_s: float,
        *,
        session_id: str | None = None,
    ) -> TurnLike | None:
        """One frame. Returns a result only on the frame an utterance ends."""
        # Every frame is a chance for a held action's window to have passed. Doing it
        # here rather than on a timer keeps the one clock the caller already has.
        await self._settle(wire_token, now_s)
        if self._state is ListenState.muted:
            return None
        if not self._armed:
            self._buffer.push(frame)
            if not self._wake.update(frame):
                return None
            # Everything heard before the wake word is dropped here, in place.
            self._buffer.clear()
            self._vad.reset()
            self._armed = True
            self._heard_speech = False
            self._set_state(ListenState.armed)
            return None
        self._buffer.push(frame)
        if self._vad.update(frame):
            self._heard_speech = True
            if self._state is ListenState.armed:
                self._set_state(ListenState.capturing)
            return None
        if not self._heard_speech:
            return None
        return await self._close_utterance(wire_token, now_s, session_id)

    async def ingest_text(
        self,
        text: str,
        wire_token: str | None,
        now_s: float,
        *,
        session_id: str | None = None,
    ) -> TurnLike:
        """The typed entry point: the same router, agent and gateway as speech.

        It exists for accessibility and for a desk with no microphone, and it is
        deliberately not a second, laxer path — everything below this line is shared.
        """
        utterance = Utterance(
            text=UntrustedText(value=text, source=UntrustedSource.user_speech),
            confidence=1.0,
            started_at_s=now_s,
            ended_at_s=now_s,
            engine=TEXT_ENGINE,
        )
        self._transcripts += 1
        await self._settle(wire_token, now_s)
        return await self._handle(utterance, wire_token, now_s, session_id)

    # `ControlSink`. The router calls these; nothing else changes listening state.

    def stop(self) -> None:
        self._cancel.set()
        self._armed = False
        self._buffer.clear()
        if self._state is not ListenState.muted:
            self._set_state(ListenState.idle)
        if self._on_stop is not None:
            self._on_stop()

    def cancel_turn(self) -> None:
        self._cancel.set()

    def mute(self) -> None:
        self._cancel.set()
        self._armed = False
        self._buffer.clear()
        self._set_state(ListenState.muted)

    def unmute(self) -> None:
        self._cancel = asyncio.Event()
        self._set_state(ListenState.idle)

    def repeat(self) -> str | None:
        return self._last_said

    async def cancel_current_turn(self) -> None:
        self._cancel.set()
        await self._speaker.stop()

    async def _close_utterance(
        self, wire_token: str | None, now_s: float, session_id: str | None
    ) -> TurnLike | None:
        """Speech stopped: transcribe what is held, then re-arm the wake word."""
        self._heard_speech = False
        self._armed = False
        self._wake.reset()
        utterance = self._transcribe(now_s)
        if utterance is None:
            await self._say(NO_TRANSCRIPT)
            self._set_state(ListenState.idle)
            return None
        return await self._handle(utterance, wire_token, now_s, session_id)

    def _set_state(self, state: ListenState) -> None:
        if state is self._state:
            return
        self._state = state
        self._notify()

    def _notify(self) -> None:
        if self._on_state is not None:
            self._on_state(self._state)

    def _transcribe(self, now_s: float) -> Utterance | None:
        samples = self._buffer.snapshot()
        self._buffer.clear()
        try:
            # Timed even when it raises: an engine that took two seconds to fail spent
            # those two seconds, and a leg that only counts successes would report a
            # desk getting faster as its transcriber got worse.
            with StageTimer(TRANSCRIBE_STAGE, self._recorder):
                utterance = self._stt.transcribe(
                    samples, sample_rate_hz=self._buffer.sample_rate_hz, at_s=now_s
                )
        except (ScriptExhausted, STTUnavailable, ValueError):
            # No engine, or nothing to transcribe. Both are things to say, not a
            # traceback inside a loop that must keep running.
            return None
        if not utterance.text.as_display_text().strip():
            return None
        self._transcripts += 1
        return utterance

    async def _handle(
        self,
        utterance: Utterance,
        wire_token: str | None,
        now_s: float,
        session_id: str | None,
    ) -> TurnLike:
        self._set_state(ListenState.thinking)
        if self._repair is not None:
            # With a repair policy attached it owns the whole decision: show the
            # transcript, hold a mutating phrase, race the model, fall back. Routing
            # here as well would be a second path to the same gateway.
            with StageTimer(DECIDE_STAGE, self._recorder):
                repaired = await self._repair.run_turn(
                    utterance.text, wire_token, now_s, session_id=session_id
                )
            await self._say(spoken_of(repaired))
            self._set_state(ListenState.idle)
            return repaired
        # One timer over the table *and* the model, because "how long until the desk
        # decided" is the operator's question, and a turn that fell through to the model
        # spent both. Splitting it would report the fast path's number for a slow turn.
        with StageTimer(DECIDE_STAGE, self._recorder):
            routed = self._router.route(utterance, wire_token, now_s)
            result: TurnLike = routed
            if (
                routed.outcome is RouteOutcome.needs_model
                and self._agent is not None
                and wire_token is not None
                and session_id is not None
            ):
                self._cancel = asyncio.Event()
                result = await self._agent.run(
                    utterance, wire_token, session_id, now_s, self._cancel
                )
        await self._say(spoken_of(result))
        self._set_state(ListenState.idle)
        return result

    async def _settle(self, wire_token: str | None, now_s: float) -> None:
        """Let a held action land, and say what it did.

        The hold is what makes "no, not that" mean something: the operator has the
        window to take it back, and only afterwards does the desk act. Nothing here
        starts a turn, so the state machine is untouched.
        """
        if self._repair is None:
            return
        settled = self._repair.settle(wire_token, now_s)
        if settled is not None:
            await self._say(settled.summary)
        # And an accepted offer's window, which is the same window and the same rule: shown,
        # take-backable, and only then acted on. Drained here rather than from the perception loop
        # so the desk speaks about it in the same place it speaks about everything else.
        accepted = self._repair.settle_offer(wire_token, now_s)
        if accepted is not None:
            await self._say(accepted.spoken_reply)

    async def _say(self, reply: str | None) -> None:
        if not reply:
            return
        self._set_state(ListenState.speaking)
        self._last_said = reply
        with StageTimer(REPLY_STAGE, self._recorder):
            await self._speaker.say(reply)
