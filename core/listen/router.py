"""The fast path: what a desk answers by itself, in under 50 milliseconds.

Everything here is local. A matched phrase reaches the gateway (or the control sink,
or the status reader) with no network in the way, because the phrases that matter
most are the ones an operator says when something is going wrong — "stop", "go
back", "is it calibrated" — and those must not depend on a cloud.

Three refusals are worth naming. An unarmed desk (`wire_token is None`) hears the
phrase and refuses to act on it: a voice does not get a session, it borrows one an
operator armed. A muted desk answers nothing but "wake up". And an unmatched phrase
returns `needs_model` *without contacting anything* — deciding that a model is
needed is not the same as calling one.

The router holds no broker and no minter. It reaches the gateway through `execute`
and nothing else, so voice cannot become a second authority.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField

from core.do.gateway import DoGateway
from core.do.registry import SkillRequest, SkillResult
from core.do.session import SessionExpired
from core.do.tokens import InvalidToken
from core.do.undo import NothingToUndo
from core.listen.models import Utterance
from core.listen.phrases import ControlAction, FastPhrase, PhraseKind, StatusQuery, lookup
from core.telemetry import LatencyRecorder, StageTimer

FAST_PATH_STAGE = "listen_fast_path"
FAST_PATH_BUDGET_MS = 50.0

UNARMED_REPLY = (
    "Nobody has signed this desk in for voice. Sign in on the dashboard and arm "
    "listening, and I will do that."
)
MUTED_REPLY = "I am muted. Say 'wake up' when you want me listening again."
NEEDS_MODEL_REPLY = "I did not recognise that as one of the things I can do on my own."

# The gateway's own failures. Anything else is a bug and must not be swallowed here.
_GATEWAY_FAILURES = (InvalidToken, SessionExpired, NothingToUndo, LookupError, ValueError)


class RouteOutcome(StrEnum):
    fast_path = "fast_path"
    needs_model = "needs_model"
    refused = "refused"
    muted = "muted"
    unarmed = "unarmed"


class StatusUnavailable(RuntimeError):
    """The desk cannot answer a status question right now."""


@runtime_checkable
class StatusReader(Protocol):
    """Reading the desk's own state. Not an action on the host, so no capability."""

    def calibration_summary(self) -> str: ...

    def problem_summary(self) -> str: ...

    def accuracy_summary(self) -> str: ...


@runtime_checkable
class PhraseSink(Protocol):
    """Whoever is counting how often the phrase table answered on its own.

    This package's own vocabulary, the way `core.verify.service.PilotSink` is verification's:
    two methods, both taking a moment and nothing else. There is deliberately no parameter that
    could carry the utterance, the phrase's name or the skill it named — what somebody said to
    their desk is not a pilot number, and `core/listen/` must not learn that a telemetry file
    exists. `apps/spatial_server/pilot_runtime.PilotMetrics` satisfies it structurally.
    """

    def note_fast_phrase_hit(self, at_s: float) -> None: ...

    def note_fast_phrase_missed(self, at_s: float) -> None: ...


@runtime_checkable
class ControlSink(Protocol):
    """Whoever owns the listening state. The router changes nothing itself."""

    def stop(self) -> None: ...

    def cancel_turn(self) -> None: ...

    def mute(self) -> None: ...

    def unmute(self) -> None: ...

    def repeat(self) -> str | None: ...


class RouteResult(BaseModel):
    """What the route did, what to say, and how long deciding took."""

    model_config = ConfigDict(frozen=True)

    outcome: RouteOutcome
    spoken_reply: str | None = None
    skill_result: SkillResult | None = None
    latency_ms: float = PydanticField(ge=0.0)
    phrase: FastPhrase | None = None


class FastPathRouter:
    """Matched phrase in, local answer out."""

    def __init__(
        self,
        gateway: DoGateway | None,
        status: StatusReader,
        control: ControlSink,
        *,
        budget_ms: float = FAST_PATH_BUDGET_MS,
        recorder: LatencyRecorder | None = None,
        phrases: Mapping[str, FastPhrase] | None = None,
        sink: PhraseSink | None = None,
    ) -> None:
        if budget_ms <= 0.0:
            raise ValueError("A latency budget is a positive number of milliseconds")
        # `None` is this package's own table. A desk that also has a shell hands in a joined
        # index built by `index_phrases` at the edge, because `core/listen/` must not import
        # `core/shell/` — the shell is absent from the industrial edition.
        self._phrases = phrases
        self._gateway = gateway
        self._status = status
        self._control = control
        self._budget_ms = budget_ms
        self._recorder = recorder
        self._sink = sink
        self._muted = False

    def attach_control(self, control: ControlSink) -> None:
        """Point the router at the thing that owns listening state.

        The pipeline is that thing and it needs the router to build, so one of the
        two edges is wired after construction. Doing it here keeps the alternative —
        a third object owning mute — out of the design.
        """
        self._control = control

    @property
    def budget_ms(self) -> float:
        return self._budget_ms

    @property
    def muted(self) -> bool:
        return self._muted

    def route(
        self, utterance: Utterance, wire_token: str | None, now_s: float
    ) -> RouteResult:
        # Timed around everything, including a refusal: an unmeasured latency is the
        # one number that must never read as success.
        with StageTimer(FAST_PATH_STAGE, self._recorder) as timer:
            phrase = lookup(utterance.text, self._phrases)
            # Counted here because this is where the table was consulted. A refusal still counts
            # as a hit: the desk recognised the phrase and answered without a model, which is the
            # question `fast_phrase_hit` asks — whether it was *allowed* is the audit log's.
            self.note_phrase(phrase is not None, now_s)
            outcome, reply, result = self._decide(phrase, wire_token, now_s)
        return RouteResult(
            outcome=outcome,
            spoken_reply=reply,
            skill_result=result,
            latency_ms=timer.elapsed_ms,
            phrase=phrase,
        )

    def note_phrase(self, matched: bool, now_s: float) -> None:
        """Tell the sink one lookup happened, and whether the table answered it.

        Public because `core.listen.repair.RepairPolicy` decides two kinds of turn without ever
        reaching `route` — a mutating phrase it holds, and an utterance it hands to the model —
        and one sink in one place is what keeps a turn from being counted twice or not at all.
        """
        if self._sink is None:
            return
        if matched:
            self._sink.note_fast_phrase_hit(now_s)
        else:
            self._sink.note_fast_phrase_missed(now_s)

    def _decide(
        self, phrase: FastPhrase | None, wire_token: str | None, now_s: float
    ) -> tuple[RouteOutcome, str | None, SkillResult | None]:
        if phrase is None:
            return (RouteOutcome.needs_model, NEEDS_MODEL_REPLY, None)
        if phrase.kind is PhraseKind.control:
            return self._control_route(phrase)
        if self._muted:
            # Muted means muted for everything except the phrase that un-mutes,
            # which is handled above because it is a control phrase.
            return (RouteOutcome.muted, MUTED_REPLY, None)
        if phrase.kind is PhraseKind.status:
            return self._status_route(phrase)
        return self._gateway_route(phrase, wire_token, now_s)

    def _control_route(
        self, phrase: FastPhrase
    ) -> tuple[RouteOutcome, str | None, SkillResult | None]:
        action = phrase.control
        if action is ControlAction.stop:
            self._control.stop()
            return (RouteOutcome.fast_path, "Stopped.", None)
        if action is ControlAction.cancel:
            self._control.cancel_turn()
            return (RouteOutcome.fast_path, "Cancelled.", None)
        if action is ControlAction.mute:
            self._muted = True
            self._control.mute()
            return (RouteOutcome.fast_path, "Muted. Say 'wake up' to start me again.", None)
        if action is ControlAction.unmute:
            self._muted = False
            self._control.unmute()
            return (RouteOutcome.fast_path, "Listening.", None)
        last = self._control.repeat()
        return (RouteOutcome.fast_path, last or "I have not said anything yet.", None)

    def _status_route(
        self, phrase: FastPhrase
    ) -> tuple[RouteOutcome, str | None, SkillResult | None]:
        try:
            if phrase.status is StatusQuery.calibration:
                said = self._status.calibration_summary()
            elif phrase.status is StatusQuery.problems:
                said = self._status.problem_summary()
            else:
                said = self._status.accuracy_summary()
        except StatusUnavailable as error:
            return (RouteOutcome.refused, str(error), None)
        return (RouteOutcome.fast_path, said, None)

    def _gateway_route(
        self, phrase: FastPhrase, wire_token: str | None, now_s: float
    ) -> tuple[RouteOutcome, str | None, SkillResult | None]:
        if self._gateway is None or wire_token is None:
            return (RouteOutcome.unarmed, UNARMED_REPLY, None)
        if phrase.skill is None:  # Unreachable via the validator; cheap to keep honest.
            return (RouteOutcome.refused, NEEDS_MODEL_REPLY, None)
        request = SkillRequest(skill=phrase.skill, arguments=dict(phrase.arguments))
        try:
            result = self._gateway.execute(wire_token, request, now_s)
        except _GATEWAY_FAILURES as error:
            # The gateway's refusals become something to say, never a traceback at a
            # desk where nobody is looking at a terminal.
            return (RouteOutcome.refused, f"I could not do that: {error}", None)
        outcome = RouteOutcome.fast_path if result.ok else RouteOutcome.refused
        return (outcome, result.summary, result)
