"""The observe → plan → act → observe loop, closed on a read of the desk.

`AgentLoop` **wraps** `core.listen.agent.BoundedAgent`. It is not a second agent, and the
distinction matters: there is one system prompt, one tool list, one set of four ceilings, and
they all live in `BoundedAgent`. What this module adds is exactly two things:

1. **A fifth ceiling — recovery attempts.** A desk that keeps retrying a plan that does not
   work is a desk arguing with itself in front of an operator. `max_recovery_attempts` is the
   number of *additional* attempts a turn may make after a post-condition failed to hold.
2. **A deterministic answer to "did it work".** Between attempts the loop takes a
   `DeskReading` (`postconditions.py`) and asks a `PostCondition`. The model is not consulted,
   and a model that says "done" over a desk that did not move is reported as `unverified`.

The two outcomes worth reading carefully:

- **`unverified`** — the action ran, the desk did not change in the way the claim required, and
  the loop had no recovery budget to spend. One attempt was permitted, one attempt happened,
  and nothing about it can be substantiated.
- **`limit_reached`** — a bound was spent: the recovery attempts, the plan steps, the evidence
  fetches or the wall clock. The desk says so out loud rather than falling silent.

None of these bounds joins `STAGE0_BUDGETS`. The four phases are timed into the shared
`LatencyRecorder` as `agent_observe`, `agent_plan`, `agent_act` and `agent_verify` so a bench
can find out what a turn actually costs — an instrument, not a budget. A slow model does not
make a slower desk acceptable, and this loop never runs in the fast loop.

`agent_act` is measured at the choke point itself: the loop hands `BoundedAgent` a wrapper over
`core.do.gateway.RequestSink` that times each `execute`. The wrapper decides nothing and can
widen nothing — every check still happens inside the real gateway — and it is what makes
`agent_plan` (the model's own time) separable from `agent_act` (the desk's).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from core.agent.postconditions import (
    DeskReading,
    NothingObservable,
    PostCondition,
    post_condition_for,
)
from core.do.audit import AuditLog
from core.do.gateway import RequestSink
from core.do.registry import SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.agent import AgentOutcome, BoundedAgent, TurnResult
from core.listen.models import Utterance
from core.telemetry.latency import LatencyRecorder, StageTimer

OBSERVE_STAGE = "agent_observe"
PLAN_STAGE = "agent_plan"
ACT_STAGE = "agent_act"
VERIFY_STAGE = "agent_verify"

BUSY = "I am still working on the last thing you asked me. Say stop if you want me to drop it."
UNVERIFIED = (
    "I did that, and the desk does not show it worked, so I am not telling you it did: "
    "{claim} did not happen."
)
GAVE_UP = "I tried {attempts} times and {claim} still did not happen. I have stopped."
TOO_MUCH_LOOKING = "I spent this turn looking things up without doing anything. Ask me again."
CANCELLED = "Stopped."

#: Handed forward to the model on a recovery attempt. Marked `language_model` rather than
#: given a source of its own: the text quotes a refusal or a summary produced downstream of
#: the model's own request, so it is the model's words coming back to it, and it may not widen
#: anything on the way.
FEEDBACK = "That attempt is not verified: {claim} did not happen. The desk reported: {summary}"


class LoopOutcome(StrEnum):
    completed = "completed"
    refused = "refused"
    unverified = "unverified"
    limit_reached = "limit_reached"
    cancelled = "cancelled"


class AgentLoopLimits(BaseModel):
    """What one turn of the loop may spend. Every field is a ceiling, and none is tuned.

    The numbers are conservative guesses, and they are *supposed* to look untuned: no measured
    `agent_plan` p95 exists on this repository, because Stage 5.95 Task 5 has not run at a
    bench. Tuning them against a simulated desk would produce a bound that means nothing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Attempts in total is `1 + max_recovery_attempts`; this is the plan's own length bound.
    max_plan_steps: int = Field(default=3, ge=1)
    max_recovery_attempts: int = Field(default=1, ge=0)
    deadline_s: float = Field(default=30.0, gt=0.0)
    #: How many `info`-tier requests a turn may make. A turn that spends itself looking things
    #: up has not done what was asked, and saying so is better than a long silence.
    max_evidence_fetches: int = Field(default=4, ge=0)


#: Frozen, so one shared instance shares nothing mutable — the same reason
#: `core.listen.agent.DEFAULT_LIMITS` exists.
DEFAULT_LOOP_LIMITS = AgentLoopLimits()


class LoopStep(BaseModel):
    """One attempt: what was asked, what the desk said, and whether the claim held."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The last skill this attempt asked for, or `None` when it asked for nothing.
    request: SkillRequest | None = None
    #: What the gateway itself returned — captured at the choke point, not the model's account
    #: of it. A refusal lives here with its reason, and `held` below is still decided by a
    #: reading of the desk rather than by `result.ok`.
    result: SkillResult | None = None
    #: The claim's own sentence, authored before the action ran.
    post_condition: str
    held: bool
    observe_ms: float = Field(ge=0.0)
    plan_ms: float = Field(ge=0.0)
    act_ms: float = Field(ge=0.0)
    verify_ms: float = Field(ge=0.0)


class LoopResult(BaseModel):
    """What the turn did. There is deliberately no verdict field of any kind."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: LoopOutcome
    steps: tuple[LoopStep, ...] = ()
    spoken_reply: str = ""
    recoveries_used: int = Field(default=0, ge=0)

    @property
    def verified(self) -> bool:
        """Whether the last attempt's claim held. Not an outcome, and not a verdict."""
        return bool(self.steps) and self.steps[-1].held


class TimedRequests:
    """The real gateway, with each execution timed as `agent_act`.

    Delegation only: `describe` and `audit` are passed straight through and `execute` calls the
    real one. Nothing here inspects a request, so a wrapper cannot become a second policy.
    """

    def __init__(self, gateway: RequestSink, recorder: LatencyRecorder | None = None) -> None:
        self._gateway = gateway
        self._recorder = recorder
        self._elapsed_ms = 0.0
        self._calls = 0
        self._results: list[SkillResult] = []

    @property
    def audit(self) -> AuditLog:
        return self._gateway.audit

    @property
    def calls(self) -> int:
        return self._calls

    def describe(self, session_id: str, now_s: float) -> tuple[SkillSpec, ...]:
        return self._gateway.describe(session_id, now_s)

    def execute(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult:
        with StageTimer(ACT_STAGE, self._recorder) as timer:
            result = self._gateway.execute(wire_token, request, now_s)
        self._elapsed_ms += timer.elapsed_ms
        self._calls += 1
        self._results.append(result)
        return result

    def take_ms(self) -> float:
        """The time spent executing since the last call, and reset."""
        spent, self._elapsed_ms = self._elapsed_ms, 0.0
        return spent

    def take_results(self) -> tuple[SkillResult, ...]:
        """What the gateway returned since the last call, and reset."""
        taken = tuple(self._results)
        self._results.clear()
        return taken


ReadingOf = Callable[[], DeskReading]


class AgentLoop:
    """One turn at a time, at one station, bounded on five axes."""

    def __init__(
        self,
        gateway: RequestSink,
        agent: Callable[[RequestSink], BoundedAgent],
        *,
        limits: AgentLoopLimits = DEFAULT_LOOP_LIMITS,
        recorder: LatencyRecorder | None = None,
        conditions: Mapping[str, PostCondition] | None = None,
    ) -> None:
        self._requests = TimedRequests(gateway, recorder)
        self._agent = agent(self._requests)
        self._limits = limits
        self._recorder = recorder
        self._conditions = conditions
        self._running = False

    @property
    def limits(self) -> AgentLoopLimits:
        return self._limits

    @property
    def running(self) -> bool:
        return self._running

    async def run(
        self,
        utterance: Utterance,
        *,
        wire_token: str,
        session_id: str,
        now_s: float,
        cancel: asyncio.Event,
        reading_of: ReadingOf,
    ) -> LoopResult:
        """Observe, plan, act, observe again — and stop when a bound says so."""
        if self._running:
            # A station has one desk and one operator. Interleaving two turns would let one
            # turn's post-condition read the other turn's effect and call it its own.
            return LoopResult(outcome=LoopOutcome.refused, spoken_reply=BUSY)
        self._running = True
        try:
            return await self._turn(
                utterance,
                wire_token=wire_token,
                session_id=session_id,
                now_s=now_s,
                cancel=cancel,
                reading_of=reading_of,
            )
        finally:
            self._running = False

    async def _turn(
        self,
        utterance: Utterance,
        *,
        wire_token: str,
        session_id: str,
        now_s: float,
        cancel: asyncio.Event,
        reading_of: ReadingOf,
    ) -> LoopResult:
        started = time.perf_counter()
        tiers = self._tiers(session_id, now_s)
        steps: list[LoopStep] = []
        feedback: list[UntrustedText] = []
        recoveries = 0
        fetches = 0
        attempts = 1 + self._limits.max_recovery_attempts

        while len(steps) < min(attempts, self._limits.max_plan_steps):
            if cancel.is_set():
                return self._result(LoopOutcome.cancelled, CANCELLED, steps, recoveries)
            if time.perf_counter() - started >= self._limits.deadline_s:
                return self._result(
                    LoopOutcome.limit_reached,
                    GAVE_UP.format(attempts=len(steps), claim="what you asked for"),
                    steps,
                    recoveries,
                )

            with StageTimer(OBSERVE_STAGE, self._recorder) as observing:
                before = reading_of()

            turn, plan_ms, act_ms, results = await self._plan_and_act(
                utterance,
                wire_token=wire_token,
                session_id=session_id,
                now_s=now_s,
                cancel=cancel,
                context=tuple(feedback),
            )

            request = turn.requests_made[-1] if turn.requests_made else None
            result = results[-1] if results else None
            condition = self._condition_for(request)
            with StageTimer(VERIFY_STAGE, self._recorder) as verifying:
                after = reading_of()
                held = condition.holds(before=before, after=after)
            steps.append(
                LoopStep(
                    request=request,
                    result=result,
                    post_condition=condition.describe(),
                    held=held,
                    observe_ms=observing.elapsed_ms,
                    plan_ms=plan_ms,
                    act_ms=act_ms,
                    verify_ms=verifying.elapsed_ms,
                )
            )

            if turn.outcome is AgentOutcome.cancelled:
                return self._result(LoopOutcome.cancelled, turn.spoken_reply, steps, recoveries)
            if turn.outcome is AgentOutcome.refused:
                return self._result(LoopOutcome.refused, turn.spoken_reply, steps, recoveries)

            fetches += sum(1 for made in turn.requests_made if tiers.get(made.skill) is RiskTier.info)
            if fetches > self._limits.max_evidence_fetches:
                return self._result(
                    LoopOutcome.limit_reached, TOO_MUCH_LOOKING, steps, recoveries
                )

            if request is None:
                # Nothing was asked of the desk on this attempt. If nothing was asked all
                # turn, that is a spoken answer to a spoken question and it completed.
                # But an attempt that follows a *failed* one and asks for nothing has not
                # fixed anything — a model that stops requesting and starts reassuring is
                # the exact shape this loop exists to refuse, so it stays `unverified`.
                if len(steps) > 1:
                    return self._result(
                        LoopOutcome.unverified,
                        UNVERIFIED.format(claim=steps[-2].post_condition),
                        steps,
                        recoveries,
                    )
                # `held` is False and stays False — the step records that no claim was
                # checked, rather than claiming one held.
                return self._result(
                    self._spoken_outcome(turn), turn.spoken_reply, steps, recoveries
                )
            if held:
                return self._result(
                    self._spoken_outcome(turn), turn.spoken_reply, steps, recoveries
                )
            if recoveries >= self._limits.max_recovery_attempts:
                claim = condition.describe()
                if self._limits.max_recovery_attempts == 0:
                    return self._result(
                        LoopOutcome.unverified,
                        UNVERIFIED.format(claim=claim),
                        steps,
                        recoveries,
                    )
                return self._result(
                    LoopOutcome.limit_reached,
                    GAVE_UP.format(attempts=len(steps), claim=claim),
                    steps,
                    recoveries,
                )
            recoveries += 1
            feedback.append(
                UntrustedText(
                    value=FEEDBACK.format(
                        claim=condition.describe(),
                        # The gateway's own words, including a refusal's reason, so the next
                        # attempt is told what the desk said rather than what the model said
                        # about it. It arrives as data, and it cannot widen anything.
                        summary=result.summary if result is not None else turn.spoken_reply,
                    ),
                    source=UntrustedSource.language_model,
                )
            )

        claim = steps[-1].post_condition if steps else "what you asked for"
        return self._result(
            LoopOutcome.limit_reached,
            GAVE_UP.format(attempts=len(steps), claim=claim),
            steps,
            recoveries,
        )

    async def _plan_and_act(
        self,
        utterance: Utterance,
        *,
        wire_token: str,
        session_id: str,
        now_s: float,
        cancel: asyncio.Event,
        context: Sequence[UntrustedText],
    ) -> tuple[TurnResult, float, float, tuple[SkillResult, ...]]:
        """One `BoundedAgent` turn, split into the model's time and the desk's."""
        self._requests.take_ms()
        self._requests.take_results()
        elapsed_start = time.perf_counter()
        turn = await self._agent.run(
            utterance, wire_token, session_id, now_s, cancel, context=context
        )
        total_ms = (time.perf_counter() - elapsed_start) * 1000.0
        act_ms = self._requests.take_ms()
        results = self._requests.take_results()
        # A measured subtraction of two measured quantities: the model's own time is what the
        # turn took minus what the gateway took. Clamped at zero rather than allowed negative,
        # which the timer resolution can produce for a turn that executed nothing.
        plan_ms = max(total_ms - act_ms, 0.0)
        if self._recorder is not None:
            self._recorder.record(PLAN_STAGE, plan_ms)
        return turn, plan_ms, act_ms, results

    def _condition_for(self, request: SkillRequest | None) -> PostCondition:
        if request is None:
            return NothingObservable()
        if self._conditions is None:
            return post_condition_for(request.skill)
        return post_condition_for(request.skill, self._conditions)

    def _tiers(self, session_id: str, now_s: float) -> Mapping[str, RiskTier]:
        return {spec.name: spec.tier for spec in self._requests.describe(session_id, now_s)}

    @staticmethod
    def _spoken_outcome(turn: TurnResult) -> LoopOutcome:
        if turn.outcome is AgentOutcome.completed:
            return LoopOutcome.completed
        if turn.outcome is AgentOutcome.cancelled:
            return LoopOutcome.cancelled
        if turn.outcome is AgentOutcome.refused:
            return LoopOutcome.refused
        return LoopOutcome.limit_reached

    @staticmethod
    def _result(
        outcome: LoopOutcome, reply: str, steps: Sequence[LoopStep], recoveries: int
    ) -> LoopResult:
        return LoopResult(
            outcome=outcome,
            steps=tuple(steps),
            spoken_reply=reply,
            recoveries_used=recoveries,
        )


__all__ = [
    "ACT_STAGE",
    "BUSY",
    "DEFAULT_LOOP_LIMITS",
    "OBSERVE_STAGE",
    "PLAN_STAGE",
    "VERIFY_STAGE",
    "AgentLoop",
    "AgentLoopLimits",
    "LoopOutcome",
    "LoopResult",
    "LoopStep",
    "TimedRequests",
]
