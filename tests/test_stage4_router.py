"""Stage 4 Task 6: the fast path.

Two of these tests are about what does *not* happen. `test_next_step_reaches_the_
gateway_without_a_model` makes importing any provider raise before it routes, so a
route that reached for a model would fail rather than quietly work in CI where the
network is up. And the `execute` spies count zero, rather than asserting "no error",
because a silent extra call to the gateway is exactly the bug that would not raise.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from core.do.registry import SkillRequest, SkillResult
from core.do.tokens import EVERY_CAPABILITY, Capability
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.models import Utterance
from core.listen.phrases import FAST_PHRASES, PhraseKind
from core.listen.router import (
    FAST_PATH_BUDGET_MS,
    FAST_PATH_STAGE,
    FastPathRouter,
    RouteOutcome,
    StatusUnavailable,
)
from core.telemetry import LatencyRecorder
from tests.test_stage4_sop_skills import Desk

LISTEN = Path(__file__).resolve().parent.parent / "core" / "listen"


class FakeStatus:
    """Three sentences, each unmistakable in a spoken reply."""

    def __init__(self, *, broken: bool = False) -> None:
        self.broken = broken
        self.reads = 0

    def calibration_summary(self) -> str:
        self.reads += 1
        if self.broken:
            raise StatusUnavailable("I cannot check the calibration right now.")
        return "Calibration held: reprojection error is 0.4 millimetres."

    def problem_summary(self) -> str:
        self.reads += 1
        return "One problem: the left camera is unplugged."

    def accuracy_summary(self) -> str:
        self.reads += 1
        return "Measurements are good to about half a millimetre."


class FakeControl:
    def __init__(self, last_said: str | None = None) -> None:
        self.calls: list[str] = []
        self.last_said = last_said

    def stop(self) -> None:
        self.calls.append("stop")

    def cancel_turn(self) -> None:
        self.calls.append("cancel")

    def mute(self) -> None:
        self.calls.append("mute")

    def unmute(self) -> None:
        self.calls.append("unmute")

    def repeat(self) -> str | None:
        self.calls.append("repeat")
        return self.last_said


class ExecuteSpy:
    """Counts every call and still does the real thing."""

    def __init__(self, desk: Desk) -> None:
        self._real = desk.gateway.execute
        self.calls: list[str] = []

    def __call__(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult:
        self.calls.append(request.skill)
        return self._real(wire_token, request, now_s)


class NoProviders(importlib.abc.MetaPathFinder):
    """Makes importing a provider fail, so a route that needs one cannot pass."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: object | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname.startswith(("providers.", "google.", "ai.")):
            raise ImportError(f"the fast path must not import {fullname}")
        return None


def spoken(text: str) -> Utterance:
    return Utterance(
        text=UntrustedText(value=text, source=UntrustedSource.user_speech),
        confidence=0.9,
        started_at_s=0.5,
        ended_at_s=1.2,
        engine="scripted",
    )


def build(
    desk: Desk | None,
    *,
    status: FakeStatus | None = None,
    control: FakeControl | None = None,
    recorder: LatencyRecorder | None = None,
) -> tuple[FastPathRouter, FakeStatus, FakeControl]:
    reader = status or FakeStatus()
    sink = control or FakeControl()
    router = FastPathRouter(
        desk.gateway if desk is not None else None, reader, sink, recorder=recorder
    )
    return router, reader, sink


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_next_step_reaches_the_gateway_without_a_model(desk: Desk) -> None:
    router, _status, _control = build(desk)
    blocker = NoProviders()
    sys.meta_path.insert(0, blocker)
    try:
        result = router.route(spoken("Next step."), desk.wire, 1.0)
    finally:
        sys.meta_path.remove(blocker)
    assert result.outcome is RouteOutcome.fast_path
    assert result.skill_result is not None
    assert result.skill_result.data["step_index"] == 1
    assert "Torque to 38 Nm" in (result.spoken_reply or "")


def test_fast_path_stays_inside_the_budget(desk: Desk) -> None:
    recorder = LatencyRecorder()
    router, _status, _control = build(desk, recorder=recorder)
    for at_s in (1.0, 2.0):
        router.route(spoken("next step"), desk.wire, at_s)
    samples = recorder.samples(FAST_PATH_STAGE)
    assert len(samples) == 2
    assert recorder.worst(FAST_PATH_STAGE) > 0.0  # an unmeasured route fails here
    assert recorder.worst(FAST_PATH_STAGE) < FAST_PATH_BUDGET_MS


def test_unmatched_text_returns_needs_model_and_calls_nothing(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    router, status, control = build(desk)
    result = router.route(spoken("torque the third bolt to 38 newton metres"), desk.wire, 1.0)
    assert result.outcome is RouteOutcome.needs_model
    assert result.phrase is None
    assert spy.calls == []
    assert status.reads == 0
    assert control.calls == []


def test_control_phrases_work_with_no_gateway_at_all() -> None:
    router, _status, control = build(None)
    for said, expected in (("stop", "stop"), ("mute", "mute"), ("wake up", "unmute")):
        result = router.route(spoken(said), None, 1.0)
        assert result.outcome is RouteOutcome.fast_path, said
        assert control.calls[-1] == expected
    unarmed = router.route(spoken("next step"), None, 2.0)
    assert unarmed.outcome is RouteOutcome.unarmed
    assert "sign in" in (unarmed.spoken_reply or "").casefold()


def test_an_unarmed_desk_refuses_to_act_and_says_why(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    router, _status, _control = build(desk)
    result = router.route(spoken("next step"), None, 1.0)
    assert result.outcome is RouteOutcome.unarmed
    assert "arm listening" in (result.spoken_reply or "")
    assert spy.calls == []
    # And the procedure did not move.
    assert desk.run("sop.describe", 2.0)[2] == 0


def test_muted_refuses_every_route_except_the_unmute_phrase(desk: Desk) -> None:
    router, status, _control = build(desk)
    assert router.route(spoken("mute"), desk.wire, 1.0).outcome is RouteOutcome.fast_path
    assert router.muted is True
    for said in ("next step", "is it calibrated"):
        muted = router.route(spoken(said), desk.wire, 2.0)
        assert muted.outcome is RouteOutcome.muted, said
    assert status.reads == 0
    assert desk.run("sop.describe", 3.0)[2] == 0  # nothing moved while muted

    woken = router.route(spoken("wake up"), desk.wire, 4.0)
    assert woken.outcome is RouteOutcome.fast_path
    assert router.muted is False
    heard = router.route(spoken("next step"), desk.wire, 5.0)
    assert heard.outcome is RouteOutcome.fast_path
    assert heard.skill_result is not None
    assert heard.skill_result.data["step_index"] == 1


def test_a_denied_skill_produces_a_spoken_explanation_not_a_silent_failure(
    tmp_path: Path,
) -> None:
    narrowed = Desk(tmp_path, licensed=frozenset(EVERY_CAPABILITY - {Capability.sop_advance}))
    router, _status, _control = build(narrowed)
    result = router.route(spoken("next step"), narrowed.wire, 1.0)
    assert result.outcome is RouteOutcome.refused
    assert result.skill_result is not None
    assert result.skill_result.ok is False
    assert "sop.advance" in (result.spoken_reply or "")
    assert result.latency_ms > 0.0


def test_router_holds_no_broker_and_no_minter(desk: Desk) -> None:
    from core.do.brokers import ResourceBroker

    router, _status, _control = build(desk)
    held = list(vars(router).values())
    assert held  # otherwise the loop below asserts nothing
    for value in held:
        assert not isinstance(value, ResourceBroker), value
    for module in sorted(LISTEN.glob("*.py")):
        source = module.read_text(encoding="utf-8")
        assert "TokenMinter" not in source, module.name
        assert "issue_token" not in source, module.name


def test_latency_is_reported_even_on_a_refusal(desk: Desk) -> None:
    router, _status, _control = build(desk)
    unmatched = router.route(spoken("please invent a new capability"), desk.wire, 1.0)
    assert unmatched.outcome is RouteOutcome.needs_model
    assert unmatched.latency_ms > 0.0
    assert unmatched.latency_ms < FAST_PATH_BUDGET_MS
    unarmed = router.route(spoken("next step"), None, 2.0)
    assert unarmed.latency_ms > 0.0


def test_status_phrases_never_reach_the_gateway(desk: Desk) -> None:
    spy = ExecuteSpy(desk)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    router, status, _control = build(desk)
    said = [
        router.route(spoken(text), desk.wire, 1.0).spoken_reply
        for text in ("is it calibrated", "what is wrong", "how accurate is it")
    ]
    assert spy.calls == []
    assert status.reads == 3
    assert "reprojection error" in (said[0] or "")
    assert "left camera is unplugged" in (said[1] or "")
    assert "half a millimetre" in (said[2] or "")


def test_a_status_reader_that_cannot_answer_is_a_refusal_not_a_crash(desk: Desk) -> None:
    router, _status, _control = build(desk, status=FakeStatus(broken=True))
    result = router.route(spoken("is it calibrated"), desk.wire, 1.0)
    assert result.outcome is RouteOutcome.refused
    assert result.spoken_reply == "I cannot check the calibration right now."


def test_repeat_says_the_last_reply_or_admits_there_is_none(desk: Desk) -> None:
    router, _status, _control = build(desk, control=FakeControl(last_said="Step 1 of 3"))
    assert router.route(spoken("say that again"), desk.wire, 1.0).spoken_reply == "Step 1 of 3"
    empty, _status2, _control2 = build(desk, control=FakeControl())
    assert "not said anything" in (
        empty.route(spoken("repeat that"), desk.wire, 2.0).spoken_reply or ""
    )


def test_every_gateway_phrase_routes_or_refuses_but_never_raises(desk: Desk) -> None:
    """The whole table, exercised once, so no entry is unreachable in practice."""
    router, _status, _control = build(desk)
    seen: set[RouteOutcome] = set()
    for index, phrase in enumerate(FAST_PHRASES):
        result = router.route(spoken(phrase.patterns[0]), desk.wire, 10.0 + index)
        seen.add(result.outcome)
        assert result.latency_ms > 0.0, phrase.patterns[0]
        if phrase.kind is PhraseKind.gateway:
            assert result.skill_result is not None or result.outcome is RouteOutcome.refused
    assert RouteOutcome.fast_path in seen
    assert RouteOutcome.needs_model not in seen  # every pattern in the table matched
    # The mute phrase in the table leaves the router muted, which is the honest
    # end state of having said "mute" — and proves the walk really ran it.
    assert router.muted is False  # "wake up" comes after "mute" in the table
