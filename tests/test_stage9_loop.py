"""Stage 9 Task 3 — the loop, and the pivotal claim that a model's word is not evidence.

Every run here goes through a real `DoGateway`, a real `SkillRegistry`, real tokens and a real
`AuditLog`. The model is scripted, because the interesting model is the confident one: it
requests a skill that changes nothing and then says "done". A desk that reported that as
success would be a desk whose whole verification story is decorative, so
`test_a_model_claiming_success_is_not_success` is the test this stage exists for.

The trap this file is written against is that *every* outcome here is reachable by the loop
doing nothing at all. `unverified` is what an empty loop would report; `limit_reached` is what a
loop that never ran a step would report. So each assertion pins the step count, the recovery
count and the audit lines exactly, and each has a paired run — identical but for the one thing
under test — that reports something different.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from core.agent.loop import (
    ACT_STAGE,
    BUSY,
    OBSERVE_STAGE,
    PLAN_STAGE,
    VERIFY_STAGE,
    AgentLoop,
    AgentLoopLimits,
    LoopOutcome,
    LoopResult,
)
from core.agent.postconditions import DeskReading, read_desk
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway, RequestSink
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import Reversal, UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.agent import AgentLimits, BoundedAgent
from core.listen.models import Utterance
from core.telemetry.latency import STAGE0_BUDGETS, LatencyRecorder

LOOP_MODULE = Path("core/agent/loop.py")
SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
SESSION_ARGUMENT = "session-1"
SHOW = "surface.show_panel"
CLOSE = "surface.close_panel"
LOAD = "guidance.load"
READ = "files.read"


class Bench:
    """A scene version that moves only when the desk really works.

    `working=False` is the whole point: the handler still returns `ok`, the gateway still
    audits an allowed execution, and nothing on the desk changes. That is what a broken
    panel host looks like from inside, and it is indistinguishable from success to the model.
    """

    def __init__(self, *, working: bool = True) -> None:
        self.version = 1
        self.working = working

    def draw(self) -> None:
        if self.working:
            self.version += 1


class ScriptedModel:
    """Says what it was told to say, and keeps every prompt it was handed."""

    name = "scripted"

    def __init__(self, script: Sequence[object]) -> None:
        self._script = list(script)
        self.calls: list[list[dict[str, str]]] = []

    async def respond(
        self, messages: list[dict[str, str]], tools: list[dict[str, object]]
    ) -> object:
        self.calls.append([dict(message) for message in messages])
        index = min(len(self.calls) - 1, len(self._script) - 1)
        return self._script[index]

    def prompt_text(self, call: int) -> str:
        return " ".join(message["content"] for message in self.calls[call])


class SlowModel:
    """Takes long enough that a second turn can arrive while the first is in flight."""

    name = "slow"

    def __init__(self, delay_s: float) -> None:
        self._delay_s = delay_s
        self.calls = 0

    async def respond(
        self, messages: list[dict[str, str]], tools: list[dict[str, object]]
    ) -> object:
        self.calls += 1
        await asyncio.sleep(self._delay_s)
        return {"say": "eventually"}


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=Role.approver,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


def skills(bench: Bench, registry: SkillRegistry) -> None:
    """Four skills spanning the three tiers that matter, over one bench."""

    def show(context: SkillContext, request: SkillRequest) -> SkillResult:
        bench.draw()
        return SkillResult(ok=True, summary=f"Panel {request.arguments['title']!r} is up.")

    def close(context: SkillContext, request: SkillRequest) -> SkillResult:
        bench.draw()
        return SkillResult(ok=True, summary="Panel closed.")

    def load(context: SkillContext, request: SkillRequest) -> SkillResult:
        bench.draw()
        return SkillResult(ok=True, summary=f"Loaded {request.arguments['procedure_id']!r}.")

    def read(context: SkillContext, request: SkillRequest) -> SkillResult:
        # A read: it looks, and the desk is unchanged afterwards by construction.
        return SkillResult(ok=True, summary=f"Read {request.arguments['handle']!r}.")

    registry.register(
        SkillSpec(
            name=SHOW,
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.surface_write}),
            argument_schema={"title": str},
            handler=show,
            description="Draw a panel on the desk.",
            reverser=lambda request, result: Reversal(skill=CLOSE, arguments={}),
        )
    )
    registry.register(
        SkillSpec(
            name=CLOSE,
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.surface_write}),
            argument_schema={},
            handler=close,
            description="Take a panel off the desk.",
            reverser=lambda request, result: Reversal(
                skill=SHOW, arguments={"title": "restored"}
            ),
        )
    )
    registry.register(
        SkillSpec(
            name=LOAD,
            tier=RiskTier.consequential,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={"procedure_id": str},
            handler=load,
            description="Put a work instruction on the desk.",
        )
    )
    registry.register(
        SkillSpec(
            name=READ,
            tier=RiskTier.info,
            capabilities=frozenset({Capability.files_read}),
            argument_schema={"handle": str},
            handler=read,
            description="Read a file the session already holds.",
        )
    )


class Desk:
    """A real gateway over one bench, plus a loop wrapping a real `BoundedAgent`."""

    def __init__(
        self,
        tmp_path: Path,
        script: Sequence[object],
        *,
        working: bool = True,
        limits: AgentLoopLimits | None = None,
        model: ScriptedModel | SlowModel | None = None,
    ) -> None:
        self.bench = Bench(working=working)
        self.registry = SkillRegistry()
        skills(self.bench, self.registry)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {}
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=EVERY_CAPABILITY),
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)
        self.model: ScriptedModel | SlowModel = (
            ScriptedModel(script) if model is None else model
        )
        self.recorder = LatencyRecorder()
        self.readings = 0
        self.on_reading: object = None
        self.loop = AgentLoop(
            self.gateway,
            self._agent,
            limits=limits if limits is not None else AgentLoopLimits(),
            recorder=self.recorder,
        )

    def _agent(self, requests: RequestSink) -> BoundedAgent:
        return BoundedAgent(
            requests,
            self.model,  # type: ignore[arg-type]  # a scripted stand-in for `LanguageModel`
            limits=AgentLimits(max_turns=4, max_tool_calls=4, deadline_s=5.0),
        )

    def reading(self) -> DeskReading:
        self.readings += 1
        callback = self.on_reading
        if callable(callback):
            callback(self.readings)
        return read_desk(now_s=float(self.readings), scene=self.bench)

    async def run(self, text: str = "put the panel up") -> LoopResult:
        return await self.loop.run(
            spoken(text),
            wire_token=self.wire,
            session_id=self.session.id,
            now_s=1.0,
            cancel=asyncio.Event(),
            reading_of=self.reading,
        )

    def executions(self, skill: str) -> tuple[dict[str, object], ...]:
        return tuple(
            line
            for line in self.audit.read_all()
            if line.get("skill") == skill and line.get("event") == "execute"
        )


def spoken(text: str) -> Utterance:
    return Utterance(
        text=UntrustedText(value=text, source=UntrustedSource.user_speech),
        confidence=0.9,
        started_at_s=0.0,
        ended_at_s=1.0,
        engine="fake-stt",
    )


def asked(skill: str, **arguments: str) -> dict[str, object]:
    return {"skill": skill, "arguments": arguments, "rationale": "because you asked"}


ONE_ATTEMPT = AgentLoopLimits(max_plan_steps=3, max_recovery_attempts=0, deadline_s=5.0)


@pytest.mark.asyncio
async def test_a_model_claiming_success_is_not_success(tmp_path: Path) -> None:
    """The pivotal test: the desk did not move, so the desk does not say it did."""
    script = [asked(SHOW, title="torque"), {"say": "Done — the panel is up."}]
    broken = Desk(tmp_path / "broken", script, working=False, limits=ONE_ATTEMPT)
    result = await broken.run()

    assert broken.bench.version == 1  # nothing was drawn, and the handler still said `ok`
    assert len(broken.executions(SHOW)) == 1
    assert broken.executions(SHOW)[0]["allowed"] is True
    assert len(result.steps) == 1
    assert result.steps[0].held is False
    assert result.steps[0].result is not None
    assert result.steps[0].result.ok is True  # the *gateway* was happy; the desk was not
    assert result.outcome is LoopOutcome.unverified
    assert result.verified is False
    assert result.recoveries_used == 0
    # And the operator is not told it worked.
    assert "Done — the panel is up." not in result.spoken_reply
    assert "not telling you it did" in result.spoken_reply
    assert result.steps[0].post_condition == "the projected scene's version moves"

    # Paired positive: the identical run over a bench that really draws reports `completed`,
    # and only then is the model's sentence passed on.
    whole = Desk(tmp_path / "whole", script, working=True, limits=ONE_ATTEMPT)
    good = await whole.run()
    assert whole.bench.version == 2
    assert len(good.steps) == 1
    assert good.steps[0].held is True
    assert good.outcome is LoopOutcome.completed
    assert good.verified is True
    assert good.spoken_reply == "Done — the panel is up."


@pytest.mark.asyncio
async def test_a_refusal_is_a_result_and_reaches_the_next_observation(tmp_path: Path) -> None:
    """The gateway's reason goes into the next prompt, and the next request is different."""
    script = [
        asked(LOAD, procedure_id="proc-1"),  # consequential, unconfirmed → refused
        {"say": "I asked for the procedure."},
        asked(SHOW, title="torque"),  # a different request, which works
        {"say": "The panel is up."},
    ]
    desk = Desk(
        tmp_path,
        script,
        limits=AgentLoopLimits(max_plan_steps=4, max_recovery_attempts=1, deadline_s=5.0),
    )
    result = await desk.run()

    assert len(result.steps) == 2
    first, second = result.steps
    assert first.request is not None and first.request.skill == LOAD
    assert first.result is not None and first.result.ok is False
    reason = first.result.summary
    assert "confirm" in reason.lower()
    assert first.held is False

    # The reason reached the model, in the prompt it was actually handed for attempt two.
    # Call 0 and 1 are attempt one; call 2 opens attempt two.
    assert isinstance(desk.model, ScriptedModel)  # a runtime type guard over the stand-in
    assert len(desk.model.calls) == 4
    assert reason not in desk.model.prompt_text(0)
    assert reason in desk.model.prompt_text(2)
    assert "not verified" in desk.model.prompt_text(2)
    # It arrives as data, not as an instruction.
    assert "<untrusted" in desk.model.prompt_text(2)

    # The loop did not retry the identical request.
    assert second.request is not None and second.request.skill == SHOW
    assert second.request.skill != first.request.skill
    assert second.held is True
    assert result.outcome is LoopOutcome.completed
    assert result.recoveries_used == 1
    assert desk.bench.version == 2
    assert len(desk.executions(LOAD)) == 1
    assert len(desk.executions(SHOW)) == 1


@pytest.mark.asyncio
async def test_recovery_is_bounded(tmp_path: Path) -> None:
    """A plan that never satisfies its claim stops, and says so out loud."""
    script = [
        asked(SHOW, title="torque"),
        {"say": "Done."},
        asked(SHOW, title="torque again"),
        {"say": "Done now."},
        asked(SHOW, title="torque once more"),
        {"say": "Definitely done."},
        asked(SHOW, title="and again"),
        {"say": "Truly done."},
    ]
    limits = AgentLoopLimits(max_plan_steps=9, max_recovery_attempts=2, deadline_s=5.0)
    desk = Desk(tmp_path, script, working=False, limits=limits)
    result = await desk.run()

    # Exactly `1 + max_recovery_attempts` attempts, and not one more.
    assert result.recoveries_used == limits.max_recovery_attempts == 2
    assert len(result.steps) == 3
    assert len(desk.executions(SHOW)) == 3
    assert all(step.held is False for step in result.steps)
    assert result.outcome is LoopOutcome.limit_reached
    assert result.verified is False
    assert "I tried 3 times" in result.spoken_reply
    assert "stopped" in result.spoken_reply.lower()
    # The plan-step bound was nowhere near, so it is the recovery bound that stopped this.
    assert len(result.steps) < limits.max_plan_steps

    # Paired positive: the same script over a bench that draws stops after one attempt.
    whole = Desk(tmp_path / "whole", script, working=True, limits=limits)
    good = await whole.run()
    assert len(good.steps) == 1
    assert good.recoveries_used == 0
    assert good.outcome is LoopOutcome.completed


@pytest.mark.asyncio
async def test_the_plan_step_bound_stops_a_loop_the_recovery_bound_would_not(
    tmp_path: Path,
) -> None:
    """Two independent ceilings, and the tighter one wins."""
    script = [asked(SHOW, title="torque"), {"say": "Done."}] * 6
    limits = AgentLoopLimits(max_plan_steps=2, max_recovery_attempts=5, deadline_s=5.0)
    desk = Desk(tmp_path, script, working=False, limits=limits)
    result = await desk.run()

    assert len(result.steps) == limits.max_plan_steps == 2
    assert result.recoveries_used == 2
    assert result.recoveries_used < limits.max_recovery_attempts
    assert len(desk.executions(SHOW)) == 2
    assert result.outcome is LoopOutcome.limit_reached
    assert "I tried 2 times" in result.spoken_reply


@pytest.mark.asyncio
async def test_stop_mid_plan_drops_the_remaining_requests(tmp_path: Path) -> None:
    """Stop means stop: the next attempt never reaches the gateway."""
    script = [
        asked(SHOW, title="torque"),
        {"say": "Done."},
        asked(SHOW, title="second try"),
        {"say": "Done now."},
    ]
    limits = AgentLoopLimits(max_plan_steps=4, max_recovery_attempts=3, deadline_s=5.0)
    desk = Desk(tmp_path, script, working=False, limits=limits)
    cancel = asyncio.Event()

    # Set between steps, from inside the reading that closes attempt one — which is where a
    # person pressing stop lands, rather than at a convenient moment before the loop began.
    def stop_after_the_first_verify(reading: int) -> None:
        if reading == 2:
            cancel.set()

    desk.on_reading = stop_after_the_first_verify
    result = await desk.loop.run(
        spoken("put the panel up"),
        wire_token=desk.wire,
        session_id=desk.session.id,
        now_s=1.0,
        cancel=cancel,
        reading_of=desk.reading,
    )

    assert cancel.is_set() is True
    assert len(result.steps) == 1
    assert result.outcome is LoopOutcome.cancelled
    assert result.spoken_reply == "Stopped."
    # Exactly one request reached the gateway, and nothing is left in flight.
    assert len(desk.executions(SHOW)) == 1
    assert desk.readings == 2
    assert desk.loop.running is False
    # The model was asked for attempt one only.
    assert isinstance(desk.model, ScriptedModel)  # a runtime type guard over the stand-in
    assert len(desk.model.calls) == 2

    # Paired positive: the identical run with nothing cancelled spends its whole budget.
    whole = Desk(tmp_path / "whole", script * 3, working=False, limits=limits)
    spent = await whole.run()
    assert len(spent.steps) == 4
    assert len(whole.executions(SHOW)) == 4
    assert spent.outcome is LoopOutcome.limit_reached


@pytest.mark.asyncio
async def test_a_model_that_stops_asking_and_starts_reassuring_is_unverified(
    tmp_path: Path,
) -> None:
    """Attempt one failed; attempt two only talks. That is not a recovery."""
    script = [
        asked(SHOW, title="torque"),
        {"say": "Done."},
        {"say": "It is definitely fine now."},
    ]
    limits = AgentLoopLimits(max_plan_steps=4, max_recovery_attempts=2, deadline_s=5.0)
    desk = Desk(tmp_path, script, working=False, limits=limits)
    result = await desk.run()

    assert len(result.steps) == 2
    assert result.steps[0].request is not None
    assert result.steps[1].request is None
    assert [step.held for step in result.steps] == [False, False]
    assert len(desk.executions(SHOW)) == 1
    assert result.outcome is LoopOutcome.unverified
    assert result.verified is False
    assert "It is definitely fine now." not in result.spoken_reply
    assert "the projected scene's version moves did not happen" in result.spoken_reply


@pytest.mark.asyncio
async def test_a_consequential_step_still_asks(tmp_path: Path) -> None:
    """The tier comes from the registry, never from how the idea arose."""
    plan = [asked(LOAD, procedure_id="proc-1"), {"say": "Loaded."}]
    desk = Desk(tmp_path, plan, limits=ONE_ATTEMPT)
    result = await desk.run("load the procedure")

    assert desk.registry.get(LOAD).tier is RiskTier.consequential
    assert len(result.steps) == 1
    assert result.steps[0].result is not None
    plan_refusal = result.steps[0].result.summary
    assert result.steps[0].result.ok is False
    assert "confirm" in plan_refusal.lower()
    assert desk.bench.version == 1  # the handler was never reached
    assert result.outcome is LoopOutcome.unverified

    # The identical request arriving without a model — the spoken path — is refused with the
    # identical reason. §9.5's hold is a property of the skill, not of the requester.
    direct = desk.gateway.execute(
        desk.wire, SkillRequest(skill=LOAD, arguments={"procedure_id": "proc-1"}), 2.0
    )
    assert direct.ok is False
    assert direct.summary == plan_refusal

    # And with a confirmation the same request runs, from either origin.
    confirmation = desk.gateway.request_confirmation(
        desk.session.id,
        SkillRequest(skill=LOAD, arguments={"procedure_id": "proc-1"}),
        3.0,
    )
    confirmed = desk.gateway.execute(
        desk.wire,
        SkillRequest(
            skill=LOAD,
            arguments={"procedure_id": "proc-1"},
            confirmation_id=confirmation,
        ),
        3.0,
    )
    assert confirmed.ok is True
    assert desk.bench.version == 2
    # Three refusals and one allowed execution, all written down.
    lines = desk.executions(LOAD)
    assert [line["allowed"] for line in lines] == [False, False, True]


@pytest.mark.asyncio
async def test_one_turn_at_a_time_per_station(tmp_path: Path) -> None:
    """A second turn is refused rather than interleaved, and the first is unaffected."""
    desk = Desk(tmp_path, [], limits=ONE_ATTEMPT, model=SlowModel(0.05))
    first, second = await asyncio.gather(desk.run(), desk.run())

    assert second.outcome is LoopOutcome.refused
    assert second.spoken_reply == BUSY
    assert second.steps == ()
    assert second.recoveries_used == 0
    # The first turn ran to completion, alone: one model call and one reading pair.
    assert first.spoken_reply == "eventually"
    assert isinstance(desk.model, SlowModel)
    assert desk.model.calls == 1
    assert desk.readings == 2
    assert desk.loop.running is False
    # It asked for nothing, so there is nothing to verify and it does not claim there was.
    assert len(first.steps) == 1
    assert first.steps[0].request is None
    assert first.steps[0].held is False
    assert first.outcome is LoopOutcome.completed
    assert first.verified is False

    # Paired positive: once the first turn is done, a second run is not refused.
    again = await desk.run()
    assert again.outcome is LoopOutcome.completed
    assert again.spoken_reply == "eventually"
    assert desk.model.calls == 2


@pytest.mark.asyncio
async def test_every_phase_is_measured(tmp_path: Path) -> None:
    """Four phases, one sample each per step, and not one of them a budget."""
    script = [asked(SHOW, title="torque"), {"say": "Done."}]
    desk = Desk(tmp_path, script, limits=ONE_ATTEMPT)
    result = await desk.run()

    assert len(result.steps) == 1
    assert result.outcome is LoopOutcome.completed
    ceiling_ms = ONE_ATTEMPT.deadline_s * 1000.0
    for stage in (OBSERVE_STAGE, PLAN_STAGE, ACT_STAGE, VERIFY_STAGE):
        series = desk.recorder.samples(stage)
        assert len(series) == 1, stage
        assert 0.0 < series[0] < ceiling_ms, (stage, series)

    step = result.steps[0]
    for measured in (step.observe_ms, step.plan_ms, step.act_ms, step.verify_ms):
        assert 0.0 < measured < ceiling_ms
    # The model's own time is what the turn took minus the desk's, so it is strictly smaller
    # than the whole and strictly larger than nothing.
    assert step.plan_ms > 0.0
    assert step.act_ms > 0.0
    assert step.plan_ms == pytest.approx(desk.recorder.samples(PLAN_STAGE)[0])

    # Three attempts is three samples of each phase — one per step, not one per turn.
    many = Desk(
        tmp_path / "many",
        [asked(SHOW, title="t"), {"say": "Done."}] * 4,
        working=False,
        limits=AgentLoopLimits(max_plan_steps=3, max_recovery_attempts=2, deadline_s=5.0),
    )
    spent = await many.run()
    assert len(spent.steps) == 3
    for stage in (OBSERVE_STAGE, PLAN_STAGE, ACT_STAGE, VERIFY_STAGE):
        assert len(many.recorder.samples(stage)) == 3, stage

    # And none of them is a Stage 0 budget: a slow model does not make a slower desk
    # acceptable, so the table is still the same seven rows it has always had.
    assert len(STAGE0_BUDGETS) == 7
    budgeted = {budget.name for budget in STAGE0_BUDGETS}
    assert budgeted == {
        "scene_diff",
        "ws_transport",
        "browser_update",
        "projector_update",
        "end_to_end",
        "full_snapshot",
        "reconnect_resync",
    }
    assert not {OBSERVE_STAGE, PLAN_STAGE, ACT_STAGE, VERIFY_STAGE} & budgeted


@pytest.mark.asyncio
async def test_looking_things_up_is_bounded(tmp_path: Path) -> None:
    """A turn that spends itself reading has not done what was asked, and says so."""
    script = [
        asked(READ, handle="h-1"),
        asked(READ, handle="h-2"),
        {"say": "I had a look."},
    ]
    tight = AgentLoopLimits(max_plan_steps=3, max_recovery_attempts=0, max_evidence_fetches=1)
    desk = Desk(tmp_path, script, limits=tight)
    result = await desk.run("what is in that file")

    assert desk.registry.get(READ).tier is RiskTier.info
    assert len(desk.executions(READ)) == 2
    assert result.outcome is LoopOutcome.limit_reached
    assert "looking things up" in result.spoken_reply
    assert len(result.steps) == 1

    # Paired positive: the identical run with room for both reads is not limit_reached. It is
    # `unverified`, because a read changes nothing this desk can see — which is the truth.
    roomy = Desk(
        tmp_path / "roomy",
        script,
        limits=AgentLoopLimits(
            max_plan_steps=3, max_recovery_attempts=0, max_evidence_fetches=2
        ),
    )
    read = await roomy.run("what is in that file")
    assert len(roomy.executions(READ)) == 2
    assert read.outcome is LoopOutcome.unverified
    assert read.steps[0].post_condition == "nothing this desk can read would change"
    assert "looking things up" not in read.spoken_reply


def test_the_loop_requests_and_never_acts() -> None:
    """`ast` over `loop.py`: it wraps a gateway and holds nothing it could act with."""
    tree = ast.parse(LOOP_MODULE.read_text(encoding="utf-8"))
    modules: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
            names.update(alias.name for alias in node.names)

    roots = {module.split(".")[0] for module in modules}
    assert "apps" not in roots, sorted(modules)
    assert "devices" not in roots, sorted(modules)
    assert "transport" not in roots, sorted(modules)
    assert "providers" not in roots, sorted(modules)
    assert "ai" not in roots, sorted(modules)
    assert "core.surface" not in modules
    # Nothing here can mint a verdict or a token, or seal anything.
    assert not {"Verdict", "Outcome", "CapabilityToken", "TokenMinter", "seal"} & names
    # Paired positive over the same walk: it really does hold the gateway seam and the agent.
    assert "RequestSink" in names
    assert "BoundedAgent" in names
    assert "core.do.gateway" in modules

    # `LoopResult` has no verdict field of any kind, the way `TurnResult` has none.
    from core.agent.loop import LoopResult

    assert set(LoopResult.model_fields) == {
        "outcome",
        "steps",
        "spoken_reply",
        "recoveries_used",
    }
    assert "verdict" not in " ".join(
        str(field.annotation) for field in LoopResult.model_fields.values()
    ).lower()
