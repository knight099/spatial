"""Skills for stepping a procedure: the ones a voice actually asks for.

Every skill here is `info` or `reversible`, never `consequential`. That is a
constraint from above rather than an accident: these are the phrases the fast path
answers inside 50 ms, and a tier that needs a confirmation could not be answered on
that path at all. Stepping is cheap because stepping back is cheap — `sop.advance`
and `sop.go_back` are each other's reverser, as are `sop.pause` and `sop.resume`.

A refusal is a result, not an exception: the last step of a procedure is a normal
place to be, and "there is no next step" is something an operator should hear rather
than something that should look like a fault.
"""

from __future__ import annotations

from core.do.brokers.procedure import ProcedureBroker, ProcedureView
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal

NO_PROCEDURE = "No procedure is loaded on this desk."


def _broker(context: SkillContext) -> ProcedureBroker:
    broker = context.brokers.get("procedure")
    if not isinstance(broker, ProcedureBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an
        # operator can read, and a TypeError would surface as a crash.
        raise LookupError("This desk has no procedure broker")  # noqa: TRY004
    return broker


def _fields(view: ProcedureView) -> dict[str, object]:
    return {
        "stage": view.stage,
        "title": view.title,
        "step_index": view.step_index,
        "step_count": view.step_count,
        "instruction": view.instruction,
    }


def _unloaded() -> SkillResult:
    return SkillResult(ok=False, summary=NO_PROCEDURE, data={"step_index": None})


def describe(context: SkillContext, request: SkillRequest) -> SkillResult:
    view = _broker(context).view()
    if view is None:
        return _unloaded()
    return SkillResult(
        ok=True,
        summary=f"Step {view.step_index + 1} of {view.step_count}: {view.instruction}",
        data=_fields(view),
    )


def advance(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    before = broker.view()
    if before is None:
        return _unloaded()
    if not broker.advance():
        return SkillResult(
            ok=False,
            summary=f"That was the end of {before.title or 'the procedure'} — there is no next step.",
            data=_fields(before),
        )
    return describe(context, request)


def go_back(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    before = broker.view()
    if before is None:
        return _unloaded()
    if not broker.go_back():
        return SkillResult(
            ok=False,
            summary="That is the first step — there is nothing before it.",
            data=_fields(before),
        )
    return describe(context, request)


def pause(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    if broker.view() is None:
        return _unloaded()
    if not broker.pause():
        return SkillResult(ok=False, summary="The procedure is not running.")
    return describe(context, request)


def resume(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    if broker.view() is None:
        return _unloaded()
    if not broker.resume():
        return SkillResult(ok=False, summary="The procedure is not paused.")
    return describe(context, request)


def _reverse_with(skill: str, label: str) -> Reversal:
    return Reversal(skill=skill, arguments={}, label=label)


def _reverse_advance(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return _reverse_with("sop.go_back", "go back a step")


def _reverse_go_back(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return _reverse_with("sop.advance", "go forward a step again")


def _reverse_pause(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return _reverse_with("sop.resume", "carry on with the procedure")


def _reverse_resume(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return _reverse_with("sop.pause", "pause the procedure again")


def register(registry: SkillRegistry) -> None:
    registry.register(
        SkillSpec(
            name="sop.describe",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={},
            handler=describe,
            description="Say which step of the procedure the desk is on.",
        )
    )
    registry.register(
        SkillSpec(
            name="sop.advance",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={},
            handler=advance,
            description="Move the procedure on to the next step.",
            reverser=_reverse_advance,
        )
    )
    registry.register(
        SkillSpec(
            name="sop.go_back",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={},
            handler=go_back,
            description="Move the procedure back to the previous step.",
            reverser=_reverse_go_back,
        )
    )
    registry.register(
        SkillSpec(
            name="sop.pause",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={},
            handler=pause,
            description="Pause the procedure where it is.",
            reverser=_reverse_pause,
        )
    )
    registry.register(
        SkillSpec(
            name="sop.resume",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.sop_advance}),
            argument_schema={},
            handler=resume,
            description="Carry on with a paused procedure.",
            reverser=_reverse_resume,
        )
    )
