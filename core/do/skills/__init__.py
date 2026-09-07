"""The built-in skills. Registering them is one call, so there is one list.

`do.undo` is not here. Undoing re-enters the gateway, and a handler cannot reach
the gateway by design — see `core/do/gateway.py`. Describing the next undo is a
read, so `do.undo_describe` is a real skill.
"""

from __future__ import annotations

from core.do.brokers.history import UndoBroker
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.skills import files as file_skills
from core.do.skills import sop as sop_skills
from core.do.skills import surface as surface_skills
from core.do.tokens import Capability


def describe_undo(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = context.brokers.get("undo")
    if not isinstance(broker, UndoBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an
        # operator can read, and a TypeError would surface as a crash.
        raise LookupError("This desk has no undo journal")  # noqa: TRY004
    entry = broker.peek(context.session.id, context.now_s)
    if entry is None:
        return SkillResult(ok=True, summary="There is nothing to undo.", data={"label": None})
    return SkillResult(
        ok=True,
        summary=f"Undo: {entry.reversal.label or entry.reversal.skill}",
        data={"label": entry.reversal.label, "skill": entry.skill, "entry_id": entry.entry_id},
    )


def register_builtin_skills(registry: SkillRegistry) -> None:
    surface_skills.register(registry)
    file_skills.register(registry)
    sop_skills.register(registry)
    registry.register(
        SkillSpec(
            name="do.undo_describe",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.surface_read}),
            argument_schema={},
            handler=describe_undo,
            description="Say what undo would do next.",
        )
    )


__all__ = ["describe_undo", "register_builtin_skills"]
