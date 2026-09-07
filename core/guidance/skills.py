"""One skill: put a procedure on the desk.

Stage 4 already registered the five that step a procedure — `sop.describe`, `sop.advance`,
`sop.go_back`, `sop.pause`, `sop.resume`, all `reversible`, all on `Capability.sop_advance`.
Stepping is not re-registered here under a second name; `tests/test_stage4_architecture.py`
asserts the SOP group is still exactly five, and a duplicate would be a second answer to
"which step are we on".

What Stage 5 adds is `guidance.load`, and its tier is the whole design:

- **`consequential`, not `reversible`.** Loading a procedure replaces what the person at the
  desk is following and forgets every part state. There is no reversal that restores the
  previous procedure's part states, and `reversible` with a reverser that does not reverse
  is worse than a confirmation.
- **Two capabilities.** `files.read` because the document is read through the Stage 3 file
  broker by handle, and `sop.advance` because the result is a procedure this desk is now
  running.
- **A handle, never a path.** The argument is a file handle the broker already minted for
  this session, so "which procedures may I load" was decided before the skill was called.

The broker is here rather than in `core/do/brokers/` deliberately: it hands over a
`Procedure`, which is a `core.guidance` type, and `core/do/` importing `core/guidance/` to
hold it would point the dependency the wrong way. `ResourceBroker` is a Protocol, so this
satisfies it structurally without either package importing the other's implementation.
"""

from __future__ import annotations

from typing import Protocol

from core.do.brokers.files import FileBroker
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.guidance.loader import ProcedureInvalid, load_procedure_file, procedure_digest
from core.guidance.models import Procedure

BROKER_NAME = "guidance"
SKILL_NAME = "guidance.load"


class ProcedureSink(Protocol):
    """Whoever holds the running procedure. `GuidanceController.load` is async, and this
    is not: installing the document is synchronous, and the perception loop draws it."""

    def install(self, procedure: Procedure) -> None: ...


class GuidanceBroker:
    """The one procedure this desk may be given, reachable from a skill and nowhere else."""

    def __init__(self, sink: ProcedureSink) -> None:
        self._sink = sink

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.sop_advance})

    def forget(self, session_id: str) -> None:
        """A desk runs one procedure in front of whoever is standing at it, so nothing
        is minted per session and nothing is dropped when one ends."""

    def install(self, procedure: Procedure) -> None:
        self._sink.install(procedure)


def _files(context: SkillContext) -> FileBroker:
    broker = context.brokers.get("files")
    if not isinstance(broker, FileBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an
        # operator can read, and a TypeError would surface as a crash.
        raise LookupError("This desk has no file broker")  # noqa: TRY004
    return broker


def _guidance(context: SkillContext) -> GuidanceBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, GuidanceBroker):
        raise LookupError("This desk has no guidance broker")  # noqa: TRY004
    return broker


def load(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Read a procedure by handle and hand it to whoever draws it."""
    files = _files(context)
    guidance = _guidance(context)
    handle = request.arguments.get("handle")
    if not isinstance(handle, str) or not handle:
        return SkillResult(ok=False, summary="A procedure is loaded by file handle.")
    try:
        procedure = load_procedure_file(files, context.session.id, handle)
    except ProcedureInvalid as error:
        return SkillResult(ok=False, summary=f"That document is not a procedure: {error}")
    guidance.install(procedure)
    return SkillResult(
        ok=True,
        summary=(
            f"Loaded {procedure.title} revision {procedure.revision}, "
            f"{procedure.total_steps} steps."
        ),
        data={
            "procedure_id": procedure.id,
            "revision": procedure.revision,
            "step_count": procedure.total_steps,
            "digest": procedure_digest(procedure),
        },
    )


def register(registry: SkillRegistry) -> None:
    registry.register(
        SkillSpec(
            name=SKILL_NAME,
            tier=RiskTier.consequential,
            capabilities=frozenset({Capability.sop_advance, Capability.files_read}),
            argument_schema={"handle": str},
            handler=load,
            description="Put a work instruction on the desk, replacing whatever it was showing.",
        )
    )


__all__ = ["BROKER_NAME", "SKILL_NAME", "GuidanceBroker", "ProcedureSink", "load", "register"]
