"""The procedure broker: the standard operating procedure, as a step you can move.

"Next step" is the sentence this desk exists to answer, and the procedure it steps
through lives in `ai/applications/workflow.py` — which `core/do/` may not import.
So this follows the `PanelHost` pattern exactly: the port is here, the adapter is
in the server. A second copy of the step index here would be a second answer to
"which step are we on", and that question has one answer by design.

Unlike files and panels there is no handle to mint. A desk runs one procedure at a
time, in front of whoever is standing at it, so the broker is deliberately
session-independent: `forget` is a no-op and two sessions see the same step. That
is asserted rather than assumed — `test_the_procedure_broker_is_session_independent`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from core.do.tokens import Capability


class ProcedureView(BaseModel):
    """Where the procedure is. `instruction` is a plain `str` because an operator
    typed the SOP; nothing here came from a camera or a model."""

    model_config = ConfigDict(frozen=True)

    stage: str
    title: str
    step_index: int
    step_count: int
    instruction: str


@runtime_checkable
class ProcedureHost(Protocol):
    """What the broker needs from whoever runs the procedure.

    Every mutator answers *whether it happened*. A procedure that is already at its
    last step is not an error condition — it is a desk with nothing further to do,
    and an exception there would read to an operator as a broken system.
    """

    def view(self) -> ProcedureView | None: ...

    def advance(self) -> bool: ...

    def go_back(self) -> bool: ...

    def pause(self) -> bool: ...

    def resume(self) -> bool: ...


class ProcedureBroker:
    """The one procedure on this desk, reachable from a skill and nowhere else."""

    def __init__(self, host: ProcedureHost) -> None:
        self._host = host

    @property
    def name(self) -> str:
        return "procedure"

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.sop_advance})

    def forget(self, session_id: str) -> None:
        """Nothing is minted per session, so nothing is dropped when one ends."""

    def view(self) -> ProcedureView | None:
        return self._host.view()

    def advance(self) -> bool:
        return self._host.advance()

    def go_back(self) -> bool:
        return self._host.go_back()

    def pause(self) -> bool:
        return self._host.pause()

    def resume(self) -> bool:
        return self._host.resume()


__all__ = ["ProcedureBroker", "ProcedureHost", "ProcedureView"]
