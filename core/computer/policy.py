"""The two things a broker in this package asks a policy for, and nothing else.

Type-only narrowing of `core.do.policy.PolicyEngine`, which satisfies it structurally. It exists
because the gateway's own engine does not exist yet when its brokers are built: every group under
`apps/spatial_server/` is evaluated as an *argument* to `build_gateway`, so `context.do.gateway` is
still `None` while a broker is constructed. `pointer_runtime.LazyGatewayPolicy` hands in an object
that reaches `context.do.gateway.policy` at first *use* instead, on the `LazyAdvanceGate` precedent
in `verify_runtime.py`.

A *second* `PolicyEngine` is not an option, and that is the whole reason this Protocol is here
rather than a concrete type in three signatures: a second engine would authorise against a
different capability set, and a confirmation the gateway minted would never validate in another
store, so every consequential call would refuse for a reason that names nothing true.

Written as one Protocol for the package rather than one per broker. It arrived as
`core.computer.pointer.PointerPolicy` with a single caller; the window host adapter made
`AppBroker` the second, and `BrowserBroker` asks the same two questions in the same two lines.
Three brokers narrowing the same engine three ways would be three answers to "what may this
principal spend here".
"""

from __future__ import annotations

from typing import Protocol

from core.do.policy import ConfirmationStore
from core.do.tokens import Capability


class BrokerPolicy(Protocol):
    """What the gateway licensed, and what this session has already confirmed."""

    @property
    def licensed(self) -> frozenset[Capability]: ...

    @property
    def confirmations(self) -> ConfirmationStore: ...


__all__ = [
    "BrokerPolicy",
]
