"""Where a real mouse reaches the gateway, and the four reasons it usually does not.

`pointer_group` returns `None` unless all four hold: `computer_pointer_enabled`, a real
`PointerSink` this platform could build, a *commissioned* station, and something to point at.
`None` means every `computer.*` skill is refused by name, which is the fail-closed default and
the state every desk in this repository is in.

The policy is the one collaborator that cannot be read here. `pointer_group(context)` is
evaluated as an *argument* to `build_gateway`, so `context.do.gateway` is still `None` while it
runs: reading `.policy` at construction raised `AttributeError` and took the desk down on
exactly the commissioned, pointer-enabled station this module exists for. `LazyGatewayPolicy`
resolves it at first *use* instead, the way `LazyAdvanceGate` in `verify_runtime.py` already
does for the same each-holds-the-other bootstrap. It must be the gateway's *own* engine: a
second `PolicyEngine` would authorise against a different capability set, and a confirmation
the gateway minted would never validate in another store, so every consequential pointer
action would refuse for a reason that names nothing true.

`core.computer` and `providers.pointer` are imported inside functions, as in
`computer_runtime.py`: `apps/` ships in every edition and both are excluded from the industrial
one.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from core.config import settings
from core.do.policy import ConfirmationStore, PolicyEngine
from core.do.tokens import Capability

if TYPE_CHECKING:  # pragma: no cover - import cycle, and the industrial build has no pointer
    from apps.spatial_server.context import ServerContext
    from core.computer.pointer import PointerBroker
    from core.do.registry import SkillRegistry

NO_POLICY = (
    "This desk's Do gateway has not finished building, so a pointer skill cannot be "
    "authorised yet."
)


class PolicyNotReady(RuntimeError):
    """The gateway does not exist yet, so there is no policy to ask.

    Unreachable from a handler: a skill only runs *through* the gateway, so by then it is
    built. Raised rather than answered with an empty capability set, because a policy that
    refuses everything and a policy that is not there yet are different states, and only one
    of them is a programming error.
    """


class LazyGatewayPolicy:
    """The gateway's own `PolicyEngine`, reached on use rather than held at construction.

    Satisfies `core.computer.pointer.PointerPolicy` structurally, which is why nothing here
    imports `core.computer`.
    """

    def __init__(self, context: ServerContext) -> None:
        self._context = context

    def engine(self) -> PolicyEngine:
        """The one `PolicyEngine` this desk has. Public so a test can assert the identity."""
        gateway = self._context.do.gateway
        if gateway is None:
            raise PolicyNotReady(NO_POLICY)
        return gateway.policy

    @property
    def licensed(self) -> frozenset[Capability]:
        return self.engine().licensed

    @property
    def confirmations(self) -> ConfirmationStore:
        return self.engine().confirmations


class PointerGroup:
    """The broker and skills the gateway should register, in the shape `SkillGroup` asks for."""

    def __init__(self, broker_obj: PointerBroker) -> None:
        self._broker = broker_obj

    @property
    def broker(self) -> PointerBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.computer.pointer import register_pointer

        register_pointer(registry)


def pointer_group(context: ServerContext) -> PointerGroup | None:
    """The broker and skills the gateway should register, or `None` on a desk with no pointer.

    Four refusals, and each is a different thing being absent: the setting, an adapter this
    platform could build, a commissioned station, and a display or window to point inside. The
    last is not a special case of the others — a desk that lost its display has nothing to
    point *at*, and a stand-in target host would be a station that reports it drove something.
    """
    if not settings.computer_pointer_enabled:
        return None
    from providers.pointer.base import PointerUnavailable, build_pointer

    runtime = context.computer
    runtime.ensure(context)
    try:
        sink = build_pointer()
    except PointerUnavailable:
        # No adapter for this platform, or the `computer` extra is not installed. Either way,
        # there is no broker and no skill is registered.
        return None
    from core.computer.commissioning import CommissioningCheck, CommissioningState

    if runtime.commissioning is None:
        return None
    # The one check this station can prove by itself, recorded by the thing that proved it: a
    # real `PointerSink` for this platform was built without raising. The other two Task 9
    # names — `coordinate_mapping_verified` and `revocation_verified` — need a measurement on a
    # bench and stay unrecorded, because recording either from a configured value would assert
    # something nobody observed.
    runtime.commissioning.record(CommissioningCheck.pointer_adapter_verified, time.monotonic())
    if runtime.commissioning.state is not CommissioningState.commissioned:
        # At least one of the seven checks is missing. The gateway then refuses every
        # `computer.*` skill by name, `computer.revoke` excepted.
        return None
    if runtime.display_host is None or not runtime.display_host.targets():
        # Nothing to point at: no host at all, or one whose display source answered `()`. A
        # station commissioned while a display was plugged in and driven after it was unplugged
        # reaches here, and a broker over an empty target host would surface no handle and
        # refuse every call with `UNKNOWN_TARGET` — a reason that describes the handle rather
        # than the missing display.
        return None
    # All seven gates from Tasks 1, 3, 5, 6 and 7: commissioning, observations, mapping,
    # tolerance, lock, stop and outcomes. `PointerBroker` takes them all and builds
    # `GatedPointer` internally, and this is the *only* place on a running desk that constructs
    # one — which is what makes the chain complete, because six of the seven do not default to
    # refusing. Only `mapping=None` refuses (`MAPPING_UNKNOWN`); `commissioning=`,
    # `observations=`, `lock=`, `stop=` and `outcomes=` are `if … is not None:` guards, so an
    # omitted one is *skipped*, and `tolerance_px` is a plain 2.0 that cannot refuse anything.
    # So a second composition site that wires a measured mapping and omits `stop=` gets a
    # pointer no emergency stop can halt and a `computer.revoke` that engages nothing; one that
    # omits `commissioning=` drives an uncommissioned station; one that omits `observations=`
    # accepts a coordinate read from no observation at all; one that omits `lock=` lets a click
    # interleave with a drag; one that omits `outcomes=` drives the host and records no
    # `ActionResult`. Each silently. `tests/test_stage13_broker_defaults.py` pins both halves —
    # what each omission really does, and that this call passes all seven.
    from core.computer.pointer import PointerBroker

    broker = PointerBroker(
        sink,
        LazyGatewayPolicy(context),
        runtime.display_host,
        commissioning=runtime.commissioning,
        observations=runtime.model,
        mapping=runtime.mapping,
        tolerance_px=settings.computer_pointer_tolerance_px,
        lock=runtime.lock,
        stop=runtime.stop,
        outcomes=runtime,
    )
    return PointerGroup(broker)


__all__ = [
    "NO_POLICY",
    "LazyGatewayPolicy",
    "PointerGroup",
    "PolicyNotReady",
    "pointer_group",
]
