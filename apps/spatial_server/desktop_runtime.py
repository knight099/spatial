"""Where the host's own windows reach the gateway, and the four reasons they usually do not.

`window_group` returns `None` unless three things hold: `computer_use_enabled`, an adapter this
platform could build, and — for the two verbs — a commissioned station. `None` means every
`computer.*` window skill is refused by name, which is the state every desk in this repository is
in, because no machine here has the `computer` extra installed.

**Three skills, not four.** `register_windows` registers `computer.list_windows`,
`computer.focus_window` and `computer.close_window`. `computer.launch_app` is excluded by *not
being registered*, the way `computer.key_combination` is excluded from `PHASE_ONE_SKILLS`: it is
the one skill in this repository declaring `Capability.process_launch`, the alias allow-list it
launches from is empty on every desk, and a window adapter is not the thing that earns a process.
`processes=None` is the second half of that sentence — even if the skill were registered, the
broker it reached could launch nothing.

**Reading degrades and driving does not, and that is what makes this seam reachable at all.**
A station that has not been commissioned still gets `computer.list_windows`, because
`AppBroker.reauthorise` is asked only by the three driving skills and the list is `info` /
`screen_read`. `focus` and `close` are handed `commissioning=runtime.commissioning`, so they
refuse by *name* on an uncommissioned desk. Gating the whole group on
`CommissioningState.commissioned` was the alternative and it was rejected: no station in this
repository can be commissioned (`docs/STATUS.md`, blocker B3 — nothing headless earns
`MappingBasis.identity_verified`), so the group would always be `None` and the adapter behind it
would be a complete, tested package no running desk could reach. That is the `core/sdk/` mistake,
and it is a mistake this program is meant to stop repeating rather than repeat once more.

**The policy is `LazyGatewayPolicy`, and not a second `PolicyEngine`.** `window_group(context)` is
evaluated as an *argument* to `build_gateway`, so `context.do.gateway` is still `None` while the
broker is constructed; `pointer_runtime.LazyGatewayPolicy` resolves the gateway's own engine at
first use. A second engine would authorise against a different capability set and would never
validate a confirmation the gateway minted.

`core.computer` and `providers.desktop` are imported inside the function, as in
`pointer_runtime.py`: `apps/` ships in every edition and the industrial manifest excludes both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from apps.spatial_server.pointer_runtime import LazyGatewayPolicy
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has these packages
    from apps.spatial_server.context import ServerContext
    from core.computer.apps import AppBroker
    from core.do.registry import SkillRegistry


class WindowGroup:
    """The broker and skills the gateway should register, in the shape `SkillGroup` asks for."""

    def __init__(self, broker_obj: AppBroker) -> None:
        self._broker = broker_obj

    @property
    def broker(self) -> AppBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.computer.apps import register_windows

        register_windows(registry)


def window_group(context: ServerContext) -> WindowGroup | None:
    """The window broker and its three skills, or `None` on a desk that cannot see a window.

    Two refusals, and they are different absences: computer use is off, or this platform has no
    window host adapter — which on this machine means the `computer` extra is not installed. Both
    are `None` rather than a broker over a stand-in, because a broker over `FakeWindows` would be
    a desk that reports somebody else's screen.
    """
    if not settings.computer_use_enabled:
        return None
    runtime = context.computer
    runtime.ensure(context)
    # `ComputerRuntime.window_host`, not `build_window_host`: `cast_runtime` asks the same question
    # to say which windows a pane may show, and two adapters would be two permission prompts for
    # one access — and, worse, two window lists, so the window a skill focuses need not be the
    # window a pane is showing.
    host = runtime.window_host()
    if host is None:
        # No adapter for this platform, or the binding is not installed. Either way there is no
        # broker and no window skill is registered, so all three are refused by name.
        return None
    from core.computer.apps import AppBroker

    broker = AppBroker(
        host,
        LazyGatewayPolicy(context),
        # Nothing to launch, deliberately: see the module docstring. Passing the desk's
        # `ProcessBroker` here would put an argv behind a handle that no registered skill can
        # reach, which is a hole waiting for a fifth skill to open it.
        processes=None,
        applications=(),
        # The two verbs refuse by name until this station is commissioned. `list_windows` does not
        # ask, because a read is not driving.
        commissioning=runtime.commissioning,
    )
    return WindowGroup(broker)


__all__ = [
    "WindowGroup",
    "window_group",
]
