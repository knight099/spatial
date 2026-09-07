"""Where a browser reaches the gateway, and the three reasons it usually does not.

`browser_group` returns `None` unless three things hold: `computer_use_enabled`, a configured
debugging port, and a `websockets` install behind `build_browser`. `None` means all four `browser.*`
skills are refused by *name*, which is the state of every desk in this repository — no station here
has a port configured, and the default is `0` deliberately.

**Four skills, and the read is one of them.** `browser.read` is `info` / `screen_read` and
`reauthorise` never asks about it; `navigate`, `fill` and `click` are `consequential` and re-ask the
capability *and* the confirmation from inside each handler. So this seam has the shape
`desktop_runtime.py` has: reading degrades and driving does not. The commissioning record goes to
the broker rather than gating the group, for the same reason — no station in this repository can be
commissioned (`docs/STATUS.md`, blocker B3), so a group gated on it would always be `None` and the
adapter behind it would be a package no desk can reach.

**The allow-list is what makes the group worth having.** `computer_browser_origins` is empty by
default, so a desk that attaches to a browser can read a page and go nowhere. That is not caution
about typos: the desk reads pages, a page can say "open this address to continue", and the only way
that text could act is by becoming an argument. An origin handle cannot be produced by reading a
page — only by a person having written the origin into this station's configuration.

**The policy is `LazyGatewayPolicy`, and not a second `PolicyEngine`.** `browser_group(context)` is
evaluated as an *argument* to `build_gateway`, so `context.do.gateway` is still `None` while the
broker is built.

`core.computer` and `providers.browser` are imported inside the function, as in `pointer_runtime.py`
and `desktop_runtime.py`: `apps/` ships in every edition and the industrial manifest excludes both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from apps.spatial_server.pointer_runtime import LazyGatewayPolicy
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has these packages
    from apps.spatial_server.context import ServerContext
    from core.computer.browser import BrowserBroker
    from core.do.registry import SkillRegistry


class BrowserGroup:
    """The broker and skills the gateway should register, in the shape `SkillGroup` asks for."""

    def __init__(self, broker_obj: BrowserBroker) -> None:
        self._broker = broker_obj

    @property
    def broker(self) -> BrowserBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.computer.browser import register

        register(registry)


def browser_group(context: ServerContext) -> BrowserGroup | None:
    """The browser broker and its four skills, or `None` on a desk that can reach no browser.

    Two refusals, and they are different absences: computer use is off, or nothing this desk could
    attach to — no port configured, or no `websockets` behind the seam. Both are `None` rather than
    a broker over `FakeBrowser`, because a broker over a fake is a desk that reports it navigated.
    """
    if not settings.computer_use_enabled:
        return None
    from providers.browser.base import BrowserUnavailable, build_browser

    try:
        browser = build_browser(
            port=settings.computer_browser_debug_port,
            timeout_s=settings.computer_browser_timeout_s,
        )
    except BrowserUnavailable:
        # No port, or no protocol library. Either way there is no broker and no browser skill is
        # registered, so all four are refused by name.
        return None
    runtime = context.computer
    runtime.ensure(context)
    from core.computer.browser import BrowserBroker

    broker = BrowserBroker(
        browser,
        LazyGatewayPolicy(context),
        # Empty unless a person configured one. `origin_names()` is what a refusal lists back.
        origins=tuple(settings.computer_browser_origins),
        # The three driving skills refuse by name until this station is commissioned.
        # `browser.read` does not ask, because a read is not driving.
        commissioning=runtime.commissioning,
    )
    return BrowserGroup(broker)


__all__ = [
    "BrowserGroup",
    "browser_group",
]
