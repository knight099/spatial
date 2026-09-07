"""Windows and applications: the stage that opens the process gate, deliberately.

Stage 3 registered no skill that could launch anything, and said so as a gate: `Capability.
process_launch` existed, `ProcessBroker` existed, and nothing declared the capability, so no
request could reach the broker. Stage 4 kept it closed — its five SOP skills are `sop.advance`
and its neighbours. This module opens it, and the four things that make that safe here and did
not exist then are worth naming:

1. **An alias, not a command.** `ProcessBroker` fixes the whole argv at registration and `launch`
   takes the alias name and nothing else. There is no parameter for an argument, a working
   directory or an environment, so there is nothing to append a shell metacharacter to.
2. **A handle, not an alias name.** A caller does not even hold the alias: `AppBroker.
   applications` mints a per-session handle for each *configured* application, and the allow-list
   is empty by default. An unconfigured desk can launch nothing at all, and a model that read an
   alias name off a screen holds a string that opens nothing.
3. **A confirmation per call.** `computer.launch_app` is `consequential`, so the gateway demands a
   fresh single-use confirmation bound to that exact handle, and the handler re-asks.
4. **Absence on the factory build.** `core.computer` is in `INDUSTRIAL.forbidden_modules`, so no
   industrial artefact contains this file. A station that assembles things cannot launch an
   application because the code is not there, not because a flag is off.

`computer.close_window` has **no reverser**. It could plausibly have one — re-launch the same
application — but re-launching is not restoring: the document, the scroll position, the unsaved
buffer and the process id are all gone. A reverser that reported success without putting the
window back is worse than an undo button that refuses, so the tier is `consequential` and the
journal holds nothing for it.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from core.computer.models import WindowInfo
from core.computer.policy import BrokerPolicy
from core.do.audit import AuditLog
from core.do.brokers.process import ProcessBroker, UnknownAlias
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.tokens import Capability, capabilities_for

if TYPE_CHECKING:
    from core.computer.commissioning import CommissioningRecord

BROKER_NAME = "computer_apps"

LIST_SKILL = "computer.list_windows"
FOCUS_SKILL = "computer.focus_window"
CLOSE_SKILL = "computer.close_window"
LAUNCH_SKILL = "computer.launch_app"

#: The three that change the host's state. `computer.list_windows` is a read and is not one.
DRIVING_SKILLS = (FOCUS_SKILL, CLOSE_SKILL, LAUNCH_SKILL)

NO_BROKER = "This desk cannot reach the computer's windows."
NOT_PERMITTED = "This session may not drive the computer."
NO_CONFIRMATION = "That needs confirming again: one confirmation acts once."
UNKNOWN_WINDOW = "That window is not this desk's to touch."
UNKNOWN_APPLICATION = "This desk has no application by that name."
NOTHING_HAPPENED = "The window would not respond, so nothing changed."

_HANDLE_BYTES = 16


class UnknownWindow(KeyError):
    """This session has no handle for that window."""


@runtime_checkable
class WindowHost(Protocol):
    """The platform end: which windows exist, and the two things that may be done to one.

    A Protocol rather than an import of a platform package, for the reason the accessibility
    adapters are behind one: the suite runs with nothing installed. Both verbs answer whether
    anything happened, because a window that ignored a request must not be reported as closed.
    """

    def windows(self) -> tuple[WindowInfo, ...]: ...

    def focus(self, window_id: str) -> bool: ...

    def close(self, window_id: str) -> bool: ...


class FakeWindows:
    """A host made of `WindowInfo`s. The only one the suite ever reaches."""

    def __init__(self, *windows: WindowInfo) -> None:
        self._windows = list(windows)
        self.focused: list[str] = []
        self.closed: list[str] = []

    def windows(self) -> tuple[WindowInfo, ...]:
        return tuple(self._windows)

    def focus(self, window_id: str) -> bool:
        if not any(window.handle == window_id for window in self._windows):
            return False
        self.focused.append(window_id)
        return True

    def close(self, window_id: str) -> bool:
        remaining = [window for window in self._windows if window.handle != window_id]
        if len(remaining) == len(self._windows):
            return False
        self._windows = remaining
        self.closed.append(window_id)
        return True


class AppBroker:
    """What a window or application skill may reach.

    It holds no window list of its own — `WindowHost` is asked every time, so a handle minted for
    a window that has since closed resolves to nothing rather than to whatever is there now. The
    applications it will launch are the aliases it was configured with, and it launches them
    through the Stage 3 `ProcessBroker` rather than through anything of its own.
    """

    def __init__(
        self,
        host: WindowHost,
        policy: BrokerPolicy,
        *,
        processes: ProcessBroker | None = None,
        applications: Sequence[str] = (),
        commissioning: CommissioningRecord | None = None,
    ) -> None:
        self._host = host
        self._policy = policy
        self._processes = processes
        self._commissioning = commissioning
        # Empty by default, and intersected with what the process broker actually knows: naming
        # an alias here that was never registered cannot conjure one.
        known = frozenset(processes.aliases()) if processes is not None else frozenset()
        self._applications = tuple(name for name in applications if name in known)
        self._windows: dict[tuple[str, str], str] = {}
        self._apps: dict[tuple[str, str], str] = {}

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.screen_read, Capability.computer_control})

    @property
    def policy(self) -> BrokerPolicy:
        return self._policy

    @property
    def commissioning(self) -> CommissioningRecord | None:
        return self._commissioning

    def surface(self, session_id: str) -> tuple[tuple[str, WindowInfo], ...]:
        """Every window, each with a fresh handle for this session."""
        surfaced: list[tuple[str, WindowInfo]] = []
        for window in self._host.windows():
            handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
            self._windows[(session_id, handle_id)] = window.handle
            surfaced.append((handle_id, window))
        return tuple(surfaced)

    def applications(self, session_id: str) -> tuple[tuple[str, str], ...]:
        """Every configured application, each with a fresh handle for this session."""
        surfaced: list[tuple[str, str]] = []
        for alias in self._applications:
            handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
            self._apps[(session_id, handle_id)] = alias
            surfaced.append((handle_id, alias))
        return tuple(surfaced)

    def window(self, session_id: str, handle_id: str) -> WindowInfo:
        window_id = self._windows.get((session_id, handle_id))
        if window_id is None:
            raise UnknownWindow(handle_id)
        for window in self._host.windows():
            if window.handle == window_id:
                return window
        raise UnknownWindow(handle_id)

    def focus(self, session_id: str, handle_id: str) -> bool:
        return self._host.focus(self.window(session_id, handle_id).handle)

    def close(self, session_id: str, handle_id: str) -> bool:
        return self._host.close(self.window(session_id, handle_id).handle)

    def launch(self, session_id: str, handle_id: str) -> tuple[str, int]:
        """The alias this handle names, and the pid it started. Nothing else may be launched."""
        alias = self._apps.get((session_id, handle_id))
        if alias is None or self._processes is None:
            raise UnknownAlias(handle_id)
        return alias, self._processes.launch(alias)

    def application_names(self) -> tuple[str, ...]:
        return self._applications

    def forget(self, session_id: str) -> None:
        for store in (self._windows, self._apps):
            for key in [key for key in store if key[0] == session_id]:
                del store[key]

    def handle_count(self, session_id: str) -> int:
        return sum(
            1 for store in (self._windows, self._apps) for key in store if key[0] == session_id
        )


def _broker(context: SkillContext) -> AppBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, AppBroker):
        raise LookupError(NO_BROKER)  # noqa: TRY004
    return broker


def reauthorise(
    broker: AppBroker, context: SkillContext, request: SkillRequest
) -> str | None:
    """Commissioning first, then capability, then confirmation, on every call.

    The gateway asked capability and confirmation already. This asks all three again for the
    reason `GatedHostInput` does: the thing on the other side is somebody else's machine, and
    one check standing between a bug and a launched process is not a gate.
    """
    if broker.commissioning is not None:
        refusal = broker.commissioning.permits(request.skill)
        if refusal is not None:
            return refusal
    granted = capabilities_for(context.session.principal.role, broker.policy.licensed)
    if Capability.computer_control not in granted:
        return NOT_PERMITTED
    if not broker.policy.confirmations.is_valid(context.session.id, request, context.now_s):
        return NO_CONFIRMATION
    return None


def _log(
    audit: AuditLog,
    context: SkillContext,
    request: SkillRequest,
    event: str,
    *,
    allowed: bool,
    detail: Mapping[str, object] | None = None,
) -> None:
    entry: dict[str, object] = {
        "at_s": context.now_s,
        "event": event,
        "session_id": context.session.id,
        "skill": request.skill,
        # The handle a caller held. Never a window title and never an argv: a title is somebody
        # else's text and an argv is fixed at registration, so neither belongs in this line.
        "handle": str(request.arguments.get("window", request.arguments.get("app", ""))),
        "allowed": allowed,
    }
    entry.update(detail or {})
    audit.append(entry)


def list_windows(context: SkillContext, request: SkillRequest) -> SkillResult:
    """What is on the host's screen, as handles. A read: nothing is focused or launched."""
    broker = _broker(context)
    surfaced = broker.surface(context.session.id)
    return SkillResult(
        ok=True,
        summary=f"{len(surfaced)} window(s) on the computer.",
        data={
            "windows": tuple(
                {
                    "handle": handle,
                    # Somebody else wrote this title, so it travels as display text and is
                    # never compared with anything.
                    "title": window.title.as_display_text(),
                    "focused": window.focused,
                    "width_px": window.width_px,
                    "height_px": window.height_px,
                }
                for handle, window in surfaced
            )
        },
    )


def focus_window(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Bring one window to the front."""
    broker = _broker(context)
    refusal = reauthorise(broker, context, request)
    if refusal is not None:
        _log(context.audit, context, request, "computer.refused", allowed=False)
        return SkillResult(ok=False, summary=refusal)
    try:
        moved = broker.focus(context.session.id, str(request.arguments["window"]))
    except UnknownWindow:
        return SkillResult(ok=False, summary=UNKNOWN_WINDOW)
    if not moved:
        return SkillResult(ok=False, summary=NOTHING_HAPPENED)
    _log(context.audit, context, request, "computer.focused", allowed=True)
    return SkillResult(ok=True, summary="Brought that window to the front.")


def close_window(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Close one window. There is no reverser: see the module docstring."""
    broker = _broker(context)
    refusal = reauthorise(broker, context, request)
    if refusal is not None:
        _log(context.audit, context, request, "computer.refused", allowed=False)
        return SkillResult(ok=False, summary=refusal)
    try:
        shut = broker.close(context.session.id, str(request.arguments["window"]))
    except UnknownWindow:
        return SkillResult(ok=False, summary=UNKNOWN_WINDOW)
    if not shut:
        return SkillResult(ok=False, summary=NOTHING_HAPPENED)
    _log(context.audit, context, request, "computer.closed", allowed=True)
    return SkillResult(ok=True, summary="Closed that window.")


def launch_app(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Start one configured application. The argv was fixed when the alias was registered."""
    broker = _broker(context)
    refusal = reauthorise(broker, context, request)
    if refusal is not None:
        _log(context.audit, context, request, "computer.refused", allowed=False)
        return SkillResult(ok=False, summary=refusal)
    try:
        alias, pid = broker.launch(context.session.id, str(request.arguments["app"]))
    except UnknownAlias:
        known = broker.application_names()
        return SkillResult(
            ok=False,
            summary=UNKNOWN_APPLICATION
            + (
                " This desk knows: " + ", ".join(known) + "."
                if known
                else " None are configured."
            ),
        )
    _log(
        context.audit, context, request, "computer.launched", allowed=True,
        detail={"application": alias, "pid": pid},
    )
    return SkillResult(
        ok=True, summary=f"Started {alias}.", data={"application": alias, "pid": pid}
    )


#: The four window and application skills as `SkillSpec` objects, built once. `register` iterates
#: all of them; `register_windows` iterates the three a desk with a real window host offers.
#: `core.computer.pointer._build_specs` is the precedent, and the reason is the same: which skills
#: exist and which skills a station offers are two different statements.
def _build_specs() -> dict[str, SkillSpec]:
    control = frozenset({Capability.computer_control})
    return {
        LIST_SKILL: SkillSpec(
            name=LIST_SKILL,
            # A read, and the only skill in this stage that a `screen_read` licence buys on its
            # own: listing what is on a screen changes nothing on it.
            tier=RiskTier.info,
            capabilities=frozenset({Capability.screen_read}),
            argument_schema={},
            handler=list_windows,
            description="List the windows on the computer, as handles.",
        ),
        FOCUS_SKILL: SkillSpec(
            name=FOCUS_SKILL,
            tier=RiskTier.consequential,
            capabilities=control,
            argument_schema={"window": str},
            handler=focus_window,
            description="Bring a window to the front.",
        ),
        CLOSE_SKILL: SkillSpec(
            name=CLOSE_SKILL,
            # `consequential` with no reverser rather than `reversible` with a re-launch: a fresh
            # window is not the window that was closed.
            tier=RiskTier.consequential,
            capabilities=control,
            argument_schema={"window": str},
            handler=close_window,
            description="Close a window.",
        ),
        LAUNCH_SKILL: SkillSpec(
            name=LAUNCH_SKILL,
            tier=RiskTier.consequential,
            # The one skill in this repository that declares `process_launch`, and it takes a
            # handle for an alias somebody configured — never a command line.
            capabilities=control | {Capability.process_launch},
            argument_schema={"app": str},
            handler=launch_app,
            description="Start a configured application.",
        ),
    }


_SPECS = _build_specs()


def register(registry: SkillRegistry) -> None:
    """Register the four window and application skills. Called at the edge."""
    for spec in _SPECS.values():
        registry.register(spec)


#: What a desk with a real window host registers. `computer.launch_app` is excluded by *not being
#: here*, which is the same statement `PHASE_ONE_SKILLS` makes about `computer.key_combination`:
#: it stays defined, tested and unregistered. Launching is the one skill in this repository that
#: declares `Capability.process_launch`, and a window adapter is not the thing that earns it — the
#: allow-list it launches from is empty on every desk, so registering it would offer an operator a
#: skill whose only possible answer is that nothing is configured.
WINDOW_SKILLS = (LIST_SKILL, FOCUS_SKILL, CLOSE_SKILL)


def register_windows(registry: SkillRegistry) -> None:
    """Register only the three skills a station with a real window host offers.

    `register` is unchanged and still registers all four: `tests/test_stage10_architecture.py`
    pins that inventory and its tier table, which is the *definition* of these skills rather than
    a statement about which desk offers them.
    """
    for name in WINDOW_SKILLS:
        registry.register(_SPECS[name])


__all__ = [
    "BROKER_NAME",
    "CLOSE_SKILL",
    "DRIVING_SKILLS",
    "FOCUS_SKILL",
    "LAUNCH_SKILL",
    "LIST_SKILL",
    "NOTHING_HAPPENED",
    "NOT_PERMITTED",
    "NO_BROKER",
    "NO_CONFIRMATION",
    "UNKNOWN_APPLICATION",
    "UNKNOWN_WINDOW",
    "WINDOW_SKILLS",
    "AppBroker",
    "FakeWindows",
    "UnknownWindow",
    "WindowHost",
    "close_window",
    "focus_window",
    "launch_app",
    "list_windows",
    "reauthorise",
    "register",
    "register_windows",
]
