"""Supervising somebody else's program: what it is allowed to spend, and what its output becomes.

Two halves, and the split is Stage 7's: `AppProcess` is a **port** — start it, write a line, read
the lines it has, kill it — and the real subprocess adapter lives outside `core/` in
`providers/apps/subprocess.py`. Everything in this module is policy over that port, so the whole of
the supervision, the limits, the capability arithmetic and the translation is testable with
`FakeAppProcess` and no child process anywhere.

What the host actually guarantees, and why each one is here rather than one layer down:

**An app is never awaited.** `tick` bounds its read at `AppLimits.call_timeout_s` and, on a miss,
returns *the previous frame's elements*. The desk keeps showing what the app last drew, the fast
loop is untouched, and a third-party `while True` cannot become the desk's latency. Missing enough
frames in a row is `AppStatus.failed`, which clears the elements: a frozen last frame is a lie about
a dead program.

**Its output is clipped, not trusted.** `AppElement.bounds_mm` is panel-local — the protocol has no
desk coordinate, so an app cannot *express* a request to draw elsewhere — and `scene_elements`
offsets into the panel and intersects with it anyway. Structural containment plus enforced
containment, because one check is one bug away from none. An element entirely outside its panel is
dropped rather than shrunk to a sliver; an element half outside keeps the half that is inside.

**Its ids are namespaced.** `app-{app_id}-{id}` on the way out, so two apps both calling something
`root` cannot collide, and `SceneStore` cannot be made to refuse a duplicate id by a second app
guessing the first one's.

**Its z is forced into its panel's band.** An app cannot raise itself above the desk's own UI, so a
panel cannot imitate a warning by being drawn over one.

**The grant is an intersection of four sets and never a union.** `app_capabilities` is
`manifest.requested & user_granted & capabilities_for(role, licensed) & GRANTABLE_CAPABILITIES`, so
no term can widen another: a manifest asking for more than was granted gets the grant, a grant wider
than the role gets the role, and the unaskable set is subtracted last whatever the other three say.

**The host's own capability check is not the only one.** A `CallSkill` outside the grant is refused
here *and* would be refused by `DoGateway` if it got through — the host's check exists so an app
learns "you were not granted this" instead of a gateway denial, not because the gateway's check is
optional. The token, the policy, the audit line and the tier are all still the gateway's.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import Protocol

from core.do.identity import Role
from core.do.registry import SkillRegistry, SkillRequest, UnknownSkill
from core.do.registry import SkillResult as GatewayResult
from core.do.tokens import Capability, capabilities_for
from core.sdk.bundle import Bundle
from core.sdk.limits import AppLimits, AppStatus, RateLimiter
from core.sdk.manifest import API_VERSION, GRANTABLE_CAPABILITIES, AppId, AppManifest
from core.sdk.protocol import (
    MAX_ELEMENTS_PER_PANEL,
    AppElement,
    AppElementKind,
    AppInputEvent,
    AppToHost,
    CallSkill,
    HostToApp,
    Input,
    Log,
    LogLevel,
    ProtocolError,
    Ready,
    SetPanelElements,
    Started,
    Stopping,
    app_text,
    decode,
    encode,
)
from core.sdk.protocol import SkillResult as SkillResultMessage
from core.shell.models import Panel
from core.surface.scene import ElementKind, RectMM, SceneElement

#: How many z values one panel owns. An app's own `z` is 0–99 by the protocol's grammar and is
#: reduced into this band regardless, so `panel.z` alone decides what an app is drawn over.
Z_BAND = 100

#: How many log lines from one app the host keeps. A log is for a person reading it now; an app
#: that wants a record of its own asks a skill for one.
MAX_KEPT_LOGS = 200

#: What each app kind becomes in the Stage 0 scene. No kind is added for an app: `AppElementKind`
#: is a strict subset of what the desk already draws, so nothing a third party sends can reach a
#: renderer path the first-party UI does not already use.
KINDS: Mapping[AppElementKind, ElementKind] = {
    AppElementKind.rect: "rect",
    AppElementKind.text: "text",
    # An open polyline, whose geometry travels as `style["points"]` — the same channel
    # `core/guidance/render.py` uses, rather than a second way to describe a line.
    AppElementKind.line: "arrow",
    AppElementKind.image_ref: "image",
}


class AppTimeout(RuntimeError):
    """The app did not answer inside the budget. Not an error about the app's *code*."""


class AppProcess(Protocol):
    """A running app, as the host needs it. Lines in, lines out, and a way to end it."""

    @property
    def running(self) -> bool: ...

    async def start(self, *, timeout_s: float) -> None: ...

    async def send(self, line: bytes) -> None: ...

    async def lines(self, *, timeout_s: float) -> tuple[bytes, ...]:
        """Whatever complete lines have arrived, or `AppTimeout` if the app is mid-sentence."""
        ...

    async def stop(self, *, grace_s: float) -> None:
        """Ask, then insist. An implementation that only asks is not one."""
        ...


class SkillGateway(Protocol):
    """The one thing the host wants from `DoGateway`, in the gateway's own shape."""

    def execute(self, wire_token: str, request: SkillRequest, now_s: float) -> GatewayResult: ...


class FakeAppProcess:
    """An app that says exactly what a test told it to. The suite's only app.

    `timeouts` is a count rather than a flag so "three frames in a row" is expressible, which is
    what the failure ceiling is measured against.
    """

    def __init__(self, *, running: bool = True) -> None:
        self.running_flag = running
        self.sent: list[bytes] = []
        self.outbox: list[bytes] = []
        self.timeouts = 0
        self.starts = 0
        self.graces: list[float] = []

    @property
    def running(self) -> bool:
        return self.running_flag

    def queue(self, *messages: AppToHost) -> None:
        self.outbox.extend(encode(message) for message in messages)

    def queue_raw(self, *lines: bytes) -> None:
        self.outbox.extend(lines)

    async def start(self, *, timeout_s: float) -> None:
        self.starts += 1
        self.running_flag = True

    async def send(self, line: bytes) -> None:
        if not self.running_flag:
            raise OSError("the app is not running")
        self.sent.append(line)

    async def lines(self, *, timeout_s: float) -> tuple[bytes, ...]:
        if self.timeouts > 0:
            self.timeouts -= 1
            raise AppTimeout(f"nothing within {timeout_s} s")
        drained = tuple(self.outbox)
        self.outbox.clear()
        return drained

    async def stop(self, *, grace_s: float) -> None:
        self.graces.append(grace_s)
        self.running_flag = False


def app_capabilities(
    manifest: AppManifest,
    granted: frozenset[Capability],
    role: Role,
    licensed: frozenset[Capability],
) -> frozenset[Capability]:
    """The effective grant: four narrowings, and no term can widen another.

    `GRANTABLE_CAPABILITIES` is subtracted last as well as refused at manifest load, because the
    grant reaching here came from a person and a person can be offered a list by something other
    than a consent dialogue.
    """
    return (
        manifest.requested
        & granted
        & capabilities_for(role, licensed)
        & GRANTABLE_CAPABILITIES
    )


def element_z(panel_z: int, requested: int) -> int:
    """An app's `z` inside its panel's band, whatever it asked for."""
    return panel_z * Z_BAND + max(0, min(requested, Z_BAND - 1))


def clip_to_panel(panel: RectMM, bounds_mm: RectMM) -> RectMM | None:
    """Panel-local bounds as desk bounds, intersected with the panel. `None` if nothing is left."""
    left = max(panel.x_mm, panel.x_mm + bounds_mm.x_mm)
    top = max(panel.y_mm, panel.y_mm + bounds_mm.y_mm)
    right = min(panel.x_mm + panel.w_mm, panel.x_mm + bounds_mm.x_mm + bounds_mm.w_mm)
    bottom = min(panel.y_mm + panel.h_mm, panel.y_mm + bounds_mm.y_mm + bounds_mm.h_mm)
    if right <= left or bottom <= top:
        return None
    return RectMM(x_mm=left, y_mm=top, w_mm=right - left, h_mm=bottom - top)


def scene_element(app_id: AppId, panel: Panel, element: AppElement) -> SceneElement | None:
    """One app element as one desk element, or `None` if it fell outside its panel entirely."""
    bounds = clip_to_panel(panel.bounds_mm, element.bounds_mm)
    if bounds is None:
        return None
    style: dict[str, str | float | int | bool] = {}
    if element.kind is AppElementKind.line:
        # The clipped box's diagonal, in element-local millimetres, which is what the renderer
        # reads. Clipping the box clips the line, rather than leaving a line drawn past its own
        # element's edge where nothing bounds it.
        style["points"] = f"0,0 {bounds.w_mm:.3f},{bounds.h_mm:.3f}"
    if element.image_hash is not None:
        # The hash and no URL: serving an app's own bundled bytes is Task 5's route, which does
        # not exist yet, so the desk names the picture it cannot yet fetch rather than inventing
        # a path to it.
        style["content-hash"] = element.image_hash
    return SceneElement(
        id=f"app-{app_id}-{element.id}",
        kind=KINDS[element.kind],
        bounds=bounds,
        z=element_z(panel.z, element.z),
        content=None if element.text is None else element.text.as_display_text(),
        style=style,
        interactive=element.interactive,
    )


def scene_elements(
    app_id: AppId, panel: Panel, elements: Sequence[AppElement]
) -> tuple[SceneElement, ...]:
    """A panel's worth of app elements, namespaced, clipped, banded and dropped where empty."""
    translated = (scene_element(app_id, panel, element) for element in elements)
    return tuple(element for element in translated if element is not None)


def _scalars(
    arguments: Mapping[str, object],
) -> dict[str, str | bool | int | float] | None:
    """The gateway's arguments are scalars. A nested one is refused here, not flattened.

    The protocol keeps `JsonValue` so there is one scalar rule on the desk rather than two that
    could drift; this is where the app is told which one it broke.
    """
    scalars: dict[str, str | bool | int | float] = {}
    for key, value in arguments.items():
        if isinstance(value, bool | int | float | str):
            scalars[key] = value
        else:
            return None
    return scalars


class AppHost:
    """One app, supervised. Nothing here trusts the app and nothing here waits for it."""

    def __init__(
        self,
        bundle: Bundle,
        process: AppProcess,
        gateway: SkillGateway,
        registry: SkillRegistry,
        *,
        wire_token: str,
        panel: Panel,
        granted: frozenset[Capability],
        role: Role,
        licensed: frozenset[Capability],
        limits: AppLimits | None = None,
    ) -> None:
        self._bundle = bundle
        self._process = process
        self._gateway = gateway
        self._registry = registry
        self._wire_token = wire_token
        self._panel = panel
        self._limits = limits or AppLimits()
        self._granted = app_capabilities(bundle.manifest, granted, role, licensed)
        self._messages = RateLimiter(self._limits.max_messages_per_s, 1.0)
        self._skills = RateLimiter(float(self._limits.max_skill_calls_per_minute), 60.0)
        self._status = AppStatus.starting
        self._last_error: str | None = None
        self._elements: tuple[SceneElement, ...] = ()
        self._failures = 0
        self._logs: list[tuple[LogLevel, str]] = []
        self._protocol_errors: list[str] = []
        self._truncated = 0

    # --- What a supervisor is asked ------------------------------------------------

    @property
    def app_id(self) -> AppId:
        return self._bundle.manifest.app_id

    @property
    def status(self) -> AppStatus:
        return self._status

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def granted(self) -> frozenset[Capability]:
        return self._granted

    @property
    def elements(self) -> tuple[SceneElement, ...]:
        return self._elements

    @property
    def logs(self) -> tuple[tuple[LogLevel, str], ...]:
        return tuple(self._logs)

    @property
    def protocol_errors(self) -> tuple[str, ...]:
        return tuple(self._protocol_errors)

    @property
    def dropped_messages(self) -> int:
        return self._messages.dropped

    @property
    def truncated_elements(self) -> int:
        return self._truncated

    # --- Lifecycle -----------------------------------------------------------------

    async def start(self) -> None:
        """Launch, tell the app what it got, and wait once for `ready`. Only once."""
        self._status = AppStatus.starting
        await self._process.start(timeout_s=self._limits.start_timeout_s)
        await self._write(
            Started(
                panel_id=self._panel.id,
                size_mm=(self._panel.bounds_mm.w_mm, self._panel.bounds_mm.h_mm),
                capabilities=self._granted,
            )
        )
        try:
            first = await self._process.lines(timeout_s=self._limits.start_timeout_s)
        except AppTimeout:
            await self._fail(
                f"the app did not say it was ready within {self._limits.start_timeout_s:.0f} "
                "seconds of starting"
            )
            return
        for line in first:
            message = self._decode(line)
            if isinstance(message, Ready):
                if message.api_version != API_VERSION:
                    await self._fail(
                        f"the app speaks app protocol {message.api_version} and this desk "
                        f"speaks {API_VERSION}"
                    )
                    return
                self._status = AppStatus.running
                return
        await self._fail("the app's first message was not `ready`, so it was never started")

    async def stop(self, reason: str) -> None:
        """Say why, then end it. The `stopping` message is sent before the signal, not instead."""
        if self._process.running:
            with contextlib.suppress(OSError, AppTimeout, ProtocolError):
                await self._write(Stopping(reason=(reason or "the desk stopped this app")[:256]))
            await self._process.stop(grace_s=self._limits.call_timeout_s)
        self._elements = ()
        self._status = AppStatus.stopped

    async def deliver(self, event: AppInputEvent) -> bool:
        """Tell the app somebody touched its panel. `False` if there was nobody to tell."""
        if self._status not in (AppStatus.running, AppStatus.throttled):
            return False
        try:
            await self._write(Input(panel_id=self._panel.id, event=event))
        except OSError:
            await self._fail("the app's input pipe closed")
            return False
        return True

    async def tick(self, now_s: float) -> tuple[SceneElement, ...]:
        """One frame's worth of the app, bounded. Returns what the desk should draw for it."""
        if self._status in (AppStatus.stopped, AppStatus.failed):
            return ()
        if not self._process.running:
            await self._fail("the app exited on its own")
            return ()
        try:
            lines = await self._process.lines(timeout_s=self._limits.call_timeout_s)
        except AppTimeout:
            await self._miss()
            return self._elements
        self._failures = 0
        if self._status is AppStatus.throttled:
            self._status = AppStatus.running
        for line in lines:
            if not self._messages.allow(now_s):
                # Every dropped line is still counted, so a flood is reportable as a number
                # rather than as "we stopped reading at some point".
                self._status = AppStatus.throttled
                continue
            await self._handle(line, now_s)
        return self._elements

    # --- Internals -----------------------------------------------------------------

    async def _write(self, message: HostToApp) -> None:
        await self._process.send(encode(message))

    def _decode(self, line: bytes) -> AppToHost | HostToApp | None:
        try:
            return decode(line)
        except ProtocolError as error:
            self._protocol_errors.append(str(error))
            return None

    def _note(self, level: LogLevel, text: str) -> None:
        self._logs.append((level, text))
        del self._logs[: max(0, len(self._logs) - MAX_KEPT_LOGS)]

    async def _miss(self) -> None:
        self._failures += 1
        reason = (
            f"the app did not answer within {self._limits.call_timeout_s:.2f} seconds, "
            f"{self._failures} frame(s) in a row"
        )
        if self._failures >= self._limits.max_consecutive_failures:
            await self._fail(reason)
            return
        self._status = AppStatus.throttled
        self._last_error = reason

    async def _fail(self, reason: str) -> None:
        """Terminal. The elements go with it: a frozen last frame outlives the program."""
        self._status = AppStatus.failed
        self._last_error = reason
        self._elements = ()
        if self._process.running:
            await self._process.stop(grace_s=self._limits.call_timeout_s)

    async def _handle(self, line: bytes, now_s: float) -> None:
        message = self._decode(line)
        if isinstance(message, SetPanelElements):
            self._draw(message)
        elif isinstance(message, CallSkill):
            await self._call(message, now_s)
        elif isinstance(message, Log):
            self._note(message.level, message.message.as_display_text())
        elif message is not None:
            # `ready` after start, or a host-to-app message sent back at us. Both are the app
            # speaking out of turn, and neither is something to act on.
            self._protocol_errors.append(
                f"an app cannot send {type(message).__name__} at this point"
            )

    def _draw(self, message: SetPanelElements) -> None:
        if message.panel_id != self._panel.id:
            self._protocol_errors.append(
                f"this app has panel {self._panel.id!r} and drew into {message.panel_id!r}"
            )
            return
        elements = message.elements
        if len(elements) > MAX_ELEMENTS_PER_PANEL:
            # Truncated and logged, never refused: an app that drew one control too many should
            # lose the control rather than the panel.
            self._truncated += len(elements) - MAX_ELEMENTS_PER_PANEL
            self._note(
                LogLevel.warning,
                f"{len(elements)} elements sent and a panel holds {MAX_ELEMENTS_PER_PANEL}",
            )
            elements = elements[:MAX_ELEMENTS_PER_PANEL]
        self._elements = scene_elements(self.app_id, self._panel, elements)

    async def _reply(self, call_id: str, *, ok: bool, detail: str) -> None:
        with contextlib.suppress(OSError):
            await self._write(
                SkillResultMessage(
                    call_id=call_id,
                    ok=ok,
                    value=detail if ok else None,
                    error=None if ok else detail,
                )
            )

    async def _call(self, message: CallSkill, now_s: float) -> None:
        if not self._skills.allow(now_s):
            await self._reply(
                message.call_id,
                ok=False,
                detail=(
                    f"this app may call {self._limits.max_skill_calls_per_minute} skills a "
                    "minute and has used them"
                ),
            )
            return
        try:
            spec = self._registry.get(message.skill)
        except UnknownSkill:
            await self._reply(
                message.call_id, ok=False, detail=f"there is no skill called {message.skill!r}"
            )
            return
        missing = spec.capabilities - self._granted
        if missing:
            # The host's own check, so the app hears which capability it lacks. The gateway
            # would refuse this too; that is the point, not a redundancy to remove.
            await self._reply(
                message.call_id,
                ok=False,
                detail=(
                    f"{message.skill} needs "
                    f"{', '.join(sorted(capability.value for capability in missing))}, which "
                    "this app was not granted"
                ),
            )
            return
        arguments = _scalars(message.arguments)
        if arguments is None:
            await self._reply(
                message.call_id,
                ok=False,
                detail="a skill argument is a string, a number or a boolean and nothing nested",
            )
            return
        request = SkillRequest(
            skill=message.skill,
            arguments=arguments,
            rationale=app_text(f"asked for by the installed app {self.app_id}"),
        )
        try:
            result = self._gateway.execute(self._wire_token, request, now_s)
        except (LookupError, ValueError, PermissionError, OSError) as error:
            await self._fail(f"the desk could not authorise this app's skill calls: {error}")
            return
        await self._reply(message.call_id, ok=result.ok, detail=result.summary)


__all__ = [
    "KINDS",
    "MAX_KEPT_LOGS",
    "Z_BAND",
    "AppHost",
    "AppProcess",
    "AppTimeout",
    "FakeAppProcess",
    "SkillGateway",
    "app_capabilities",
    "clip_to_panel",
    "element_z",
    "scene_element",
    "scene_elements",
]
