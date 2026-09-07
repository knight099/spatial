"""Moving somebody else's cursor, and pressing somebody else's keys.

Stage 7 already turned a finger on the desk into a keystroke on a host, and did it behind four
refusals (`core/input/host.py`). This module adds the other half — motion, a drag, a chord — and
inherits all four rather than restating them:

**Content never travels as an argument.** No skill here takes text. A key combination is named
from an allow-list the desk was configured with, which is empty by default, so an unconfigured
station can press nothing at all. What the audit line holds is the handle, the kind of target and
*how many* events went there. Typing text is still `input.type` from Stage 7 and is not
re-implemented here.

**Only a handle may name a target.** A window title, a display index or a process id learnt from
a screenshot is not a key to anything: `PointerBroker.surface` mints a fresh handle per session,
and `forget` drops them when the session ends. A stale or invented handle is a refusal with a
reason, never a best guess at which window was meant.

**A confirmation authorises one call.** Every driving skill is `consequential`, so the gateway
requires a fresh single-use confirmation bound to those exact arguments, and `GatedPointer`
re-checks the capability *and* the confirmation from inside the handler on every call. A person
agreeing once must not be agreeing to a session of it.

**`computer.revoke` is `info`, not `reversible`.** A reverser for a revocation would silently
re-grant the authority to drive somebody's machine through the undo journal. Withdrawing it must
not be undoable, and it costs nothing to ask again.

One thing is new, and it is the drag: a path is validated whole before any of it is injected.
Half a drag is a selection nobody asked for, or a file dropped somewhere nobody chose — the
`FOREIGN_ORIGIN` precedent, applied to geometry.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from core.computer.commissioning import CommissioningRecord
from core.computer.mapping import MAPPING_UNKNOWN, PointerMapping, device_path, mapping_permits
from core.computer.observation import (
    STALE_OBSERVATION,
    ObservationSource,
    StaleObservation,
    observation_fresh,
)
from core.computer.outcome import (
    ActionResult,
    OutcomeSink,
    Postcondition,
    observe_version_moved,
    outcome_data,
)
from core.computer.policy import BrokerPolicy
from core.computer.revoke import EmergencyStop, StopSource
from core.computer.serialize import ActionLock
from core.do.audit import AuditLog
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.session import Session
from core.do.tokens import Capability, capabilities_for
from core.input.host import HostInputSink

BROKER_NAME = "computer_pointer"

MOVE_SKILL = "computer.move"
CLICK_SKILL = "computer.click"
DRAG_SKILL = "computer.drag"
CHORD_SKILL = "computer.key_combination"
REVOKE_SKILL = "computer.revoke"

#: Every skill in this module that makes the host's own input devices appear to have been used.
#: Named here so the registration below and the 10 → 11 gate read the same list.
DRIVING_SKILLS = (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL, CHORD_SKILL)

#: The only `str` arguments any skill here takes. `target` is a per-session handle; `chord` is a
#: key of the desk's own configured allow-list. Neither is free text, and there is deliberately
#: nothing a caller could compose that names a window, a file or a command.
HANDLE_ARGUMENTS = frozenset({"target", "chord"})

NO_BROKER = "This desk cannot drive the computer."
NOT_PERMITTED = "This session may not drive the computer."
NO_CONFIRMATION = "That needs confirming again: one confirmation drives once."
UNKNOWN_TARGET = "That window or display is not this desk's to drive."
OUTSIDE_TARGET = "A point in that path is outside the target, so nothing was moved."
NO_SUCH_CHORD = "This desk has no key combination by that name."
#: What an operator is told when a revocation really engaged this station's stop. Stage 13 made
#: revocation **restart-only** (`core/computer/revoke.py` has no `arm`), so the message must not
#: offer a way back that does not exist — "until it is confirmed again" described Stage 10.
REVOKED = (
    "Driving the computer is withdrawn: this session's confirmations and target handles are "
    "gone, and this station will not drive the machine again until it is restarted."
)

#: The same call on a broker built without `stop=`. There is no station-wide state to engage, so
#: this session was disarmed and the station was not: saying otherwise would report a revocation
#: that did not happen, which is the failure class this whole module exists to prevent.
REVOKED_WITHOUT_STOP = (
    "This session may no longer drive the computer: its confirmations and target handles are "
    "gone and the pointer device was told to revoke. This desk holds no station-wide stop, so "
    "a fresh confirmation could drive the machine again without a restart."
)

_HANDLE_BYTES = 16


class UnknownTarget(KeyError):
    """This session has no handle for that window or display."""


class PointerTarget(BaseModel):
    """One thing a pointer may be driven inside: a window, or a whole display.

    `id` is the platform's own name for it and never reaches a caller — a caller holds a handle.
    The extents are the host machine's pixels, so a point can be checked against them before
    anything is injected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    kind: Literal["window", "display"]
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)


@runtime_checkable
class TargetHost(Protocol):
    """Which windows and displays exist right now.

    A Protocol rather than an import of `core.computer.screen`: a pointer may only be driven
    inside something that is there, and asking the screen model directly would tie driving to
    capture being present. `ScreenModel`'s own view satisfies this structurally at the edge.
    """

    def targets(self) -> tuple[PointerTarget, ...]: ...


class PointerSink(HostInputSink, Protocol):
    """The platform end: something that really moves a cursor and presses a chord.

    It *inherits* `HostInputSink` rather than sitting beside it, because a station has exactly one
    thing that drives the real machine and `click` and `revoke` are already its job. A second sink
    would be a second answer to "has host input been withdrawn", which is the one question this
    package must not have two answers to.
    """

    def move(self, point_px: tuple[int, int], source_id: str) -> None: ...

    def drag(self, path_px: Sequence[tuple[int, int]], source_id: str) -> None: ...

    def press_combination(self, keys: Sequence[str], source_id: str) -> None: ...


class FakePointer:
    """A sink that records instead of driving. The only one the suite ever reaches."""

    def __init__(self) -> None:
        self.moves: list[tuple[tuple[int, int], str]] = []
        self.clicks: list[tuple[tuple[int, int], str]] = []
        self.drags: list[tuple[tuple[tuple[int, int], ...], str]] = []
        self.chords: list[tuple[tuple[str, ...], str]] = []
        self.revocations = 0

    def type_text(self, events: Sequence[object]) -> None:
        raise NotImplementedError("typing text is input.type, from Stage 7")

    def move(self, point_px: tuple[int, int], source_id: str) -> None:
        self.moves.append((point_px, source_id))

    def click(self, point_px: tuple[int, int], source_id: str) -> None:
        self.clicks.append((point_px, source_id))

    def drag(self, path_px: Sequence[tuple[int, int]], source_id: str) -> None:
        self.drags.append((tuple(path_px), source_id))

    def press_combination(self, keys: Sequence[str], source_id: str) -> None:
        self.chords.append((tuple(keys), source_id))

    def revoke(self) -> None:
        self.revocations += 1

    @property
    def injections(self) -> int:
        """Every synthesised input this sink was ever asked for. Zero is a meaningful answer."""
        return len(self.moves) + len(self.clicks) + len(self.drags) + len(self.chords)


def path_within(path_px: Sequence[tuple[int, int]], target: PointerTarget) -> str | None:
    """The reason this whole path may not be driven, or `None`.

    Whole, not point by point: the caller injects nothing unless every point is inside the
    target, because a drag that stopped halfway is a gesture nobody confirmed.
    """
    if not path_px:
        return OUTSIDE_TARGET
    for x_px, y_px in path_px:
        if not (0 <= x_px < target.width_px and 0 <= y_px < target.height_px):
            return OUTSIDE_TARGET
    return None


#: The two things a policy is asked for here, and nothing else. It lived in this module while a
#: pointer was its only caller; `AppBroker` became the second when the window host adapter landed,
#: so the Protocol moved to `core.computer.policy` and this name is what still reads it. The alias
#: stays because a pointer's policy is the thing this file talks about, and `BrokerPolicy` in these
#: three signatures would read as a different collaborator.
PointerPolicy = BrokerPolicy


class GatedPointer:
    """The wrapper every handler uses. It re-asks both questions on every single call.

    Built per call from a `SkillContext`, so the session and the audit log are this call's own.
    The policy is shared, which is the point: `revoke` forgets this session's confirmations in
    the same store the gateway consults next time, so the next call has nothing to spend.
    """

    def __init__(
        self,
        sink: PointerSink,
        policy: PointerPolicy,
        *,
        session: Session,
        audit: AuditLog,
        commissioning: CommissioningRecord | None = None,
        observations: ObservationSource | None = None,
        mapping: PointerMapping | None = None,
        tolerance_px: float = 2.0,
        lock: ActionLock | None = None,
        stop: EmergencyStop | None = None,
        outcomes: OutcomeSink | None = None,
    ) -> None:
        self._sink = sink
        self._policy = policy
        self._session = session
        self._audit = audit
        # `None` is a desk with no station gate: every test below Task 9 and every
        # development checkout. A commissioned desk is built with one in
        # `pointer_runtime`, and the refusal is then the first thing asked.
        #
        # Read that literally for all four of `commissioning`, `observations`, `lock` and
        # `stop`: each is guarded by `if … is not None:`, so omitting one **skips** its gate
        # rather than refusing. `mapping=None` is the only keyword here whose default is
        # fail-closed (`drive` answers `MAPPING_UNKNOWN`), and `tolerance_px` is a plain
        # number that cannot refuse anything. What makes the chain complete on a running desk
        # is that `apps/spatial_server/pointer_runtime.pointer_group` is the single
        # composition site and passes all six — a second site omitting `stop=` would get a
        # pointer no emergency stop can halt.
        self._commissioning = commissioning
        self._observations = observations
        self._mapping = mapping
        self._tolerance_px = tolerance_px
        self._lock = lock
        self._stop = stop
        # `None` is a desk that counts nothing, which is every test below and every
        # development checkout. A commissioned desk hands `ComputerRuntime` in, and
        # the three counters it keeps are what `GET /api/computer/state` publishes.
        self._outcomes = outcomes

    def _may_act(self, request: SkillRequest, now_s: float) -> str | None:
        """Emergency stop first, then commissioning, then capability, then the confirmation. All, every time."""
        if self._stop is not None:
            refusal = self._stop.permits(request.skill)
            if refusal is not None:
                return refusal
        if self._commissioning is not None:
            refusal = self._commissioning.permits(request.skill)
            if refusal is not None:
                return refusal
        granted = capabilities_for(self._session.principal.role, self._policy.licensed)
        if Capability.computer_control not in granted:
            return NOT_PERMITTED
        if not self._policy.confirmations.is_valid(self._session.id, request, now_s):
            return NO_CONFIRMATION
        return None

    def _log(
        self,
        event: str,
        request: SkillRequest,
        now_s: float,
        *,
        target: PointerTarget | None,
        events: int,
        allowed: bool,
        reason: str | None = None,
    ) -> None:
        entry: dict[str, object] = {
            "at_s": now_s,
            "event": event,
            "session_id": self._session.id,
            "skill": request.skill,
            # The handle, the kind of thing it named, and a count. Never a keystroke, never a
            # window title, never a path: this line is read out loud and kept.
            "handle": str(request.arguments.get("target", "")),
            "target_kind": target.kind if target is not None else "",
            "events": events,
            "allowed": allowed,
        }
        if reason is not None:
            entry["reason"] = reason
        self._audit.append(entry)

    def drive(
        self,
        request: SkillRequest,
        now_s: float,
        *,
        target: PointerTarget,
        action: Literal["move", "click", "drag"],
        path_px: Sequence[tuple[int, int]],
        screen_version: int | None = None,
    ) -> str | None:
        """Inject one pointer action, or return the reason nothing was injected."""
        refusal = self._may_act(request, now_s)
        if refusal is not None:
            self._log(
                "computer.refused", request, now_s, target=target, events=0,
                allowed=False, reason=refusal,
            )
            return refusal
        if self._observations is not None:
            if screen_version is None:
                refusal = f"{STALE_OBSERVATION} ({StaleObservation.never_observed.value})"
                self._log(
                    "computer.refused", request, now_s, target=target, events=0,
                    allowed=False, reason=refusal,
                )
                return refusal
            stale = observation_fresh(screen_version, self._observations.current_version())
            if stale is not None:
                self._log(
                    "computer.refused", request, now_s, target=target, events=0,
                    allowed=False, reason=stale,
                )
                return stale
        refusal = path_within(path_px, target)
        if refusal is not None:
            self._log(
                "computer.refused", request, now_s, target=target, events=0,
                allowed=False, reason=refusal,
            )
            return refusal
        # Mapping checks: after geometry, before actuation
        mapping = self._mapping
        if mapping is None:
            refusal = MAPPING_UNKNOWN
            self._log(
                "computer.refused", request, now_s, target=target, events=0,
                allowed=False, reason=refusal,
            )
            return refusal
        refusal = mapping_permits(mapping, self._tolerance_px)
        if refusal is not None:
            self._log(
                "computer.refused", request, now_s, target=target, events=0,
                allowed=False, reason=refusal,
            )
            return refusal
        # Lock check: after all other refusals, immediately before actuation
        if self._lock is not None:
            busy = self._lock.begin(self._session.id, now_s)
            if busy is not None:
                self._log(
                    "computer.refused", request, now_s, target=target, events=0,
                    allowed=False, reason=busy,
                )
                return busy
        try:
            # Map the path once, at the boundary
            mapped_path = device_path(mapping, path_px)
            if action == "move":
                self._sink.move(mapped_path[0], target.id)
            elif action == "click":
                self._sink.click(mapped_path[0], target.id)
            else:
                self._sink.drag(tuple(mapped_path), target.id)
            self._log(
                f"computer.{action}", request, now_s, target=target, events=len(path_px), allowed=True
            )
            return None
        finally:
            if self._lock is not None:
                self._lock.end(self._session.id)

    def drive_and_observe(
        self,
        request: SkillRequest,
        now_s: float,
        *,
        target: PointerTarget,
        action: Literal["move", "click", "drag"],
        path_px: Sequence[tuple[int, int]],
        screen_version: int | None = None,
    ) -> tuple[str | None, ActionResult]:
        """`drive`, with the screen's version read on either side of it.

        Every gate and the actuation itself are `drive`'s, untouched. What this adds
        is the pair of readings `observe_version_moved` turns into one of the three
        outcomes — and it is the only place in this package an `ActionResult` comes
        from, so a handler reports an outcome rather than choosing one.

        The desk holds an `ObservationSource`, not a `ScreenModel`, so the question
        it can ask is whether the version moved. On a station whose screen is read
        by the slow loop it usually will not have moved by the time this returns,
        and `unobserved(version_did_not_move)` is then the honest answer: we did not
        wait, so we do not know.
        """
        source = self._observations
        before = None if source is None else source.current_version()
        refusal = self.drive(
            request,
            now_s,
            target=target,
            action=action,
            path_px=path_px,
            screen_version=screen_version,
        )
        result = observe_version_moved(
            before,
            None if source is None else source.current_version(),
            None if source is None else Postcondition.screen_version_moved,
            injected=refusal is None,
        )
        if self._outcomes is not None:
            self._outcomes.record_action(result)
        return refusal, result

    def press(
        self, request: SkillRequest, now_s: float, *, target: PointerTarget, keys: Sequence[str]
    ) -> str | None:
        refusal = self._may_act(request, now_s)
        if refusal is not None:
            self._log(
                "computer.refused", request, now_s, target=target, events=0,
                allowed=False, reason=refusal,
            )
            return refusal
        # Lock check: after all other refusals, immediately before actuation
        if self._lock is not None:
            busy = self._lock.begin(self._session.id, now_s)
            if busy is not None:
                self._log(
                    "computer.refused", request, now_s, target=target, events=0,
                    allowed=False, reason=busy,
                )
                return busy
        try:
            self._sink.press_combination(tuple(keys), target.id)
            # The count of keys in the chord, never their names: a chord is configured by the desk's
            # owner and there is no reason for an audit trail to carry what it presses.
            self._log("computer.chord", request, now_s, target=target, events=len(keys), allowed=True)
            return None
        finally:
            if self._lock is not None:
                self._lock.end(self._session.id)

    def revoke(self, request: SkillRequest, now_s: float) -> bool:
        """Immediate: the confirmations this session holds are gone before this returns.

        Returns whether the *station's* emergency stop was engaged. A broker built without
        `stop=` has no station-wide state to engage, and a handler that reported success
        regardless would tell an operator this desk had stopped when only one session had.
        """
        self._policy.confirmations.forget(self._session.id)
        stopped = self._stop is not None
        if self._stop is not None:
            self._stop.engage(now_s, StopSource.skill)
        self._sink.revoke()
        self._log(
            "computer.revoked", request, now_s, target=None, events=0, allowed=True,
            reason=None if stopped else REVOKED_WITHOUT_STOP,
        )
        return stopped


class PointerBroker:
    """What a pointer skill may reach: the targets that exist, and the chords this desk knows.

    Handles are minted per session and `forget` drops them, so a handle that leaked out of one
    session is not a key to anything in the next one.
    """

    def __init__(
        self,
        sink: PointerSink,
        policy: PointerPolicy,
        host: TargetHost,
        *,
        chords: Mapping[str, Sequence[str]] | None = None,
        commissioning: CommissioningRecord | None = None,
        observations: ObservationSource | None = None,
        mapping: PointerMapping | None = None,
        tolerance_px: float = 2.0,
        lock: ActionLock | None = None,
        stop: EmergencyStop | None = None,
        outcomes: OutcomeSink | None = None,
    ) -> None:
        self._sink = sink
        self._policy = policy
        self._host = host
        # Empty by default: an unconfigured desk can press nothing, the way an unconfigured
        # station has no defect codes and no serial pattern.
        self._chords = {name: tuple(keys) for name, keys in (chords or {}).items()}
        self._handles: dict[tuple[str, str], str] = {}
        self._commissioning = commissioning
        self._observations = observations
        self._mapping = mapping
        self._tolerance_px = tolerance_px
        self._lock = lock
        self._stop = stop
        self._outcomes = outcomes

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.computer_control})

    @property
    def sink(self) -> PointerSink:
        return self._sink

    @property
    def policy(self) -> PointerPolicy:
        return self._policy

    @property
    def commissioning(self) -> CommissioningRecord | None:
        return self._commissioning

    @property
    def observations(self) -> ObservationSource | None:
        return self._observations

    @property
    def mapping(self) -> PointerMapping | None:
        return self._mapping

    @property
    def tolerance_px(self) -> float:
        return self._tolerance_px

    @property
    def lock(self) -> ActionLock | None:
        return self._lock

    @property
    def stop(self) -> EmergencyStop | None:
        return self._stop

    @property
    def outcomes(self) -> OutcomeSink | None:
        return self._outcomes

    def surface(self, session_id: str) -> tuple[tuple[str, PointerTarget], ...]:
        """Every target, each with a fresh handle for this session."""
        surfaced: list[tuple[str, PointerTarget]] = []
        for target in self._host.targets():
            handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
            self._handles[(session_id, handle_id)] = target.id
            surfaced.append((handle_id, target))
        return tuple(surfaced)

    def target(self, session_id: str, handle_id: str) -> PointerTarget:
        target_id = self._handles.get((session_id, handle_id))
        if target_id is None:
            raise UnknownTarget(handle_id)
        for target in self._host.targets():
            if target.id == target_id:
                return target
        # The window closed between surfacing and use. A stale handle is the same answer as one
        # that never existed: there is nothing here to drive.
        raise UnknownTarget(handle_id)

    def chord(self, name: str) -> tuple[str, ...]:
        keys = self._chords.get(name)
        if keys is None:
            raise LookupError(NO_SUCH_CHORD)
        return keys

    def chord_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._chords))

    def forget(self, session_id: str) -> None:
        for key in [key for key in self._handles if key[0] == session_id]:
            del self._handles[key]
        self._policy.confirmations.forget(session_id)

    def handle_count(self, session_id: str) -> int:
        return sum(1 for key in self._handles if key[0] == session_id)


def _broker(context: SkillContext) -> PointerBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, PointerBroker):
        raise LookupError(NO_BROKER)  # noqa: TRY004
    return broker


def _gate(broker: PointerBroker, context: SkillContext) -> GatedPointer:
    return GatedPointer(
        broker.sink,
        broker.policy,
        session=context.session,
        audit=context.audit,
        commissioning=broker.commissioning,
        observations=broker.observations,
        mapping=broker.mapping,
        tolerance_px=broker.tolerance_px,
        lock=broker.lock,
        stop=broker.stop,
        outcomes=broker.outcomes,
    )


def _resolve(
    context: SkillContext, request: SkillRequest
) -> tuple[PointerBroker, PointerTarget] | SkillResult:
    broker = _broker(context)
    try:
        target = broker.target(context.session.id, str(request.arguments["target"]))
    except UnknownTarget:
        return SkillResult(ok=False, summary=UNKNOWN_TARGET)
    return broker, target


def _point(request: SkillRequest, x_key: str, y_key: str) -> tuple[int, int]:
    return (int(request.arguments[x_key]), int(request.arguments[y_key]))


def move(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Move the host's cursor inside one target. Nothing is pressed."""
    resolved = _resolve(context, request)
    if isinstance(resolved, SkillResult):
        return resolved
    broker, target = resolved
    point_px = _point(request, "x_px", "y_px")
    screen_version = int(request.arguments["screen_version"])
    refusal, result = _gate(broker, context).drive_and_observe(
        request,
        context.now_s,
        target=target,
        action="move",
        path_px=(point_px,),
        screen_version=screen_version,
    )
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal, data=outcome_data(result))
    return SkillResult(
        # `ok` is whether the gateway allowed and performed this request. An
        # `unobserved` outcome is an `ok: True` with a `data` a caller must read:
        # reporting it as `ok: False` is the collapse this whole module prevents,
        # wearing a different name.
        ok=True,
        summary=f"Moved the cursor in {target.kind} {request.arguments['target']}.",
        data={"target_kind": target.kind, "events": 1, **outcome_data(result)},
    )


def click(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Click inside one target."""
    resolved = _resolve(context, request)
    if isinstance(resolved, SkillResult):
        return resolved
    broker, target = resolved
    point_px = _point(request, "x_px", "y_px")
    screen_version = int(request.arguments["screen_version"])
    refusal, result = _gate(broker, context).drive_and_observe(
        request,
        context.now_s,
        target=target,
        action="click",
        path_px=(point_px,),
        screen_version=screen_version,
    )
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal, data=outcome_data(result))
    return SkillResult(
        ok=True,
        summary=f"Clicked {target.kind} {request.arguments['target']}.",
        data={"target_kind": target.kind, "events": 1, **outcome_data(result)},
    )


def drag(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Drag from one point to another inside one target, or inject nothing at all."""
    resolved = _resolve(context, request)
    if isinstance(resolved, SkillResult):
        return resolved
    broker, target = resolved
    path_px = (_point(request, "from_x_px", "from_y_px"), _point(request, "to_x_px", "to_y_px"))
    screen_version = int(request.arguments["screen_version"])
    refusal, result = _gate(broker, context).drive_and_observe(
        request,
        context.now_s,
        target=target,
        action="drag",
        path_px=path_px,
        screen_version=screen_version,
    )
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal, data=outcome_data(result))
    return SkillResult(
        ok=True,
        summary=f"Dragged across {target.kind} {request.arguments['target']}.",
        data={"target_kind": target.kind, "events": len(path_px), **outcome_data(result)},
    )


def key_combination(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Press one of the chords this desk was configured with. There is no text argument."""
    resolved = _resolve(context, request)
    if isinstance(resolved, SkillResult):
        return resolved
    broker, target = resolved
    name = str(request.arguments["chord"])
    try:
        keys = broker.chord(name)
    except LookupError:
        known = broker.chord_names()
        return SkillResult(
            ok=False,
            summary=NO_SUCH_CHORD
            + (" This desk knows: " + ", ".join(known) + "." if known else " None are configured."),
        )
    refusal = _gate(broker, context).press(request, context.now_s, target=target, keys=keys)
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal)
    return SkillResult(
        ok=True,
        # The chord's name and how many keys it is. Not the keys.
        summary=f"Pressed {name} in {target.kind} {request.arguments['target']}.",
        data={"target_kind": target.kind, "events": len(keys)},
    )


def revoke(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Withdraw driving the computer now. Also drops this session's target handles.

    On a desk with an `EmergencyStop` this is station-wide and a restart is the only way back.
    On one built without `stop=` it is this session only, and the summary says so.
    """
    broker = _broker(context)
    held = broker.handle_count(context.session.id)
    stopped = _gate(broker, context).revoke(request, context.now_s)
    broker.forget(context.session.id)
    return SkillResult(
        # `ok` is still true: something happened, and this session cannot drive. What varies is
        # *what* was withdrawn, and `station_stopped` is the field a caller reads to tell the
        # two apart rather than inferring a station-wide stop from a success.
        ok=True,
        summary=REVOKED if stopped else REVOKED_WITHOUT_STOP,
        data={"dropped_handles": held, "station_stopped": stopped},
    )


#: The five pointer skills as `SkillSpec` objects, built once. `register` iterates
#: all of them; `register_pointer` iterates the four phase-one needs.
def _build_specs() -> dict[str, SkillSpec]:
    control = frozenset({Capability.computer_control})
    point = {"target": str, "x_px": int, "y_px": int, "screen_version": int}
    return {
        MOVE_SKILL: SkillSpec(
            name=MOVE_SKILL,
            # `consequential` even though nothing is pressed: a cursor arriving somewhere is what
            # a hover menu, a tooltip and a drag threshold all react to.
            tier=RiskTier.consequential,
            capabilities=control,
            argument_schema=point,
            handler=move,
            description="Move the host's cursor inside a window or display.",
        ),
        CLICK_SKILL: SkillSpec(
            name=CLICK_SKILL,
            tier=RiskTier.consequential,
            capabilities=control,
            argument_schema=point,
            handler=click,
            description="Click inside a window or display.",
        ),
        DRAG_SKILL: SkillSpec(
            name=DRAG_SKILL,
            tier=RiskTier.consequential,
            capabilities=control,
            argument_schema={
                "target": str,
                "from_x_px": int,
                "from_y_px": int,
                "to_x_px": int,
                "to_y_px": int,
                "screen_version": int,
            },
            handler=drag,
            description="Drag between two points inside a window or display.",
        ),
        CHORD_SKILL: SkillSpec(
            name=CHORD_SKILL,
            tier=RiskTier.consequential,
            capabilities=control,
            # A name from the desk's own allow-list, and a handle. No text, no key names.
            argument_schema={"target": str, "chord": str},
            handler=key_combination,
            description="Press a configured key combination in a window or display.",
        ),
        REVOKE_SKILL: SkillSpec(
            name=REVOKE_SKILL,
            # `info`, not `reversible`: see the module docstring. Undoing a revocation would
            # re-grant the authority to drive a host through the journal.
            tier=RiskTier.info,
            capabilities=control,
            argument_schema={},
            handler=revoke,
            description="Withdraw driving the computer. A restart is the way back.",
        ),
    }


_SPECS = _build_specs()


def register(registry: SkillRegistry) -> None:
    """Register the five pointer skills. Called at the edge, never from `core/do/skills/`."""
    for spec in _SPECS.values():
        registry.register(spec)


#: What a desk driving a mouse registers. Phase one is a pointer: keyboard,
#: applications and browser are excluded by *not being here*, which is a stronger
#: statement than a flag. `computer.key_combination` stays defined and unregistered.
PHASE_ONE_SKILLS = (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL, REVOKE_SKILL)


def register_pointer(registry: SkillRegistry) -> None:
    """Register only the four skills a mouse-control station needs.

    `register` is unchanged and still registers all five — Stage 10's architecture
    test pins that inventory, and the tier table it checks is the *definition* of
    these skills, not a statement about which desk offers them.
    """
    for name in PHASE_ONE_SKILLS:
        registry.register(_SPECS[name])


__all__ = [
    "BROKER_NAME",
    "CHORD_SKILL",
    "CLICK_SKILL",
    "DRAG_SKILL",
    "DRIVING_SKILLS",
    "HANDLE_ARGUMENTS",
    "MOVE_SKILL",
    "NOT_PERMITTED",
    "NO_BROKER",
    "NO_CONFIRMATION",
    "NO_SUCH_CHORD",
    "OUTSIDE_TARGET",
    "PHASE_ONE_SKILLS",
    "REVOKED",
    "REVOKED_WITHOUT_STOP",
    "REVOKE_SKILL",
    "UNKNOWN_TARGET",
    "FakePointer",
    "GatedPointer",
    "PointerBroker",
    "PointerPolicy",
    "PointerSink",
    "PointerTarget",
    "TargetHost",
    "UnknownTarget",
    "click",
    "drag",
    "key_combination",
    "move",
    "path_within",
    "register",
    "register_pointer",
    "revoke",
]
