"""Typing and clicking into the *host*: the most consequential thing on this desk.

Everything else in `core/input/` produces text for the desk. This module turns a keystroke the
desk observed into a keystroke on somebody's computer, and that is a different kind of act: a
password field does not know a projected keyboard from a real one. So it is the one module of
`core/input/` the industrial manifest excludes, and the design is four refusals:

**Content never travels as an argument.** `input.type` takes no text. It injects the `KeyEvent`s
the desk's own keyboard already produced and handed to the broker, and the only thing the request
names is which window they go to. That is what makes "keystroke content is never logged" true
rather than careful: the gateway audits a request's arguments, so the typed characters must not
be in them. What is audited is *how many* keystrokes went where.

**Only a hit test may originate a keystroke.** `KeyEvent.origin` is a single-valued literal, so a
model or a camera cannot construct one — but a duck-typed object could reach `type_text` at
runtime, and `UntrustedText` certainly can. Every event is therefore checked for `origin ==
"hit_test"` at the moment of injection as well, and anything else refuses the whole batch. Never
part of it: a half-typed command is worse than none.

**A confirmation authorises one call.** `input.type` and `input.click` are `consequential`, so the
gateway requires a fresh single-use confirmation bound to those exact arguments, and
`GatedHostInput` re-checks both the capability and that confirmation itself, on every call, from
inside the handler. A gate that authorised a *session* would be a person agreeing once to eight
hours of a desk typing into their machine.

**`input.revoke` is `info`, not `reversible`.** That departs from the plan deliberately: a
reverser for a revocation would re-grant the authority to type into a host, silently, through the
undo journal. Withdrawing permission must not be undoable, and it costs nothing to ask again.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Protocol

from core.do.audit import AuditLog
from core.do.policy import PolicyEngine
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.session import Session
from core.do.tokens import Capability, capabilities_for
from core.input.keyboard import KeyEvent

BROKER_NAME = "host_input"

TYPE_SKILL = "input.type"
CLICK_SKILL = "input.click"
REVOKE_SKILL = "input.revoke"

#: How many keystrokes may be waiting for a confirmation. Small on purpose: a person types a
#: password, looks at the desk and confirms. A backlog longer than a short phrase means nobody is
#: watching, and the oldest keystrokes are dropped rather than injected minutes late.
MAX_PENDING_KEYS = 64

NO_BROKER = "This desk cannot type on the computer."
NOT_PERMITTED = "This session may not type on the computer."
NO_CONFIRMATION = "That needs confirming again: one confirmation types once."
NOTHING_TO_TYPE = "The desk has no keystrokes waiting."
FOREIGN_ORIGIN = "Only a key the desk saw a finger press may be typed on the computer."
REVOKED = "Host typing is withdrawn until it is confirmed again."


class HostInputSink(Protocol):
    """The platform end: something that really moves a cursor and presses a key.

    A Protocol so `core/input/` holds no platform code. The adapter lives behind the `cast`
    extra, for the reason the screen grabber does — neither is installed on this machine.
    """

    def type_text(self, events: Sequence[KeyEvent]) -> None: ...

    def click(self, point_px: tuple[int, int], source_id: str) -> None: ...

    def revoke(self) -> None: ...


class FakeHostInput:
    """A sink that records instead of typing. The only one the suite ever reaches."""

    def __init__(self) -> None:
        self.typed: list[tuple[KeyEvent, ...]] = []
        self.clicks: list[tuple[tuple[int, int], str]] = []
        self.revocations = 0

    def type_text(self, events: Sequence[KeyEvent]) -> None:
        self.typed.append(tuple(events))

    def click(self, point_px: tuple[int, int], source_id: str) -> None:
        self.clicks.append((point_px, source_id))

    def revoke(self) -> None:
        self.revocations += 1

    @property
    def keystrokes(self) -> int:
        return sum(len(batch) for batch in self.typed)


class PaneLike(Protocol):
    """One window on the desk, from this module's point of view: which host window it shows."""

    @property
    def source_id(self) -> str: ...


class OpenPanes(Protocol):
    """What is actually cast on the desk right now.

    A Protocol rather than an import of `core.cast`: a click may only reach a window the operator
    can see, and asking the caster directly would tie host injection to casting being present.
    `CastController` satisfies this structurally.
    """

    @property
    def panes(self) -> tuple[PaneLike, ...]: ...


def injectable(events: Sequence[object]) -> str | None:
    """The reason this batch may not be typed, or `None`.

    Duck-typed on purpose. `UntrustedText` and anything a model produced reach this function as
    objects with no `origin`, and the answer for them is the same refusal a mis-originated
    `KeyEvent` gets — not an `AttributeError` at the moment of injection.
    """
    if not events:
        return NOTHING_TO_TYPE
    for event in events:
        if getattr(event, "origin", None) != "hit_test":
            return FOREIGN_ORIGIN
        if not isinstance(getattr(event, "output", None), str):
            return FOREIGN_ORIGIN
    return None


class GatedHostInput:
    """The wrapper every caller uses. It re-asks both questions on every single call.

    Built per call from a `SkillContext`, so the session and the audit log are this call's own.
    The policy is shared, which is the point: `revoke` forgets this session's confirmations in
    the same store the gateway will consult next time, so the next call has nothing to spend.
    """

    def __init__(
        self,
        sink: HostInputSink,
        policy: PolicyEngine,
        *,
        session: Session,
        audit: AuditLog,
    ) -> None:
        self._sink = sink
        self._policy = policy
        self._session = session
        self._audit = audit

    def _refuse(self, reason: str, request: SkillRequest, now_s: float, *, keys: int) -> str:
        self._audit.append(
            {
                "at_s": now_s,
                "event": "input.refused",
                "session_id": self._session.id,
                "skill": request.skill,
                "source_id": str(request.arguments.get("source_id", "")),
                "keystrokes": keys,
                "allowed": False,
                "reason": reason,
            }
        )
        return reason

    def _may_act(self, request: SkillRequest, now_s: float) -> str | None:
        """Capability first, then the confirmation. Both, every time, not once per session."""
        granted = capabilities_for(self._session.principal.role, self._policy.licensed)
        if Capability.input_inject not in granted:
            return NOT_PERMITTED
        if not self._policy.confirmations.is_valid(self._session.id, request, now_s):
            return NO_CONFIRMATION
        return None

    def type_text(
        self, events: Sequence[object], request: SkillRequest, now_s: float
    ) -> str | None:
        """Inject a batch, or return the reason nothing was injected."""
        refusal = self._may_act(request, now_s) or injectable(events)
        if refusal is not None:
            return self._refuse(refusal, request, now_s, keys=len(events))
        keystrokes = [event for event in events if isinstance(event, KeyEvent)]
        self._sink.type_text(keystrokes)
        self._audit.append(
            {
                "at_s": now_s,
                "event": "input.injected",
                "session_id": self._session.id,
                "skill": request.skill,
                "source_id": str(request.arguments.get("source_id", "")),
                # The count, never the characters: these may be a password.
                "keystrokes": len(keystrokes),
                "allowed": True,
            }
        )
        return None

    def click(
        self, point_px: tuple[int, int], source_id: str, request: SkillRequest, now_s: float
    ) -> str | None:
        refusal = self._may_act(request, now_s)
        if refusal is not None:
            return self._refuse(refusal, request, now_s, keys=0)
        self._sink.click(point_px, source_id)
        self._audit.append(
            {
                "at_s": now_s,
                "event": "input.clicked",
                "session_id": self._session.id,
                "skill": request.skill,
                "source_id": source_id,
                "keystrokes": 0,
                "allowed": True,
            }
        )
        return None

    def revoke(self, now_s: float) -> None:
        """Immediate: the confirmations this session holds are gone before this returns."""
        self._policy.confirmations.forget(self._session.id)
        self._sink.revoke()
        self._audit.append(
            {
                "at_s": now_s,
                "event": "input.revoked",
                "session_id": self._session.id,
                "skill": REVOKE_SKILL,
                "keystrokes": 0,
                "allowed": True,
            }
        )


class HostInputBroker:
    """What a host-input skill may reach: the keystrokes the desk saw, and where they may go.

    Nothing is minted per session and `forget` revokes rather than doing nothing — a session that
    ended cannot leave a live authority to type behind it.
    """

    def __init__(
        self,
        sink: HostInputSink,
        policy: PolicyEngine,
        panes: OpenPanes,
        *,
        max_pending: int = MAX_PENDING_KEYS,
    ) -> None:
        self._sink = sink
        self._policy = policy
        self._panes = panes
        self._pending: deque[KeyEvent] = deque(maxlen=max_pending)

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.input_inject})

    def forget(self, session_id: str) -> None:
        self._policy.confirmations.forget(session_id)

    @property
    def sink(self) -> HostInputSink:
        return self._sink

    @property
    def policy(self) -> PolicyEngine:
        return self._policy

    def offer(self, events: Sequence[KeyEvent]) -> None:
        """The desk's keyboard hands over what a finger pressed. Never a caller's text.

        Oldest-first eviction, because `deque(maxlen=...)` is what a bounded buffer of keystrokes
        should do: an operator who typed a phrase minutes ago and never confirmed it should not
        find it arriving now.
        """
        for event in events:
            if event.origin == "hit_test":
                self._pending.append(event)

    def take(self) -> tuple[KeyEvent, ...]:
        taken = tuple(self._pending)
        self._pending.clear()
        return taken

    @property
    def pending(self) -> int:
        return len(self._pending)

    def targets(self) -> tuple[str, ...]:
        """The host windows a click may reach: exactly the ones cast on the desk."""
        return tuple(dict.fromkeys(pane.source_id for pane in self._panes.panes))


def _broker(context: SkillContext) -> HostInputBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, HostInputBroker):
        raise LookupError(NO_BROKER)  # noqa: TRY004
    return broker


def _gate(broker: HostInputBroker, context: SkillContext) -> GatedHostInput:
    return GatedHostInput(
        broker.sink, broker.policy, session=context.session, audit=context.audit
    )


def type_text(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Type what the desk saw a finger press into one cast window. No text argument exists."""
    broker = _broker(context)
    source_id = str(request.arguments["source_id"])
    targets = broker.targets()
    if source_id not in targets:
        return SkillResult(
            ok=False,
            summary=f"There is no window called {source_id!r} on the desk. "
            + ("This desk shows: " + ", ".join(targets) + "." if targets else "Nothing is cast."),
        )
    if broker.pending == 0:
        return SkillResult(ok=False, summary=NOTHING_TO_TYPE)
    # Taken before the gate runs, so a refusal does not leave the same keystrokes waiting for a
    # second attempt: a person who was refused should press the keys again, not find them sent.
    events = broker.take()
    refusal = _gate(broker, context).type_text(events, request, context.now_s)
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal)
    return SkillResult(
        ok=True,
        # The count, and the window. Not the characters, here either — a summary is shown on the
        # desk and read out loud.
        summary=f"Typed {len(events)} keystroke(s) into {source_id}.",
        data={"keystrokes": len(events), "source_id": source_id},
    )


def click(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Click inside one cast window. A window that is not on the desk cannot be reached."""
    broker = _broker(context)
    source_id = str(request.arguments["source_id"])
    if source_id not in broker.targets():
        return SkillResult(
            ok=False,
            summary=f"There is no window called {source_id!r} on the desk, so nothing was clicked.",
        )
    point_px = (int(request.arguments["x_px"]), int(request.arguments["y_px"]))
    refusal = _gate(broker, context).click(point_px, source_id, request, context.now_s)
    if refusal is not None:
        return SkillResult(ok=False, summary=refusal)
    return SkillResult(
        ok=True,
        summary=f"Clicked {source_id}.",
        data={"source_id": source_id, "x_px": point_px[0], "y_px": point_px[1]},
    )


def revoke(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Withdraw host typing now. Also drops the keystrokes nobody confirmed."""
    broker = _broker(context)
    dropped = broker.pending
    broker.take()
    _gate(broker, context).revoke(context.now_s)
    return SkillResult(ok=True, summary=REVOKED, data={"dropped_keystrokes": dropped})


def register(registry: SkillRegistry) -> None:
    """Register the three host-input skills. Called at the edge, never from `core/do/skills/`."""
    inject = frozenset({Capability.input_inject})
    registry.register(
        SkillSpec(
            name=TYPE_SKILL,
            # `consequential` and with no reverser: nothing un-types a character into a host
            # application, and the confirmation the tier demands is the whole gate.
            tier=RiskTier.consequential,
            capabilities=inject,
            argument_schema={"source_id": str},
            handler=type_text,
            description="Type the keys the desk saw pressed into a cast window.",
        )
    )
    registry.register(
        SkillSpec(
            name=CLICK_SKILL,
            tier=RiskTier.consequential,
            capabilities=inject,
            argument_schema={"source_id": str, "x_px": int, "y_px": int},
            handler=click,
            description="Click inside a cast window.",
        )
    )
    registry.register(
        SkillSpec(
            name=REVOKE_SKILL,
            # `info`, not `reversible`: see the module docstring. Undoing a revocation would
            # re-grant host typing through the journal.
            tier=RiskTier.info,
            capabilities=inject,
            argument_schema={},
            handler=revoke,
            description="Withdraw host typing until it is confirmed again.",
        )
    )


__all__ = [
    "BROKER_NAME",
    "CLICK_SKILL",
    "FOREIGN_ORIGIN",
    "MAX_PENDING_KEYS",
    "NOTHING_TO_TYPE",
    "NOT_PERMITTED",
    "NO_BROKER",
    "NO_CONFIRMATION",
    "REVOKED",
    "REVOKE_SKILL",
    "TYPE_SKILL",
    "FakeHostInput",
    "GatedHostInput",
    "HostInputBroker",
    "HostInputSink",
    "OpenPanes",
    "PaneLike",
    "click",
    "injectable",
    "register",
    "revoke",
    "type_text",
]
