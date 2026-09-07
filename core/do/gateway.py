"""The choke point.

Everything above this class — the AI layer, the routes, a voice command — asks the
gateway. Nothing above it holds a broker, a minter, or the registry. Nothing below
it can be reached another way.

`execute` is deliberately boring: verify the token, find the session, ask the
policy engine, audit the decision, and only then call the handler. Two kinds of
failure are distinguished because a person needs them distinguished:

* a bad token or a dead session **raises** — that is "sign in again", a 401;
* a denied request **returns** `SkillResult(ok=False, …)` carrying the reason — that
  is "no, and here is why", a 200 with a refusal in it, which is what a panel wants
  to draw.

Undo is a method here rather than a registered skill. A handler receives only its
`SkillContext`, which by design cannot reach the gateway; a `do.undo` handler would
have needed to, and a skill that can re-enter the choke point is not inside it.
`do.undo_describe` is a real skill, because describing the next undo is a read.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.policy import PolicyEngine
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.session import Session, SessionEnd, SessionStore
from core.do.tokens import CapabilityToken, TokenMinter, capabilities_for
from core.do.undo import NothingToUndo, Reversal, UndoEntry, UndoJournal

# Handler failures worth turning into a refusal rather than a stack trace. Narrow on
# purpose: a blanket `except Exception` around a permission check is how deny-by-
# default dies quietly.
_HANDLER_FAILURES = (LookupError, ValueError, OSError, PermissionError)


class SessionTeardown:
    """Everything a session minted, dropped the moment the session stops existing.

    A separate object rather than a method on `DoGateway`, for two reasons. The gateway's
    public surface is pinned by value in `tests/test_stage12_architecture.py` so that a new
    entry point has to be argued for, and this is not one — it is an inbound notification the
    session store makes, granting nothing and deciding nothing. And keeping it separate makes
    the teardown testable without a gateway, which is how the leak it fixes was measured.

    It writes its own audit line because for an *expired* session that line is the only record
    that exists: nobody made a request, so there is no allow or deny to record. A logout
    therefore produces two lines — one saying a person signed out, one saying what was
    released — and that is the honest shape rather than one line standing for both.
    """

    def __init__(
        self,
        brokers: Mapping[str, ResourceBroker],
        policy: PolicyEngine,
        journal: UndoJournal,
        audit: AuditLog,
    ) -> None:
        self._brokers = brokers
        self._policy = policy
        self._journal = journal
        self._audit = audit

    def session_ended(self, session_id: str, reason: SessionEnd, at_s: float) -> None:
        for broker in self._brokers.values():
            # Handles die with the session that minted them, which is what makes a
            # leaked handle worthless. Every broker, not the ones that look stateful:
            # a broker that mints nothing per session answers this with a `return`.
            broker.forget(session_id)
        self._policy.confirmations.forget(session_id)
        self._journal.forget(session_id)
        self._audit.append(
            {
                "at_s": at_s,
                "event": "session_ended",
                "session_id": session_id,
                "reason": reason.value,
                "allowed": True,
            }
        )


class DoGateway:
    """Sessions in, audited results out."""

    def __init__(
        self,
        sessions: SessionStore,
        minter: TokenMinter,
        registry: SkillRegistry,
        policy: PolicyEngine,
        brokers: Mapping[str, ResourceBroker],
        audit: AuditLog,
        journal: UndoJournal | None = None,
    ) -> None:
        self._sessions = sessions
        self._minter = minter
        self._registry = registry
        self._policy = policy
        self._brokers = dict(brokers)
        self._audit = audit
        self._journal = journal or UndoJournal()
        # Registered rather than called: a session ends three ways and only the store knows
        # which, so the release happens once, at the moment the session goes, whether a person
        # signed out, the idle clock ran out or a credential was rotated.
        self._teardown = SessionTeardown(self._brokers, self._policy, self._journal, self._audit)
        sessions.notify(self._teardown)

    @property
    def journal(self) -> UndoJournal:
        return self._journal

    @property
    def policy(self) -> PolicyEngine:
        return self._policy

    @property
    def audit(self) -> AuditLog:
        return self._audit

    @property
    def registry(self) -> SkillRegistry:
        """The one registry this gateway authorises against.

        Exposed so a caller that needs a skill's *declared* tier reads the same table the policy
        reads — `core.proactive.models.offer_for` is the caller, and a second `SkillRegistry` built
        beside this one would be a second answer about how risky a skill is. A read: nothing on
        `SkillRegistry` mutates a registration, and hiding it would not be the boundary anyway —
        the policy is.
        """
        return self._registry

    def session(self, session_id: str, now_s: float) -> Session:
        """Look up a live session, raising `SessionExpired` if there is none.

        The routes authenticate with this. It reads and touches; it cannot create a
        session, so a request cannot sign itself in.
        """
        return self._sessions.get(session_id, now_s)

    def login(self, principal_id: str, secret: str, now_s: float) -> Session:
        session = self._sessions.login(principal_id, secret, now_s)
        self._audit.append(
            {
                "at_s": now_s,
                "event": "login",
                "session_id": session.id,
                "principal_id": session.principal.id,
                "role": session.principal.role.value,
                "allowed": True,
                "reason": "Credentials accepted.",
            }
        )
        return session

    def logout(self, session_id: str, now_s: float) -> None:
        # The release is not repeated here: the store calls `SessionTeardown` on its way
        # out, on this path and on the two nobody asks for. A second loop here would be a
        # second answer about when a handle dies.
        self._sessions.logout(session_id, now_s)
        self._audit.append(
            {"at_s": now_s, "event": "logout", "session_id": session_id, "allowed": True}
        )

    def issue_token(self, session_id: str, now_s: float) -> tuple[CapabilityToken, str]:
        session = self._sessions.get(session_id, now_s)
        granted = capabilities_for(session.principal.role, self._policy.licensed)
        return self._minter.mint(session, granted, now_s)

    def describe(self, session_id: str, now_s: float) -> tuple[SkillSpec, ...]:
        """Only the skills this session could actually invoke.

        Hiding a skill is not the security boundary — the policy is. This is so a
        panel does not offer a button that will be refused.
        """
        session = self._sessions.get(session_id, now_s)
        granted = capabilities_for(session.principal.role, self._policy.licensed)
        return tuple(
            spec for spec in self._registry.specs() if spec.capabilities <= granted
        )

    def request_confirmation(self, session_id: str, request: SkillRequest, now_s: float) -> str:
        session = self._sessions.get(session_id, now_s)
        confirmation_id = self._policy.confirmations.issue(session.id, request, now_s)
        self._audit.append(
            {
                "at_s": now_s,
                "event": "confirmation_issued",
                "session_id": session.id,
                "skill": request.skill,
                "confirmation_id": confirmation_id,
                "allowed": True,
            }
        )
        return confirmation_id

    def execute(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult:
        return self._execute(wire_token, request, now_s, record=True)

    def _execute(
        self, wire_token: str, request: SkillRequest, now_s: float, *, record: bool
    ) -> SkillResult:
        """`record=False` is how undo runs a reversal.

        A reversal is a real skill request and is authorised like one, but recording
        its own reversal would make undo undoable — press it twice and the desk
        oscillates instead of stepping back through history.
        """
        token = self._minter.verify(wire_token, now_s)
        session = self._sessions.get(token.session_id, now_s)
        decision = self._policy.evaluate(request, token, now_s)
        self._audit.append(self._entry(session, request, now_s, decision.allowed, decision.reason,
                                       tier=decision.tier))
        if not decision.allowed:
            # The handler is never reached, so a denied request cannot have a side
            # effect even if the handler would have had one.
            return SkillResult(ok=False, summary=decision.reason)
        spec = self._registry.get(request.skill)
        context = SkillContext(
            session=session, brokers=self._brokers, audit=self._audit, now_s=now_s
        )
        try:
            result = spec.handler(context, request)
        except _HANDLER_FAILURES as error:
            self._audit.append(
                self._entry(
                    session, request, now_s, False, f"{type(error).__name__}: {error}",
                    tier=spec.tier, event="skill_failed",
                )
            )
            return SkillResult(ok=False, summary=f"{spec.name} failed: {error}")
        if request.confirmation_id is not None:
            # Single use: the confirmation the person gave was for this one action.
            self._policy.confirmations.consume(request.confirmation_id)
        if record:
            self._record_reversal(spec, request, result, session, now_s)
        return result

    def peek_undo(self, session_id: str, now_s: float) -> UndoEntry | None:
        session = self._sessions.get(session_id, now_s)
        return self._journal.peek(session.id, now_s)

    def undo(self, wire_token: str, now_s: float) -> SkillResult:
        """Pop the last reversible action and put its reversal back through `execute`.

        The reversal is authorised again from scratch. An action the session may no
        longer perform — because the licence narrowed, or the token no longer carries
        the capability — cannot be reversed, and the refusal is audited like any other.
        """
        token = self._minter.verify(wire_token, now_s)
        session = self._sessions.get(token.session_id, now_s)
        try:
            entry = self._journal.pop(session.id, now_s)
        except NothingToUndo as error:
            self._audit.append(
                {
                    "at_s": now_s,
                    "event": "undo",
                    "session_id": session.id,
                    "allowed": False,
                    "reason": str(error),
                }
            )
            raise
        request = SkillRequest(
            skill=entry.reversal.skill, arguments=dict(entry.reversal.arguments)
        )
        result = self._execute(wire_token, request, now_s, record=False)
        self._audit.append(
            {
                "at_s": now_s,
                "event": "undo",
                "session_id": session.id,
                "skill": entry.skill,
                "reversal_skill": entry.reversal.skill,
                "entry_id": entry.entry_id,
                "allowed": result.ok,
                "reason": result.summary,
            }
        )
        return result

    def _record_reversal(
        self,
        spec: SkillSpec,
        request: SkillRequest,
        result: SkillResult,
        session: Session,
        now_s: float,
    ) -> None:
        if spec.tier is not RiskTier.reversible or not spec.recordable or not result.ok:
            return
        reverser = spec.reverser
        if reverser is None:  # Unreachable via `register`; cheap to keep honest.
            return
        reversal: Reversal | None = reverser(request, result)
        if reversal is None:
            return
        self._journal.record(session.id, spec.name, reversal, now_s)

    @staticmethod
    def _entry(
        session: Session,
        request: SkillRequest,
        now_s: float,
        allowed: bool,
        reason: str,
        *,
        tier: RiskTier,
        event: str = "execute",
    ) -> dict[str, object]:
        entry: dict[str, object] = {
            "at_s": now_s,
            "event": event,
            "session_id": session.id,
            "principal_id": session.principal.id,
            "skill": request.skill,
            "tier": tier.value,
            "allowed": allowed,
            "reason": reason,
        }
        if request.rationale is not None:
            # Recorded, labelled by source, and never consulted by the decision.
            entry["rationale"] = request.rationale.as_display_text()
            entry["rationale_source"] = request.rationale.source.value
        return entry


@runtime_checkable
class RequestSink(Protocol):
    """The three things an agent needs of the gateway, and nothing else.

    `DoGateway` satisfies this structurally, and it is the only implementation that decides
    anything. It exists so a caller may *instrument* the choke point — time an execution,
    count one — by wrapping the real gateway, without being handed `login`, `issue_token`,
    `undo` or a broker along the way. A wrapper cannot widen anything, because everything a
    request is judged against still lives behind `execute`.
    """

    @property
    def audit(self) -> AuditLog: ...

    def describe(self, session_id: str, now_s: float) -> tuple[SkillSpec, ...]: ...

    def execute(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult: ...


def monotonic_s() -> float:
    """The clock the server passes in. One function, so tests can find it."""
    return time.monotonic()
