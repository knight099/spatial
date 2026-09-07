"""Acting — only when a person asked, and only the way everything else acts.

This is the only module in `core/proactive/` that reaches the gateway, and it holds exactly two
call sites into it: `request_confirmation` and `execute`. `tests/test_stage12_architecture.py`
counts them and asserts both live here, because the whole claim of this stage is that it adds no
authority. A suggestion is a sentence; an offer describes what would happen; **this** is where
something happens, and it happens through `DoGateway` like a spoken request, a route and a model
already do.

Four rules, and each of them is a test:

* **The handle is minted here, at acceptance, and not before.** An `Offer` carries no handle by
  construction (`models.py` has nowhere to put one, and an architecture test walks the field set to
  make sure). A handle on an outstanding offer would be an action waiting for somebody to call
  `.execute()` on it — the offer would already *be* the authority, and the person's answer would be
  a formality.
* **An acceptance authorises exactly one execution.** `AcceptanceLedger` spends it. Replaying an
  accepted offer is refused, because "yes" was an answer to one question at one moment.
* **A consequential offer is held for the same window a spoken one is.** `TRANSCRIPT_HOLD_S` /
  `listen_hold_s`, through `request_confirmation` and the same settle-after-the-window shape
  `RepairPolicy` uses. Accepting a consequential offer does not run it; `settle` does, once the
  window has passed and the operator has had it in front of them.
* **An offer is not a grant.** The capability check is the gateway's, unchanged. A session without
  the skill's capability is refused after accepting, and the deny line is in the audit log. Nothing
  here inspects a capability, precisely so nothing here can widen one.

An `info` or `reversible` offer settles immediately — through the *same* `settle`, with a zero-length
window — so there is one execution path rather than a fast one and a careful one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator

from core.do.gateway import DoGateway
from core.do.registry import SkillRequest, SkillResult
from core.do.risk import ConfirmationRequirement, RiskTier, requirement_for
from core.listen.notice import TRANSCRIPT_HOLD_S
from core.proactive.models import Offer

#: The argument values a skill takes. The same scalars `SkillRequest` allows, restated so this
#: module never has to widen them: there is nowhere to nest a path, here either.
Arguments = Mapping[str, str | bool | int | float]


class RefusalReason(StrEnum):
    """Why an acceptance did not act. Enumerated, so a route counts them without parsing prose."""

    #: The acceptance names a different offer than the one handed in.
    offer_mismatch = "offer_mismatch"
    #: This acceptance has already authorised an execution.
    already_used = "already_used"
    #: An acceptance arrived while another is still held. One at a time, at one bench.
    another_is_held = "another_is_held"
    #: `settle` was called before the hold window elapsed.
    hold_not_elapsed = "hold_not_elapsed"


class Acceptance(BaseModel):
    """Who said yes, to what, and when. No capability, no token, no role.

    Deliberately not a `Session`: this says a person answered a question. Whether they *may* do the
    thing is the gateway's question, asked with their own token, and duplicating any part of it here
    would be a second place that could get it wrong.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    offer_id: str
    principal_id: str
    at_s: float

    @field_validator("at_s")
    @classmethod
    def _at_is_not_negative(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("an acceptance happens at a non-negative time")
        return value

    @property
    def key(self) -> str:
        """One acceptance's identity: the offer, the person and the moment, all three."""
        digest = hashlib.sha256(
            f"{self.offer_id}\x1f{self.principal_id}\x1f{self.at_s!r}".encode()
        )
        return digest.hexdigest()[:16]


class HeldAcceptance(BaseModel):
    """An accepted offer, shown and not yet run. `settle` is what runs it.

    It carries the whole `SkillRequest`, minted at acceptance, because
    `core.do.policy.ConfirmationStore` binds a confirmation to the skill **and its arguments**: a
    confirmation issued before the handle existed could never be spent, and re-minting at settle
    would mean the person confirmed a different request from the one that ran.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    offer: Offer
    acceptance: Acceptance
    request: SkillRequest
    #: `None` for an offer whose tier needs no confirmation.
    confirmation_id: str | None
    settles_at_s: float

    def ready(self, now_s: float) -> bool:
        return now_s >= self.settles_at_s


@runtime_checkable
class ArgumentMinter(Protocol):
    """Turns an offer into the arguments its skill takes, minting handles as it goes.

    A port, and the reason the offer can hold nothing: whatever a `surface.move` needs to name a
    panel is minted *when this is called*, which is at acceptance. A session id rather than a
    `Session` because a broker mints per session and this module has no business reading a
    principal's role.
    """

    def mint(self, offer: Offer, *, session_id: str, now_s: float) -> Arguments: ...


class AcceptanceLedger:
    """Which acceptances have been spent, and what is held. One per station.

    Instance state, never module state — the same rule `InterruptionBudget` follows, and for the
    same reason: a process-wide set of spent acceptances would make test order matter and would let
    two benches share one operator's answer.
    """

    def __init__(self) -> None:
        self._spent: set[str] = set()
        self._held: HeldAcceptance | None = None
        self._refused: dict[RefusalReason, int] = {reason: 0 for reason in RefusalReason}

    @property
    def held(self) -> HeldAcceptance | None:
        return self._held

    @property
    def spent_total(self) -> int:
        return len(self._spent)

    @property
    def refused_by_reason(self) -> Mapping[RefusalReason, int]:
        return dict(self._refused)

    def hold(self, held: HeldAcceptance) -> None:
        self._held = held

    def release(self) -> None:
        self._held = None

    def is_spent(self, acceptance: Acceptance) -> bool:
        return acceptance.key in self._spent

    def spend(self, acceptance: Acceptance) -> None:
        self._spent.add(acceptance.key)

    def note_refusal(self, reason: RefusalReason) -> None:
        self._refused[reason] += 1


def _refuse(ledger: AcceptanceLedger, reason: RefusalReason) -> SkillResult:
    ledger.note_refusal(reason)
    return SkillResult(ok=False, summary=f"Not acted on: {reason.value}.")


def accept(
    offer: Offer,
    *,
    acceptance: Acceptance,
    gateway: DoGateway,
    session_id: str,
    wire_token: str,
    minter: ArgumentMinter,
    ledger: AcceptanceLedger,
    now_s: float,
    hold_s: float = TRANSCRIPT_HOLD_S,
) -> SkillResult:
    """A person accepted this offer. Hold it, or settle it now.

    A `consequential` offer goes through `request_confirmation` and is then held for `hold_s` —
    the same window a spoken mutating phrase is held for, so the desk behaves the same way whether
    the idea came from the operator or from the desk. Anything else settles immediately, through
    the same `settle`.
    """
    if acceptance.offer_id != offer.suggestion.id:
        return _refuse(ledger, RefusalReason.offer_mismatch)
    if ledger.is_spent(acceptance):
        return _refuse(ledger, RefusalReason.already_used)
    outstanding = ledger.held
    if outstanding is not None and outstanding.acceptance.key != acceptance.key:
        return _refuse(ledger, RefusalReason.another_is_held)
    if outstanding is not None:
        return settle(
            outstanding,
            acceptance=acceptance,
            gateway=gateway,
            wire_token=wire_token,
            ledger=ledger,
            now_s=now_s,
        )
    # The handle is minted *here*, at acceptance, and not while the offer was outstanding.
    request = SkillRequest(
        skill=offer.skill, arguments=minter.mint(offer, session_id=session_id, now_s=now_s)
    )
    if not offer.needs_confirmation:
        held = HeldAcceptance(
            offer=offer,
            acceptance=acceptance,
            request=request,
            confirmation_id=None,
            settles_at_s=acceptance.at_s,
        )
        return settle(
            held,
            acceptance=acceptance,
            gateway=gateway,
            wire_token=wire_token,
            ledger=ledger,
            now_s=now_s,
        )
    confirmation_id = gateway.request_confirmation(session_id, request, now_s)
    ledger.hold(
        HeldAcceptance(
            offer=offer,
            acceptance=acceptance,
            request=request,
            confirmation_id=confirmation_id,
            settles_at_s=acceptance.at_s + hold_s,
        )
    )
    return SkillResult(
        ok=False,
        summary=f"Held for {hold_s:g} s: {offer.description}",
        data={"held": True, "settles_at_s": acceptance.at_s + hold_s},
    )


def settle(
    held: HeldAcceptance,
    *,
    acceptance: Acceptance,
    gateway: DoGateway,
    wire_token: str,
    ledger: AcceptanceLedger,
    now_s: float,
) -> SkillResult:
    """Run a held acceptance, once. The one `execute` call site in this package.

    The acceptance is spent *before* the gateway is asked, so a request the gateway refuses on a
    capability has still used the person's answer up: "yes" was not a licence to keep trying until
    the answer changed.
    """
    if acceptance.key != held.acceptance.key:
        return _refuse(ledger, RefusalReason.offer_mismatch)
    if ledger.is_spent(acceptance):
        return _refuse(ledger, RefusalReason.already_used)
    if not held.ready(now_s):
        return _refuse(ledger, RefusalReason.hold_not_elapsed)
    ledger.spend(acceptance)
    ledger.release()
    return gateway.execute(
        wire_token,
        held.request.model_copy(update={"confirmation_id": held.confirmation_id}),
        now_s,
    )


def hold_window_s(tier: RiskTier, *, hold_s: float = TRANSCRIPT_HOLD_S) -> float:
    """How long an offer of this tier is held. Zero when the tier needs no confirmation.

    The same `core.do.risk.REQUIREMENTS` read `Offer.needs_confirmation` does, so the published
    window and the enforced one cannot drift apart. A read, exposed because the route publishes it:
    an operator who can see how long the desk will wait can tell a hold from a hang.
    """
    return hold_s if requirement_for(tier) is ConfirmationRequirement.explicit_confirm else 0.0


__all__ = [
    "Acceptance",
    "AcceptanceLedger",
    "ArgumentMinter",
    "Arguments",
    "HeldAcceptance",
    "RefusalReason",
    "accept",
    "hold_window_s",
    "settle",
]
