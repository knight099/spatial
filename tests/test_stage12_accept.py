"""Stage 12 Task 5 — a suggestion acts only when a person asks, and only through the gateway.

Everything here runs against a **real** `DoGateway`, a real `SkillRegistry` with the builtin
skills, a real `FileBroker` over a real directory and a real `AuditLog` on disk. A fake gateway
would make every assertion in this file a statement about the fake: the claim being tested is that
this stage added no authority, and only the actual choke point can substantiate it.

The effect is deliberately a file's contents. "Nothing was executed" is then a thing you can read
off the disk rather than a call count on a double.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import Settings
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.files import FileBroker, FileHandle
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.listen.notice import TRANSCRIPT_HOLD_S
from core.proactive.accept import (
    Acceptance,
    AcceptanceLedger,
    ArgumentMinter,
    Arguments,
    RefusalReason,
    accept,
    hold_window_s,
    settle,
)
from core.proactive.models import Offer, Suggestion, SuggestionBasis, offer_for, suggestion_id

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
WRITTEN = "torqued to 38 Nm"


class CountingFileBroker(FileBroker):
    """A real `FileBroker` that counts how many times it minted handles.

    A subclass rather than a double: `surface` mints a fresh handle per call, so the counter is a
    count of real mints and `mints == 0` means no handle for this desk's files exists anywhere.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.mints = 0

    def surface(self, session_id: str) -> tuple[FileHandle, ...]:
        handles = super().surface(session_id)
        self.mints += 1
        return handles


class FileArgumentMinter:
    """The `ArgumentMinter` port over the real broker: a handle, minted when called."""

    def __init__(self, broker: CountingFileBroker, *, name: str, text: str) -> None:
        self._broker = broker
        self._name = name
        self._text = text
        self.calls = 0

    def mint(self, offer: Offer, *, session_id: str, now_s: float) -> Arguments:
        self.calls += 1
        for handle in self._broker.surface(session_id):
            if handle.display_name == self._name:
                return {"handle_id": handle.id, "text": self._text}
        raise AssertionError(f"no handle for {self._name}")


class Desk:
    """A whole gateway with its collaborators, assembled the way the server assembles them."""

    def __init__(self, tmp_path: Path, *, licensed: frozenset[Capability] = EVERY_CAPABILITY):
        self.root = tmp_path / "files"
        self.root.mkdir(parents=True)
        self.note = self.root / "notes.txt"
        self.note.write_text("first", encoding="utf-8")
        self.files = CountingFileBroker(self.root)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.registry = SkillRegistry()
        register_builtin_skills(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        brokers: dict[str, ResourceBroker] = {"files": self.files}
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            self.audit,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)
        self.ledger = AcceptanceLedger()
        self.minter = FileArgumentMinter(self.files, name="notes.txt", text=WRITTEN)

    # --- what the tests read ---------------------------------------------------------------

    @property
    def contents(self) -> str:
        return self.note.read_text(encoding="utf-8")

    def lines(self, event: str) -> list[dict[str, object]]:
        return [line for line in self.audit.read_all() if line.get("event") == event]

    def offer(self, *, skill: str = "files.write", detail: str = "notes") -> Offer:
        basis = SuggestionBasis.occupancy_change
        suggestion = Suggestion(
            id=suggestion_id(basis, detail), basis=basis, basis_detail=detail, made_at_s=1.0
        )
        return offer_for(suggestion, skill=skill, registry=self.registry, now_s=1.0)

    def accept(self, offer: Offer, acceptance: Acceptance, now_s: float) -> SkillResult:
        return accept(
            offer,
            acceptance=acceptance,
            gateway=self.gateway,
            session_id=self.session.id,
            wire_token=self.wire,
            minter=self.minter,
            ledger=self.ledger,
            now_s=now_s,
        )

    def settle(self, acceptance: Acceptance, now_s: float) -> SkillResult:
        held = self.ledger.held
        assert held is not None
        return settle(
            held,
            acceptance=acceptance,
            gateway=self.gateway,
            wire_token=self.wire,
            ledger=self.ledger,
            now_s=now_s,
        )


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=Role.approver,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


def an_acceptance(offer: Offer, *, at_s: float = 1.0) -> Acceptance:
    return Acceptance(offer_id=offer.suggestion.id, principal_id="who", at_s=at_s)


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_an_offer_that_was_never_accepted_executes_nothing(desk: Desk) -> None:
    """An outstanding offer is a sentence. Zero executions, zero confirmations, zero effect."""
    offer = desk.offer()
    assert offer.tier is RiskTier.consequential
    assert desk.lines("execute") == []
    assert desk.lines("confirmation_issued") == []
    assert desk.contents == "first"
    assert desk.minter.calls == 0
    assert desk.ledger.spent_total == 0

    # The control: the identical offer, accepted, produces exactly one of each and changes the
    # file — so the zeroes above are an absence of acting and not an absence of a working path.
    acceptance = an_acceptance(offer)
    assert desk.accept(offer, acceptance, 1.0)  # held, not run
    assert len(desk.lines("confirmation_issued")) == 1
    result = desk.settle(acceptance, 1.0 + TRANSCRIPT_HOLD_S)
    assert result.ok is True
    assert len(desk.lines("execute")) == 1
    assert desk.contents == WRITTEN


def test_a_consequential_offer_is_held_for_the_same_window_a_spoken_one_is(desk: Desk) -> None:
    """The window by value against `listen_hold_s`, and acting inside it does nothing."""
    assert hold_window_s(RiskTier.consequential) == TRANSCRIPT_HOLD_S
    assert TRANSCRIPT_HOLD_S == Settings().listen_hold_s
    # And a tier that needs no confirmation is not held at all, so the number above is about this
    # tier rather than a constant returned for everything.
    assert hold_window_s(RiskTier.info) == 0.0
    assert hold_window_s(RiskTier.reversible) == 0.0

    offer = desk.offer()
    acceptance = an_acceptance(offer, at_s=10.0)
    held_result = desk.accept(offer, acceptance, 10.0)
    assert held_result.ok is False
    held = desk.ledger.held
    assert held is not None
    assert held.settles_at_s - acceptance.at_s == TRANSCRIPT_HOLD_S

    # Inside the window, right up to the last instant: refused, and nothing ran.
    for early in (10.0, 10.0 + TRANSCRIPT_HOLD_S / 2.0, 10.0 + TRANSCRIPT_HOLD_S - 0.001):
        refused = desk.settle(acceptance, early)
        assert refused.ok is False
    assert desk.ledger.refused_by_reason[RefusalReason.hold_not_elapsed] == 3
    assert desk.lines("execute") == []
    assert desk.contents == "first"

    # And at the instant the window closes, exactly once.
    assert desk.settle(acceptance, 10.0 + TRANSCRIPT_HOLD_S).ok is True
    assert len(desk.lines("execute")) == 1
    assert desk.contents == WRITTEN


def test_an_acceptance_authorises_exactly_one_execution(desk: Desk) -> None:
    """Replaying the same yes is refused. Counts exact on both sides."""
    offer = desk.offer()
    acceptance = an_acceptance(offer)
    desk.accept(offer, acceptance, 1.0)
    held = desk.ledger.held
    assert held is not None
    assert desk.settle(acceptance, 1.0 + TRANSCRIPT_HOLD_S).ok is True
    assert desk.ledger.spent_total == 1
    assert len(desk.lines("execute")) == 1

    # A caller still holding the `HeldAcceptance` from before cannot spend it again. This is the
    # one that matters: the ledger released the hold, so nothing but `settle`'s own check stands
    # between a retained object and a second write.
    again = settle(
        held,
        acceptance=acceptance,
        gateway=desk.gateway,
        wire_token=desk.wire,
        ledger=desk.ledger,
        now_s=2.0 + TRANSCRIPT_HOLD_S,
    )
    assert again.ok is False
    assert RefusalReason.already_used.value in again.summary
    assert len(desk.lines("execute")) == 1

    # The hold was released, so a replay has nothing to settle — and going back in through
    # `accept` with the spent acceptance is refused rather than re-issuing a confirmation.
    assert desk.ledger.held is None
    replayed = desk.accept(offer, acceptance, 2.0 + TRANSCRIPT_HOLD_S)
    assert replayed.ok is False
    assert desk.ledger.refused_by_reason[RefusalReason.already_used] == 2
    assert desk.ledger.spent_total == 1
    assert len(desk.lines("execute")) == 1
    assert len(desk.lines("confirmation_issued")) == 1
    assert desk.contents == WRITTEN


def test_an_acceptance_for_another_offer_is_refused(desk: Desk) -> None:
    """A yes to one question is not a yes to a different one."""
    offer = desk.offer(detail="notes")
    other = desk.offer(detail="shim")
    assert offer.suggestion.id != other.suggestion.id
    mismatched = an_acceptance(other)

    refused = desk.accept(offer, mismatched, 1.0)
    assert refused.ok is False
    assert RefusalReason.offer_mismatch.value in refused.summary
    assert desk.ledger.refused_by_reason[RefusalReason.offer_mismatch] == 1
    assert desk.ledger.held is None
    assert desk.lines("execute") == []
    assert desk.lines("confirmation_issued") == []
    assert desk.minter.calls == 0
    assert desk.contents == "first"

    # The control: the matching acceptance for the same offer is taken.
    assert desk.accept(offer, an_acceptance(offer), 1.0) is not None
    assert desk.ledger.held is not None
    assert len(desk.lines("confirmation_issued")) == 1


def test_the_operator_still_needs_the_capability(tmp_path: Path) -> None:
    """An offer is not a grant. The gateway refuses, and the deny line is on disk."""
    desk = Desk(tmp_path, licensed=frozenset(EVERY_CAPABILITY - {Capability.files_write}))
    offer = desk.offer()
    acceptance = an_acceptance(offer)
    desk.accept(offer, acceptance, 1.0)
    result = desk.settle(acceptance, 1.0 + TRANSCRIPT_HOLD_S)
    assert result.ok is False

    denials = desk.lines("execute")
    assert len(denials) == 1
    assert denials[0]["allowed"] is False
    assert desk.contents == "first"
    # The acceptance was still spent: a refused yes is not a licence to keep asking.
    assert desk.ledger.spent_total == 1

    # The control, on an otherwise identical desk with the capability licensed.
    allowed = Desk(tmp_path / "second")
    allowed_offer = allowed.offer()
    allowed_acceptance = an_acceptance(allowed_offer)
    allowed.accept(allowed_offer, allowed_acceptance, 1.0)
    assert allowed.settle(allowed_acceptance, 1.0 + TRANSCRIPT_HOLD_S).ok is True
    assert allowed.lines("execute")[0]["allowed"] is True
    assert allowed.contents == WRITTEN


def test_the_handle_is_minted_at_acceptance_and_not_before(desk: Desk) -> None:
    """Zero mints while the offer is outstanding; exactly one when a person says yes."""
    offer = desk.offer()
    assert isinstance(desk.minter, ArgumentMinter)
    assert desk.files.mints == 0
    assert desk.minter.calls == 0
    # An offer carries no handle to mint one into, either — asserted structurally next door in
    # `test_stage12_architecture.py`, and here as the absence of the mint itself.
    assert "handle_id" not in offer.model_dump()

    acceptance = an_acceptance(offer)
    desk.accept(offer, acceptance, 1.0)
    assert desk.files.mints == 1
    assert desk.minter.calls == 1

    # Settling runs the request that was minted then — it does not mint a second one, because the
    # confirmation the operator was shown is bound to the arguments as well as the skill.
    assert desk.settle(acceptance, 1.0 + TRANSCRIPT_HOLD_S).ok is True
    assert desk.files.mints == 1
    assert desk.minter.calls == 1
    assert desk.contents == WRITTEN
