"""Answering an offer out loud: the tables, and the turn that dispatches on them.

`core.proactive.accept` had no caller until the spoken path got one, so everything here is about
the half that lives in `core/listen/`: which utterances are an answer to an offer, which are
deliberately *not*, and what a turn does with one. The edge that turns an answer into an argument
is next door in `test_stage12_offer_answers.py`.

Three claims carry the weight.

**A bare "yes" is not an acceptance.** The desk listens to a room, and an acceptance is one word
away from an action on the host. The table is asserted to contain no bare agreement, and the
assertion is paired with the patterns that *are* accepted so it cannot pass by the table being
empty.

**One utterance has one meaning.** The offer table, the repair table and the fast-phrase table are
disjoint, and the import-time check that keeps them that way is exercised with a colliding table
rather than trusted.

**An answer is not a phrase hit.** A turn that answered an offer never reaches the phrase table, so
nothing is counted through the router's sink — the number the fast path is judged by would otherwise
climb every time somebody said "go ahead".
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen import offers as offers_module
from core.listen import repair as repair_module
from core.listen.offers import (
    NOT_ARMED,
    NOTHING_OFFERED,
    OFFER_PATTERNS,
    OfferOutcome,
    OfferReply,
    OfferSink,
    lookup_reply,
)
from core.listen.phrases import lookup, normalize
from core.listen.repair import (
    _REPAIR_PATTERNS,
    OfferResult,
    RepairPolicy,
    acted_of,
    local_repair,
    outcome_of,
)
from core.listen.repair import _check_patterns as repair_check_patterns
from core.listen.router import FastPathRouter
from core.proactive.models import DeclineReason
from tests.test_stage4_router import FakeControl, FakeStatus
from tests.test_stage4_sop_skills import Desk

ACCEPTED = "Moved the SOP panel."
DECLINED = "Alright — not now."
SETTLED = "Moved the SOP panel after the window."

#: The two answers the double gives, as module-level singletons: `OfferOutcome` is frozen, so one
#: instance is shared the way a constant is.
ACCEPT_OUTCOME = OfferOutcome(spoken_reply=ACCEPTED, acted=True)
DECLINE_OUTCOME = OfferOutcome(spoken_reply=DECLINED)

#: Words a person says to a colleague across a bench. None of them may be an acceptance.
OVERHEARD = ("yes", "yeah", "yep", "ok", "okay", "sure", "fine", "right", "please")


class RecordingSink:
    """An `OfferSink` that records what it was asked and answers with fixed sentences.

    A double here rather than the real `OfferAnswers`, deliberately: what is being asserted is that
    a spoken turn asks the right question with the right arguments and reports the answer without
    embellishing it. Whether the answer is *correct* is the edge's claim, and the edge is tested
    against a real gateway.
    """

    def __init__(
        self,
        *,
        outcome: OfferOutcome | None = ACCEPT_OUTCOME,
        decline: OfferOutcome | None = DECLINE_OUTCOME,
        settled: OfferOutcome | None = None,
    ) -> None:
        self._outcome = outcome
        self._decline = decline
        self._settled = settled
        self.accepts: list[tuple[str, float]] = []
        self.declines: list[tuple[str, float]] = []
        self.settles: list[tuple[str, float]] = []

    def accept_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None:
        self.accepts.append((wire_token, now_s))
        return self._outcome

    def decline_outstanding(self, reply: str, *, now_s: float) -> OfferOutcome | None:
        self.declines.append((reply, now_s))
        return self._decline

    def settle_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None:
        self.settles.append((wire_token, now_s))
        return self._settled


class CountingPhrases:
    """A `PhraseSink`, so "the table was not consulted" is a number rather than a belief."""

    def __init__(self) -> None:
        self.hits = 0
        self.misses = 0

    def note_fast_phrase_hit(self, at_s: float) -> None:
        self.hits += 1

    def note_fast_phrase_missed(self, at_s: float) -> None:
        self.misses += 1


class Rig:
    """A real gateway, a real router, and whichever sink the test wants."""

    def __init__(self, desk: Desk, sink: RecordingSink | None) -> None:
        self.desk = desk
        self.sink = sink
        self.phrases = CountingPhrases()
        self.router = FastPathRouter(
            desk.gateway, FakeStatus(), FakeControl(), sink=self.phrases
        )
        self.policy = RepairPolicy(desk.gateway, self.router, None, offers=sink)

    def turn(self, text: str, now_s: float = 1.0, *, wire: str | None = "") -> object:
        token = self.desk.wire if wire == "" else wire
        return asyncio.run(
            self.policy.run_turn(text, token, now_s, session_id=self.desk.session.id)
        )

    def events(self) -> list[str]:
        return [
            str(line["event"])
            for line in self.desk.audit.read_all()
            if str(line.get("event", "")).startswith("listen_offer")
        ]


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# --- the tables ------------------------------------------------------------------------


def test_no_bare_agreement_is_an_acceptance() -> None:
    """"Go ahead" accepts; every word somebody might say to a colleague does not."""
    accepting = {
        pattern for pattern, reply in OFFER_PATTERNS.items() if reply is OfferReply.accept
    }
    declining = {
        pattern for pattern, reply in OFFER_PATTERNS.items() if reply is not OfferReply.accept
    }
    # Exact counts on both sides: an empty accepting set would satisfy the loop below.
    assert len(accepting) == 6
    assert len(declining) == 7
    assert len(OFFER_PATTERNS) == len(accepting) + len(declining) == 13

    for word in OVERHEARD:
        assert word not in OFFER_PATTERNS
        assert lookup_reply(word) is None
    # And every accepting pattern names the action rather than merely agreeing.
    for pattern in accepting:
        assert "go ahead" in pattern or "do " in pattern or pattern.endswith(" do it")


def test_one_utterance_has_one_meaning() -> None:
    """The three tables are disjoint, and the check that keeps them so is exercised."""
    for pattern in OFFER_PATTERNS:
        assert pattern == normalize(pattern)
        assert lookup(pattern) is None
        assert pattern not in _REPAIR_PATTERNS
        assert local_repair(pattern) is None
    # The control: both other tables do hold the things this one does not, so the three
    # assertions above are about disjointness rather than about two empty tables.
    assert lookup("next step") is not None
    assert local_repair("no not that") is not None

    # A colliding table is refused at import time, in both directions.
    original = offers_module.OFFER_PATTERNS
    try:
        offers_module.OFFER_PATTERNS = {"next step": OfferReply.accept}
        with pytest.raises(ValueError, match="already a fast phrase"):
            offers_module._check_patterns()
        offers_module.OFFER_PATTERNS = {"Go Ahead": OfferReply.accept}
        with pytest.raises(ValueError, match="normalized form"):
            offers_module._check_patterns()
    finally:
        offers_module.OFFER_PATTERNS = original
    # And the other direction, against `repair.py`'s own binding of the table — which is what
    # that check reads, so patching the offers module would prove nothing about it.
    repair_original = repair_module.OFFER_PATTERNS
    try:
        repair_module.OFFER_PATTERNS = {"undo": OfferReply.accept}
        with pytest.raises(ValueError, match="already an offer reply"):
            repair_check_patterns()
    finally:
        repair_module.OFFER_PATTERNS = repair_original
    # Restored, so the rest of the suite matches against the real table.
    assert offers_module.OFFER_PATTERNS is original
    assert lookup_reply("go ahead") is OfferReply.accept


def test_lookup_reply_normalizes_what_a_person_actually_says() -> None:
    """Case, punctuation and spacing, and untrusted text by the same path as a `str`."""
    assert lookup_reply("Go ahead!") is OfferReply.accept
    assert lookup_reply("  NOT   NOW  ") is OfferReply.not_now
    assert lookup_reply("Never again.") is OfferReply.never_again
    spoken = UntrustedText(value="please do that", source=UntrustedSource.user_speech)
    assert lookup_reply(spoken) is OfferReply.accept
    # And nothing near-miss matches: a table is not a classifier.
    for text in ("", "go", "ahead", "do", "go ahead and move the fixture", "not"):
        assert lookup_reply(text) is None


def test_the_three_nos_are_exactly_the_three_decline_reasons() -> None:
    """The documented coincidence, asserted — because the edge maps one onto the other."""
    from apps.spatial_server.proactive_accept import DECLINE_REPLIES

    nos = {reply.value for reply in OfferReply} - {OfferReply.accept.value}
    assert nos == {reason.value for reason in DeclineReason}
    assert nos == set(DECLINE_REPLIES)
    assert len(nos) == 3
    # Three different sentences: a decline the desk answered with the wrong one would tell an
    # operator it had stopped suggesting something it will suggest again in thirty seconds.
    assert len(set(DECLINE_REPLIES.values())) == 3
    for sentence in DECLINE_REPLIES.values():
        assert len(sentence) > 10


def test_an_accepting_reply_knows_it_accepts() -> None:
    """`accepts` is a read, so no caller compares against a literal."""
    assert OfferReply.accept.accepts is True
    for reply in (OfferReply.not_now, OfferReply.not_relevant, OfferReply.never_again):
        assert reply.accepts is False


# --- the turn --------------------------------------------------------------------------


def test_going_ahead_asks_the_sink_and_says_what_it_said(desk: Desk) -> None:
    """One accept, with this turn's own token and moment, and nothing counted as a phrase."""
    rig = Rig(desk, RecordingSink())
    result = rig.turn("go ahead", 7.5)
    assert isinstance(result, OfferResult)
    assert result.reply is OfferReply.accept
    assert result.spoken_reply == ACCEPTED
    assert result.acted is True
    assert outcome_of(result) == "offer_accept"
    assert acted_of(result) is True

    assert rig.sink is not None
    assert rig.sink.accepts == [(desk.wire, 7.5)]
    assert rig.sink.declines == []
    # The phrase table was never consulted, in either direction.
    assert (rig.phrases.hits, rig.phrases.misses) == (0, 0)
    assert rig.events() == ["listen_offer_answered"]

    # The control: an utterance that is *not* an offer reply does reach the table and is counted,
    # so the two zeroes above are about this turn rather than about an unwired sink.
    rig.turn("next step", 8.0)
    assert (rig.phrases.hits, rig.phrases.misses) == (1, 0)


def test_each_of_the_three_nos_reaches_the_sink_as_itself(desk: Desk) -> None:
    """A decline needs no token, acts on nothing, and carries which no it was."""
    rig = Rig(desk, RecordingSink())
    for index, (text, reply) in enumerate(
        (
            ("not now", OfferReply.not_now),
            ("that is not relevant", OfferReply.not_relevant),
            ("stop suggesting that", OfferReply.never_again),
        )
    ):
        result = rig.turn(text, 2.0 + index, wire=None)
        assert isinstance(result, OfferResult)
        assert result.reply is reply
        assert result.spoken_reply == DECLINED
        assert result.acted is False
        assert acted_of(result) is False
        assert outcome_of(result) == f"offer_{reply.value}"
    assert rig.sink is not None
    assert [reply for reply, _at in rig.sink.declines] == [
        "not_now",
        "not_relevant",
        "never_again",
    ]
    assert rig.sink.accepts == []


def test_an_unarmed_desk_refuses_an_acceptance_and_never_asks(desk: Desk) -> None:
    """No token, no acceptance — and it is not remembered for whoever signs in next."""
    rig = Rig(desk, RecordingSink())
    result = rig.turn("go ahead", 3.0, wire=None)
    assert isinstance(result, OfferResult)
    assert result.spoken_reply == NOT_ARMED
    assert result.acted is False
    assert rig.sink is not None
    assert rig.sink.accepts == []
    assert rig.events() == ["listen_offer_unarmed"]

    # A decline on the same unarmed desk still lands, because it acts on nothing.
    assert rig.turn("not now", 3.5, wire=None) is not None
    assert len(rig.sink.declines) == 1
    assert rig.events() == ["listen_offer_unarmed", "listen_offer_answered"]


def test_answering_an_offer_nobody_made_says_so(desk: Desk) -> None:
    """`None` from the sink, and no sink at all, both answer the operator the same way."""
    empty = Rig(desk, RecordingSink(outcome=None, decline=None))
    accepted = empty.turn("go ahead", 4.0)
    assert isinstance(accepted, OfferResult)
    assert accepted.spoken_reply == NOTHING_OFFERED
    assert accepted.acted is False
    declined = empty.turn("not now", 4.5)
    assert isinstance(declined, OfferResult)
    assert declined.spoken_reply == NOTHING_OFFERED
    assert empty.events() == ["listen_offer_absent", "listen_offer_absent"]

    # A desk with the feature off has no sink, and says the same sentence without auditing an
    # absent offer — there was nothing to answer, so nothing was refused.
    off = Rig(desk, None)
    result = off.turn("go ahead", 5.0)
    assert isinstance(result, OfferResult)
    assert result.spoken_reply == NOTHING_OFFERED
    assert result.acted is False
    assert off.events() == ["listen_offer_absent", "listen_offer_absent"]  # the shared audit log


def test_a_held_acceptance_settles_the_way_a_held_phrase_does(desk: Desk) -> None:
    """`settle_offer` drains on every frame, and only with a token."""
    sink = RecordingSink(settled=OfferOutcome(spoken_reply=SETTLED, acted=True))
    rig = Rig(desk, sink)
    assert rig.policy.settle_offer(None, 1.0) is None
    assert sink.settles == []

    outcome = rig.policy.settle_offer(desk.wire, 6.0)
    assert outcome is not None
    assert outcome.spoken_reply == SETTLED
    assert outcome.acted is True
    assert sink.settles == [(desk.wire, 6.0)]

    # A desk with no sink drains nothing rather than raising.
    assert Rig(desk, None).policy.settle_offer(desk.wire, 6.0) is None


def test_the_recording_sink_is_the_shape_the_package_declares() -> None:
    """The double satisfies `OfferSink` structurally, so these tests are about that Protocol."""
    assert isinstance(RecordingSink(), OfferSink)
