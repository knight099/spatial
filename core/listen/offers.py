"""Answering something the desk offered, out loud.

The desk can say "that cell is blocked — shall I move the panel?" and until now there was no way to
answer it. `core.proactive.accept` has held the whole acceptance path since Stage 12 — the ledger,
the one-shot spend, the hold and the single `execute` call site — and nothing called it, so
`suggestion_accepted` and `suggestion_declined` were counters about a path with no caller.

This is the caller's vocabulary, and it lives here rather than in `core/proactive/` for two reasons
that are the same reason twice:

**`core/listen/` may not know that `core/proactive/` exists.** The industrial artefact does not
contain `core/proactive/`, and it does contain all of `core/listen/`, so a spoken acceptance cannot
name an `Offer`, a `Decline` or a `DeclineReason`. What crosses is an `OfferSink` — a Protocol in
this package's own vocabulary, satisfied structurally at the edge — and a decline reason travels as
this module's own `OfferReply.value`, the way `SKILL_BY_BASIS` carries a basis as a plain string.

**An acceptance is a spoken turn, which is what the platform already decided.** `routes/proactive.py`
says in writing that there is no `POST /api/proactive/accept`, and `tests/test_server.py` asserts
its absence: "yes, do that" is a `SkillRequest` through `DoGateway`, held for the same window a
spoken mutating phrase is held for. That window *is* `TRANSCRIPT_HOLD_S`, and `accept.py` already
holds a consequential offer for exactly it. So the answer arrives the way every other instruction to
this desk arrives, through `RepairPolicy`, and gets the same show-before-acting treatment.

**There is no "yes" on its own.** Every accepting pattern here names the action ("go ahead", "do
that", "yes do that"), because a bare "yes" is the most common word in a workshop conversation and
the desk is listening to a room. An acceptance is one keystroke away from an action on the host; a
word somebody said to a colleague must not be it.

The three declines are the three `core.proactive.models.DeclineReason` members and no more, because
the budget already knows what to do with each: "not now" goes quiet for a cool-off, "not relevant"
for the session, and "never again" for the session *and* into a count that says which observer
should not have been written.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from core.do.untrusted import UntrustedText
from core.listen.phrases import lookup, normalize

#: What the desk says when somebody answers an offer that is not there. A sentence rather than
#: silence: an operator who said "go ahead" and heard nothing cannot tell a desk that missed them
#: from a desk that acted.
NOTHING_OFFERED = "There is nothing I offered to do."

#: And when the desk was answered by somebody who has not armed it. The router's own refusal is
#: about a phrase; this one is about an offer, and both name the same missing thing.
NOT_ARMED = "Nobody has signed in at this desk, so I cannot act on that."


class OfferReply(StrEnum):
    """Yes, or one of the three different ways of saying no.

    The three declining members carry the *same values* as `core.proactive.models.DeclineReason`,
    and that is a deliberate, documented coincidence rather than an import: this package cannot see
    that enum, and the edge maps one to the other in one place, where a mismatch is a `KeyError`
    rather than a decline quietly becoming a different decline.
    """

    accept = "accept"
    not_now = "not_now"
    not_relevant = "not_relevant"
    never_again = "never_again"

    @property
    def accepts(self) -> bool:
        """Whether this reply is a yes. A read, so no caller compares against a literal."""
        return self is OfferReply.accept


#: The patterns, normalized. Deliberately short and deliberately explicit — every accepting pattern
#: names the action, and none of them is a bare "yes".
OFFER_PATTERNS: Mapping[str, OfferReply] = {
    "go ahead": OfferReply.accept,
    "yes go ahead": OfferReply.accept,
    "yes do that": OfferReply.accept,
    "yes do it": OfferReply.accept,
    "please do that": OfferReply.accept,
    "do that": OfferReply.accept,
    "not now": OfferReply.not_now,
    "not right now": OfferReply.not_now,
    "maybe later": OfferReply.not_now,
    "not relevant": OfferReply.not_relevant,
    "that is not relevant": OfferReply.not_relevant,
    "never again": OfferReply.never_again,
    "stop suggesting that": OfferReply.never_again,
}


def _check_patterns() -> None:
    """Refuse an overlapping or unnormalized table at import time, as `phrases.py` does.

    A pattern under two tables is an utterance whose meaning depends on which table is consulted
    first, and the fix for that is never to allow it. `repair.py` runs the other half of this check
    against its own patterns, because it imports this module and the arrow only points one way.
    """
    for pattern in OFFER_PATTERNS:
        if pattern != normalize(pattern):
            raise ValueError(f"Offer pattern {pattern!r} is not in normalized form")
        if lookup(pattern) is not None:
            raise ValueError(f"Offer pattern {pattern!r} is already a fast phrase")


_check_patterns()


def lookup_reply(text: str | UntrustedText) -> OfferReply | None:
    """The offer reply this text is, or `None`.

    Takes `UntrustedText` as well as `str` for the reason `local_repair` does: what a person said
    reaches this as untrusted text everywhere in the running desk, and a lexical table cannot be
    widened by its input — matching a pattern selects one of four enumerated members and can never
    produce a skill name, an argument or a capability.
    """
    raw = text.as_display_text() if isinstance(text, UntrustedText) else text
    return OFFER_PATTERNS.get(normalize(raw))


class OfferOutcome(BaseModel):
    """What answering an offer did: a sentence, and whether anything happened on the host.

    Two fields rather than one, because the first acceptance of a *consequential* offer is held for
    the same window a spoken mutating phrase is held for and has therefore changed nothing yet. A
    caller that read only the sentence would report a hold as an action, and `/api/listen/say`
    publishes exactly that bit as `acted`.
    """

    model_config = ConfigDict(frozen=True)

    spoken_reply: str
    #: True only when something reached the host. A decline is never true: taking a ring off the
    #: desk is this desk's own business, and a count of actions that included declines would say
    #: the desk acted every time somebody told it not to.
    acted: bool = False


@runtime_checkable
class OfferSink(Protocol):
    """Whatever holds the outstanding offers, in this package's vocabulary.

    Neither method takes a session id, and that is the boundary working rather than an omission:
    the desk was armed by somebody, the edge is what knows who, and a spoken turn that could name a
    session would be a spoken turn that could name *another* session.

    The first two return `None` when there was nothing outstanding to answer — which is a different
    thing from an empty reply, and `NOTHING_OFFERED` is what the caller says instead.
    `settle_outstanding` is the offer path's counterpart to `RepairPolicy.settle`: it is called on
    every drain rather than in answer to anything, and `None` means "nothing was waiting", which is
    the ordinary case and says nothing out loud.
    """

    def accept_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None: ...

    def decline_outstanding(self, reply: str, *, now_s: float) -> OfferOutcome | None: ...

    def settle_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None: ...


__all__ = [
    "NOTHING_OFFERED",
    "NOT_ARMED",
    "OFFER_PATTERNS",
    "OfferOutcome",
    "OfferReply",
    "OfferSink",
    "lookup_reply",
]
