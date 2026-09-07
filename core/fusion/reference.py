"""What "that one" means, across a turn, across a modality, and across two surfaces.

Somebody points at a bracket and says "open that one". Three things have to happen: the pronoun
has to reach *something*, the something has to be allowed to cross from the bench to the screen,
and when two candidates are equally good the desk has to **ask** rather than pick. This module is
those three rules and nothing else — it is pure, it holds no state, and it acts on nothing.

**Asking means numbering, not describing.** Stage 4 settled this: `core/listen/notice.py` puts a
numbered ring on each candidate and says "say a number", because a desk that can point should
never read a list of objects aloud. So `candidates` here are `core.listen.notice.Candidate`s and
they are shown through the same `ScenePresenter`, drawn by the same `candidate_elements`. There is
deliberately no code path in this module that composes a sentence describing a candidate.

**A referent carries the reason it is one.** `pointed_at` is a hand the desk saw; `spoken_earlier`
is a turn the desk recorded; `linked_to_pointed` crossed a `Link`, which is a *hypothesis*, and it
scores below both of the things that were observed directly. A reader comparing two referents has
the reason and the number in front of them, which is the same argument `LinkBasis` makes.

**Everything this reads is bounded.** The turn history is bounded by count *and* age, like
`core.world.timeline.Timeline` and `core.fusion.store.LinkStore`: an unbounded reference window is
an unbounded store by another name, and a pronoun that can reach an hour back is a pronoun that
resolves to something the operator has forgotten saying. A pointing gesture is bounded far
tighter, because a hand that left the desk two seconds ago is not pointing at anything now.

Plan deviation (revision item 5): `resolve` takes the desk side as well. The plan's signature had
`links`, `pointing`, `screen` and `recent_turns`, which between them can only name an object by id
— so a pronoun could not have been resolved against a bench holding a distractor, which is exactly
what the tests have to prove.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedText
from core.fusion.correlate import AMBIGUITY_MARGIN, DeskObjectView
from core.fusion.display import ScreenElementView
from core.fusion.models import Link
from core.listen.notice import Candidate, ScenePresenter, candidate_elements

#: How many turns back a pronoun may reach. Eight, which is a couple of exchanges: further back
#: than an operator remembers saying is further back than they will recognise being answered.
MAX_RECENT_TURNS = 8

#: And how long. Thirty seconds — a pronoun that reaches a minute back resolves to whatever the
#: desk was doing before the interruption.
RECENT_TURN_MAX_AGE_S = 30.0

#: How long a pointing gesture still counts as pointing. Deliberately short: a hand that has left
#: the desk is not indicating anything, and treating a stale ray as live is how "that one" lands on
#: whatever somebody happened to touch last.
POINTING_WINDOW_S = 2.0

#: The words that mean "the thing we were just talking about". Matched whole, so "that" in "that
#: is wrong" counts and "thatch" does not.
PRONOUNS = frozenset({"that", "this", "it", "one", "them", "those", "these", "same"})

#: The words that mean the operator is asking for something to happen *on the screen*. Only these
#: let a reference cross from a desk object to its linked element — and only when a link exists.
SCREEN_VERBS = frozenset(
    {"open", "click", "select", "focus", "highlight", "scroll", "type", "close", "show"}
)


class ReferentKind(StrEnum):
    """Which surface the thing referred to is on."""

    desk_object = "desk_object"
    screen_element = "screen_element"


class ReferentReason(StrEnum):
    """Why this is a candidate at all. Ranked by value, like `LinkBasis`."""

    #: The phrase said its label.
    named_in_phrase = "named_in_phrase"
    #: A hand was pointing at it when the phrase was spoken.
    pointed_at = "pointed_at"
    #: A turn inside the window resolved to it.
    spoken_earlier = "spoken_earlier"
    #: A `Link` from something observed directly. Below both, because a link is a hypothesis.
    linked_to_pointed = "linked_to_pointed"


class UnresolvedReason(StrEnum):
    """Why nothing was referred to. Its own enumeration, and never collapsed to "no".

    Distinct from `core.fusion.models.UnlinkedReason`: that says why two things are not believed
    to be the same thing, this says why a phrase reached nothing. A caller that conflated them
    would report "we could not see the screen" when somebody simply said "hello".
    """

    #: The phrase holds no referring expression at all.
    no_referring_expression = "no_referring_expression"
    #: It refers, but nothing on either surface answers to it.
    nothing_referred_to = "nothing_referred_to"
    #: Two or more equally good candidates, and they were numbered. Carried on a resolution that
    #: *has* candidates, so a caller can tell "here are two" from "there were none".
    ambiguous_candidates = "ambiguous_candidates"
    #: Two or more equally good candidates and at least one has nowhere on the desk to draw a
    #: number. Refused rather than numbering the subset: numbering two of three and saying "say a
    #: number" lets an operator choose confidently from a list that quietly omitted the answer.
    unnumberable_candidates = "unnumberable_candidates"


#: What each reason is worth. Observed beats remembered beats inferred, by value, and the gap
#: between neighbours is wider than `AMBIGUITY_MARGIN` so a reason change is never a tie.
REASON_SCORE = {
    ReferentReason.named_in_phrase: 0.9,
    ReferentReason.pointed_at: 0.75,
    ReferentReason.spoken_earlier: 0.5,
    ReferentReason.linked_to_pointed: 0.3,
}


class RecentTurn(BaseModel):
    """One thing that was said, and what the desk resolved it to at the time.

    `desk_object_id` is what the *desk* concluded, not what the operator uttered: a turn history
    holding raw phrases would make this module re-resolve last turn's words with this turn's
    bench, which is how a pronoun ends up pointing at something that has since been moved.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: UntrustedText
    desk_object_id: str | None = None
    at_s: float = Field(ge=0.0)


class Pointing(BaseModel):
    """A hand indicating one desk object, and when it was seen doing so."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    desk_object_id: str = Field(min_length=1)
    at_s: float = Field(ge=0.0)


class Referent(BaseModel):
    """One thing a phrase might have meant, with the reason it is a candidate and a score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ReferentKind
    #: The desk object's id, or the screen element's **handle** — never a title or a selector.
    target: str = Field(min_length=1)
    reason: ReferentReason
    score: float = Field(ge=0.0, le=1.0)
    #: Where on the desk to draw a number, if there is anywhere. A screen element reached by
    #: crossing a link is drawn on the bench object somebody pointed at, because that is what
    #: they are looking at; an element nobody pointed at has no place here and is `None`.
    centre_mm: tuple[float, float] | None = None
    #: The link crossed to reach this, when one was. Present exactly when the reason says so.
    via_link_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _a_crossing_names_the_link_it_crossed(self) -> Referent:
        crossed = self.reason is ReferentReason.linked_to_pointed
        named = self.via_link_id is not None
        if crossed and not named:
            raise ValueError("a referent reached through a link says which link")
        if named and not crossed:
            raise ValueError(
                f"reason={self.reason} crossed no link, so it cannot name {self.via_link_id}"
            )
        return self


class Resolution(BaseModel):
    """One referent, or numbered candidates, or the reason there is neither.

    Exactly one of the three, enforced: a caller that could read a resolution as both "here is
    the answer" and "here are two possibilities" would act on the first one in the tuple, which
    is the guess this whole module exists to refuse.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    referent: Referent | None = None
    candidates: tuple[Candidate, ...] = ()
    reason: UnresolvedReason | None = None

    @model_validator(mode="after")
    def _exactly_one_answer(self) -> Resolution:
        if self.referent is not None:
            if self.candidates or self.reason is not None:
                raise ValueError("a resolved reference carries neither candidates nor a reason")
            return self
        if self.reason is None:
            raise ValueError("an unresolved reference says why")
        if self.candidates and self.reason is not UnresolvedReason.ambiguous_candidates:
            raise ValueError(f"reason={self.reason} cannot carry {len(self.candidates)} candidates")
        if not self.candidates and self.reason is UnresolvedReason.ambiguous_candidates:
            raise ValueError("ambiguous_candidates without the candidates is a bare refusal")
        return self

    @property
    def resolved(self) -> Referent | None:
        """The one referent, or `None`. Deliberately not a `bool`.

        `if resolution:` would read as "did it work", and a numbered ambiguity is neither a
        success nor a failure — it is a question the desk is asking.
        """
        return self.referent


def words(phrase: UntrustedText) -> tuple[str, ...]:
    """The phrase's own words, lowercased, punctuation dropped. Still nothing to act on."""
    rendered = phrase.as_display_text().lower()
    cleaned = "".join(character if character.isalnum() else " " for character in rendered)
    return tuple(word for word in cleaned.split() if word)


def refers(phrase: UntrustedText) -> bool:
    """Whether this phrase points at something without naming it."""
    return bool(PRONOUNS & set(words(phrase)))


def asks_for_the_screen(phrase: UntrustedText) -> bool:
    """Whether the phrase asks for something to happen on a screen rather than on the bench."""
    return bool(SCREEN_VERBS & set(words(phrase)))


def recent(turns: Sequence[RecentTurn], *, now_s: float) -> tuple[RecentTurn, ...]:
    """The turns a pronoun may reach: inside the age window, and at most `MAX_RECENT_TURNS`.

    Both bounds, applied in that order, so the count bound trims what the age bound left rather
    than the other way round — otherwise eight ancient turns would keep a fresh one out.
    """
    cutoff = now_s - RECENT_TURN_MAX_AGE_S
    inside = [turn for turn in turns if turn.at_s >= cutoff]
    return tuple(inside[-MAX_RECENT_TURNS:])


def _named(
    phrase: UntrustedText,
    desk: Sequence[DeskObjectView],
    screen: Sequence[ScreenElementView],
) -> list[Referent]:
    """Referents whose own label appears in the phrase, on either surface."""
    spoken = set(words(phrase))
    found: list[Referent] = []
    for item in desk:
        if spoken & set(words(item.label)):
            found.append(
                Referent(
                    kind=ReferentKind.desk_object,
                    target=item.object_id,
                    reason=ReferentReason.named_in_phrase,
                    score=REASON_SCORE[ReferentReason.named_in_phrase],
                    centre_mm=item.centre_mm,
                )
            )
    for element in screen:
        if spoken & set(words(element.label)):
            found.append(
                Referent(
                    kind=ReferentKind.screen_element,
                    target=element.handle,
                    reason=ReferentReason.named_in_phrase,
                    score=REASON_SCORE[ReferentReason.named_in_phrase],
                )
            )
    return found


def _centre_of(object_id: str, desk: Sequence[DeskObjectView]) -> tuple[float, float] | None:
    for item in desk:
        if item.object_id == object_id:
            return item.centre_mm
    return None


def _from_object(
    object_id: str,
    *,
    reason: ReferentReason,
    desk: Sequence[DeskObjectView],
    links: Sequence[Link],
    cross: bool,
) -> list[Referent]:
    """The object itself, or — when the phrase asked for the screen — what it links to.

    Crossing is not a *preference* between two answers: the phrase said "open", and a bracket
    cannot be opened. So when the operator asked for the screen and a link exists, the crossing
    is the answer and the bench object is not offered beside it. When no link exists, the object
    is, and the caller finds it cannot open a bracket — which is a truthful refusal rather than a
    silently substituted target.
    """
    centre_mm = _centre_of(object_id, desk)
    if cross:
        crossings = [link for link in links if link.desk_object_id == object_id]
        if crossings:
            return [
                Referent(
                    kind=ReferentKind.screen_element,
                    target=link.screen_element,
                    reason=ReferentReason.linked_to_pointed,
                    score=REASON_SCORE[ReferentReason.linked_to_pointed] * link.confidence,
                    centre_mm=centre_mm,
                    via_link_id=link.id,
                )
                for link in crossings
            ]
    return [
        Referent(
            kind=ReferentKind.desk_object,
            target=object_id,
            reason=reason,
            score=REASON_SCORE[reason],
            centre_mm=centre_mm,
        )
    ]


def _numbered(referents: Sequence[Referent], phrase: UntrustedText) -> Resolution:
    """Number the tied candidates, or refuse when one of them has nowhere to be numbered."""
    if any(referent.centre_mm is None for referent in referents):
        return Resolution(reason=UnresolvedReason.unnumberable_candidates)
    candidates: list[Candidate] = []
    for index, referent in enumerate(referents, start=1):
        centre_mm = referent.centre_mm
        if centre_mm is None:  # pragma: no cover - excluded by the guard above
            continue
        candidates.append(
            Candidate(
                index=index,
                # The phrase came from speech and the target from perception; neither is
                # something to act on, so the label stays wrapped — `Disambiguator` does the
                # same with a region id.
                label=UntrustedText(
                    value=f"{phrase.as_display_text()} ({referent.target})", source=phrase.source
                ),
                centroid_mm=centre_mm,
                region_id=referent.target,
            )
        )
    return Resolution(
        candidates=tuple(candidates), reason=UnresolvedReason.ambiguous_candidates
    )


def resolve(
    phrase: UntrustedText,
    *,
    desk: Sequence[DeskObjectView],
    links: Sequence[Link],
    pointing: Pointing | None,
    screen: Sequence[ScreenElementView],
    recent_turns: Sequence[RecentTurn],
    now_s: float,
) -> Resolution:
    """What the phrase meant: one thing, or a numbered question, or a stated absence.

    Pure. It reads no clock — `now_s` is a parameter — touches nothing, and returns a value; the
    caller decides whether to act, and a caller holding a `Resolution` with no `referent` has
    nothing to act on. That is the whole safety argument: there is no path from an ambiguous
    reference to an action, because the ambiguous branch does not carry a target.
    """
    named = _named(phrase, desk, screen)
    if named:
        return _one_of(named, phrase)

    if not refers(phrase):
        return Resolution(reason=UnresolvedReason.no_referring_expression)

    cross = asks_for_the_screen(phrase)
    if pointing is not None and now_s - pointing.at_s <= POINTING_WINDOW_S:
        return _one_of(
            _from_object(
                pointing.desk_object_id,
                reason=ReferentReason.pointed_at,
                desk=desk,
                links=links,
                cross=cross,
            ),
            phrase,
        )

    for turn in reversed(recent(recent_turns, now_s=now_s)):
        if turn.desk_object_id is None:
            continue
        return _one_of(
            _from_object(
                turn.desk_object_id,
                reason=ReferentReason.spoken_earlier,
                desk=desk,
                links=links,
                cross=cross,
            ),
            phrase,
        )
    return Resolution(reason=UnresolvedReason.nothing_referred_to)


def _one_of(referents: Sequence[Referent], phrase: UntrustedText) -> Resolution:
    """One referent when the best is clear of the next, numbered candidates when it is not."""
    if not referents:
        return Resolution(reason=UnresolvedReason.nothing_referred_to)
    ranked = sorted(referents, key=lambda referent: (-referent.score, referent.target))
    if len(ranked) > 1 and ranked[0].score - ranked[1].score < AMBIGUITY_MARGIN:
        tied = [
            referent
            for referent in ranked
            if ranked[0].score - referent.score < AMBIGUITY_MARGIN
        ]
        return _numbered(tied, phrase)
    return Resolution(referent=ranked[0])


def present(resolution: Resolution, presenter: ScenePresenter) -> int:
    """Put a number on each candidate, and return how many were drawn.

    Through `core.listen.notice.candidate_elements`, so the rings are the ones Stage 4 already
    draws and an operator has already learnt to read. There is nothing here that says a
    candidate's label out loud or writes it on the desk: the element's `content` is the number
    and only the number, which is what `test_two_candidates_are_numbered_and_not_described`
    asserts.
    """
    if not resolution.candidates:
        return 0
    return presenter.show(*candidate_elements(resolution.candidates))


__all__ = [
    "MAX_RECENT_TURNS",
    "POINTING_WINDOW_S",
    "PRONOUNS",
    "REASON_SCORE",
    "RECENT_TURN_MAX_AGE_S",
    "SCREEN_VERBS",
    "Pointing",
    "RecentTurn",
    "Referent",
    "ReferentKind",
    "ReferentReason",
    "Resolution",
    "UnresolvedReason",
    "asks_for_the_screen",
    "present",
    "recent",
    "refers",
    "resolve",
    "words",
]
