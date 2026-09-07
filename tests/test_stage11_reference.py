"""Stage 11 Task 5: what "that one" means — and what happens when the desk cannot tell.

Three traps, and each of the five tests below is written against one of them.

**A resolver that always finds something.** "That one" reaching *whatever is nearest* passes any
test whose bench holds one object. So every scenario here holds a distractor that is a perfectly
good candidate by every criterion except the one under test, and every assertion names the id it
expected rather than asserting that *an* id came back.

**A desk that describes instead of pointing.** Stage 4 settled that ambiguity is answered with
numbered rings and "say a number". So the ambiguous test asserts the numbers are drawn through
`ScenePresenter` *and* that not one word of prose about a candidate reaches the desk.

**A refusal that is indistinguishable from an answer.** An unresolved reference carries no target
at all, so the test drives a caller that acts on `resolution.resolved` and asserts the action count
is zero — against a control, on the same caller, that acts exactly once.
"""

from __future__ import annotations

import pytest

from core.do.untrusted import UntrustedSource, UntrustedText
from core.fusion.correlate import AMBIGUITY_MARGIN, DeskObjectView
from core.fusion.display import ScreenElementView
from core.fusion.models import Link, LinkBasis, link_description
from core.fusion.reference import (
    MAX_RECENT_TURNS,
    POINTING_WINDOW_S,
    REASON_SCORE,
    RECENT_TURN_MAX_AGE_S,
    Pointing,
    RecentTurn,
    Referent,
    ReferentKind,
    ReferentReason,
    Resolution,
    UnresolvedReason,
    present,
    recent,
    resolve,
)
from core.listen.notice import CANDIDATE_PREFIX, Candidate
from core.surface.scene import SceneElement

SPOKEN = UntrustedSource.user_speech
SEEN = UntrustedSource.vision_model
SCREEN = UntrustedSource.host_screen

LEFT_MM = (100.0, 120.0)
RIGHT_MM = (300.0, 120.0)


def said(text: str) -> UntrustedText:
    return UntrustedText(value=text, source=SPOKEN)


def bracket(object_id: str, centre_mm: tuple[float, float], label: str = "bracket") -> DeskObjectView:
    return DeskObjectView(
        object_id=object_id,
        label=UntrustedText(value=label, source=SEEN),
        centre_mm=centre_mm,
    )


def row(handle: str, label: str = "Row 12") -> ScreenElementView:
    return ScreenElementView(
        handle=handle,
        display_id="display-1",
        centre_px=(400.0, 300.0),
        label=UntrustedText(value=label, source=SCREEN),
    )


def a_link(object_id: str, element: str, *, confidence: float = 0.9) -> Link:
    return Link(
        id=f"link-{object_id}-{element}",
        desk_object_id=object_id,
        screen_element=element,
        basis=LinkBasis.serial_match,
        confidence=confidence,
        observed_at_s=1.0,
        description=link_description(
            UntrustedText(value="bracket", source=SEEN),
            UntrustedText(value="Row 12", source=SCREEN),
        ),
    )


class Desk:
    """A `ScenePresenter` that records what it was asked to draw, and nothing else."""

    def __init__(self) -> None:
        self.shown: list[SceneElement] = []
        self.hidden: list[str] = []
        self.version = 0

    def show(self, *elements: SceneElement) -> int:
        self.shown.extend(elements)
        self.version += 1
        return self.version

    def hide(self, *element_ids: str) -> int:
        self.hidden.extend(element_ids)
        self.version += 1
        return self.version

    def withdraw_interactive(self) -> int:
        self.version += 1
        return self.version


class Caller:
    """Somebody who acts on a resolution — and only ever on a single referent."""

    def __init__(self) -> None:
        self.acted_on: list[str] = []

    def act(self, resolution: Resolution) -> None:
        referent = resolution.resolved
        if referent is None:
            return
        self.acted_on.append(referent.target)


def test_a_pronoun_resolves_across_a_turn() -> None:
    """"Open that one" after "the bracket on the left" — with a bracket on the right too."""
    desk = (bracket("object-left", LEFT_MM), bracket("object-right", RIGHT_MM))
    turns = (
        RecentTurn(text=said("the bracket on the left"), desk_object_id="object-left", at_s=1.0),
    )

    resolution = resolve(
        said("open that one"),
        desk=desk,
        links=(),
        pointing=None,
        screen=(),
        recent_turns=turns,
        now_s=2.0,
    )

    referent = resolution.resolved
    assert referent is not None, resolution.reason
    # By id, so a resolver that reached for the first object on the bench fails: the distractor
    # is the same label, the same shape and nearer the origin.
    assert referent.target == "object-left"
    assert referent.kind is ReferentKind.desk_object
    assert referent.reason is ReferentReason.spoken_earlier
    assert referent.score == pytest.approx(REASON_SCORE[ReferentReason.spoken_earlier])
    assert referent.via_link_id is None
    assert referent.centre_mm == LEFT_MM
    # A resolved reference is not also a question.
    assert resolution.candidates == ()
    assert resolution.reason is None

    # And the turn is what carried it: the same bench with the *other* object named resolves the
    # other way, so the pronoun follows the conversation rather than the geometry.
    other = resolve(
        said("open that one"),
        desk=desk,
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(
            RecentTurn(text=said("the right one"), desk_object_id="object-right", at_s=1.0),
        ),
        now_s=2.0,
    )
    assert other.resolved is not None
    assert other.resolved.target == "object-right"

    # A turn that resolved to nothing carries the pronoun nowhere.
    empty = resolve(
        said("open that one"),
        desk=desk,
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(RecentTurn(text=said("hello"), desk_object_id=None, at_s=1.0),),
        now_s=2.0,
    )
    assert empty.resolved is None
    assert empty.reason is UnresolvedReason.nothing_referred_to


def test_a_pronoun_resolves_across_a_modality() -> None:
    """A hand selects a bracket; the next words name a screen action on its linked row."""
    desk = (bracket("object-left", LEFT_MM), bracket("object-right", RIGHT_MM))
    links = (
        a_link("object-left", "element-row-12"),
        # The distractor link: the same confidence, the same basis, the wrong object.
        a_link("object-right", "element-row-13"),
    )
    pointing = Pointing(desk_object_id="object-left", at_s=2.0)

    crossed = resolve(
        said("open that one"),
        desk=desk,
        links=links,
        pointing=pointing,
        screen=(row("element-row-12"),),
        recent_turns=(),
        now_s=2.5,
    )
    referent = crossed.resolved
    assert referent is not None, crossed.reason
    assert referent.kind is ReferentKind.screen_element
    assert referent.target == "element-row-12"
    assert referent.reason is ReferentReason.linked_to_pointed
    assert referent.via_link_id == "link-object-left-element-row-12"
    # A crossing is worth the link's confidence, not the link's certainty: below every reason
    # that was observed directly, by value.
    assert referent.score == pytest.approx(REASON_SCORE[ReferentReason.linked_to_pointed] * 0.9)
    assert referent.score < REASON_SCORE[ReferentReason.pointed_at]
    # Numbered where the person is looking, which is the bench object they pointed at.
    assert referent.centre_mm == LEFT_MM

    # It crossed because the phrase asked for the screen. The identical inputs with a bench verb
    # stay on the bench — a resolver that always preferred the link would fail here.
    stayed = resolve(
        said("pick up that one"),
        desk=desk,
        links=links,
        pointing=pointing,
        screen=(row("element-row-12"),),
        recent_turns=(),
        now_s=2.5,
    )
    assert stayed.resolved is not None
    assert stayed.resolved.kind is ReferentKind.desk_object
    assert stayed.resolved.target == "object-left"
    assert stayed.resolved.reason is ReferentReason.pointed_at

    # And a hand that has left the desk is not pointing: past the window, with no turn to fall
    # back on, the reference reaches nothing rather than the object it used to indicate.
    stale = resolve(
        said("open that one"),
        desk=desk,
        links=links,
        pointing=pointing,
        screen=(row("element-row-12"),),
        recent_turns=(),
        now_s=2.0 + POINTING_WINDOW_S + 0.1,
    )
    assert stale.resolved is None
    assert stale.reason is UnresolvedReason.nothing_referred_to
    # Exactly at the edge it still counts, so the window is a window and not an off-by-one.
    edge = resolve(
        said("open that one"),
        desk=desk,
        links=links,
        pointing=pointing,
        screen=(),
        recent_turns=(),
        now_s=2.0 + POINTING_WINDOW_S,
    )
    assert edge.resolved is not None
    assert edge.resolved.target == "element-row-12"


def test_two_candidates_are_numbered_and_not_described() -> None:
    """Two brackets, one word. The desk draws a 1 and a 2 and says nothing about either."""
    desk = (bracket("object-left", LEFT_MM), bracket("object-right", RIGHT_MM))

    resolution = resolve(
        said("open the bracket"),
        desk=desk,
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(),
        now_s=2.0,
    )
    assert resolution.resolved is None
    assert resolution.reason is UnresolvedReason.ambiguous_candidates
    assert len(resolution.candidates) == 2, resolution.candidates
    assert [candidate.index for candidate in resolution.candidates] == [1, 2]
    assert [candidate.region_id for candidate in resolution.candidates] == [
        "object-left",
        "object-right",
    ]
    assert [candidate.centroid_mm for candidate in resolution.candidates] == [LEFT_MM, RIGHT_MM]
    assert all(isinstance(candidate, Candidate) for candidate in resolution.candidates)

    presenter = Desk()
    drawn = present(resolution, presenter)
    # The presentation went through the port, and the version it returned is the one the port
    # produced — a `present` that drew nothing would return the presenter's untouched 0.
    assert drawn == 1
    assert presenter.version == 1
    assert len(presenter.shown) == 2

    # Not one word of prose about a candidate reaches the desk: every element's content is its
    # own number, and no label text appears anywhere in what was drawn.
    contents = [element.content for element in presenter.shown]
    assert contents == ["1", "2"], contents
    for element in presenter.shown:
        assert element.id.startswith(CANDIDATE_PREFIX)
        rendered = " ".join(
            [element.id, element.content or "", *(str(value) for value in element.style.values())]
        ).lower()
        for word in ("bracket", "left", "right", "which", "did you mean"):
            assert word not in rendered, (word, rendered)

    # The control on the same presenter: a resolution with one referent draws nothing at all, so
    # the count above is a measurement rather than an initialiser.
    single = resolve(
        said("open the bracket"),
        desk=(bracket("object-left", LEFT_MM),),
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(),
        now_s=2.0,
    )
    assert single.resolved is not None
    assert present(single, presenter) == 0
    assert presenter.version == 1
    assert len(presenter.shown) == 2

    # And the tie is a tie because of the margin, not because ranking is broken: separate the two
    # by more than `AMBIGUITY_MARGIN` and one of them wins outright.
    clear = resolve(
        said("open that one"),
        desk=desk,
        links=(a_link("object-left", "element-row-12"),),
        pointing=Pointing(desk_object_id="object-left", at_s=2.0),
        screen=(),
        recent_turns=(),
        now_s=2.0,
    )
    assert clear.resolved is not None
    assert clear.candidates == ()
    assert REASON_SCORE[ReferentReason.pointed_at] - REASON_SCORE[
        ReferentReason.spoken_earlier
    ] > AMBIGUITY_MARGIN


def test_an_unresolvable_reference_asks_rather_than_guesses() -> None:
    """Zero referents, a stated reason, and a caller that acted zero times."""
    caller = Caller()

    nothing = resolve(
        said("open that one"),
        desk=(),
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(),
        now_s=2.0,
    )
    caller.act(nothing)
    assert nothing.resolved is None
    assert nothing.candidates == ()
    assert nothing.reason is UnresolvedReason.nothing_referred_to

    # A phrase that refers to nothing is a different answer from one that refers to something
    # absent, because the desk should ask a different question.
    greeting = resolve(
        said("hello there"),
        desk=(bracket("object-left", LEFT_MM),),
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(),
        now_s=2.0,
    )
    caller.act(greeting)
    assert greeting.resolved is None
    assert greeting.reason is UnresolvedReason.no_referring_expression

    # Two equally good candidates and one of them has nowhere on the desk to be numbered: refused
    # whole, rather than numbering the half that could be drawn.
    unnumberable = resolve(
        said("open the bracket"),
        desk=(bracket("object-left", LEFT_MM),),
        links=(),
        pointing=None,
        screen=(row("element-row-12", label="bracket"),),
        recent_turns=(),
        now_s=2.0,
    )
    caller.act(unnumberable)
    assert unnumberable.resolved is None
    assert unnumberable.candidates == ()
    assert unnumberable.reason is UnresolvedReason.unnumberable_candidates

    assert caller.acted_on == [], caller.acted_on

    # The control, on the same caller: one resolvable reference and it acts exactly once. Without
    # this the count above would pass for a caller that never acts on anything.
    caller.act(
        resolve(
            said("open the bracket"),
            desk=(bracket("object-left", LEFT_MM),),
            links=(),
            pointing=None,
            screen=(),
            recent_turns=(),
            now_s=2.0,
        )
    )
    assert caller.acted_on == ["object-left"]

    # And a resolution cannot be read both ways: a target beside a question is refused outright.
    with pytest.raises(ValueError, match="neither candidates nor a reason"):
        Resolution(
            referent=Referent(
                kind=ReferentKind.desk_object,
                target="object-left",
                reason=ReferentReason.pointed_at,
                score=0.75,
            ),
            reason=UnresolvedReason.ambiguous_candidates,
        )
    with pytest.raises(ValueError, match="says why"):
        Resolution()


def test_a_recent_turn_window_is_bounded() -> None:
    """Bounded by count *and* age, each asserted exactly with the other held open."""
    assert MAX_RECENT_TURNS == 8
    assert RECENT_TURN_MAX_AGE_S == pytest.approx(30.0)
    assert POINTING_WINDOW_S == pytest.approx(2.0)

    # The count bound, every turn well inside the age window.
    many = tuple(
        RecentTurn(text=said(f"turn {index}"), desk_object_id=f"object-{index}", at_s=1.0)
        for index in range(MAX_RECENT_TURNS + 3)
    )
    kept = recent(many, now_s=2.0)
    assert len(kept) == MAX_RECENT_TURNS
    # Exactly the newest eight, in order: a bound that kept the *oldest* eight fails here.
    assert [turn.desk_object_id for turn in kept] == [
        f"object-{index}" for index in range(3, MAX_RECENT_TURNS + 3)
    ]

    # The age bound, with a count bound nothing can reach.
    old = RecentTurn(text=said("long ago"), desk_object_id="object-old", at_s=0.0)
    fresh = RecentTurn(text=said("just now"), desk_object_id="object-fresh", at_s=25.0)
    survivors = recent((old, fresh), now_s=31.0)
    assert [turn.desk_object_id for turn in survivors] == ["object-fresh"]
    # At exactly the cutoff a turn is still inside the window.
    assert len(recent((old,), now_s=RECENT_TURN_MAX_AGE_S)) == 1
    assert recent((old,), now_s=RECENT_TURN_MAX_AGE_S + 0.1) == ()

    # And `resolve` honours it rather than reading the raw sequence: the aged turn names an object
    # that is right there on the bench, and the pronoun still reaches nothing.
    lapsed = resolve(
        said("open that one"),
        desk=(bracket("object-old", LEFT_MM),),
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(old,),
        now_s=31.0,
    )
    assert lapsed.resolved is None
    assert lapsed.reason is UnresolvedReason.nothing_referred_to

    # The paired positive over the same call: inside the window the very same turn resolves.
    inside = resolve(
        said("open that one"),
        desk=(bracket("object-old", LEFT_MM),),
        links=(),
        pointing=None,
        screen=(),
        recent_turns=(old,),
        now_s=5.0,
    )
    assert inside.resolved is not None
    assert inside.resolved.target == "object-old"
