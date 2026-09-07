"""What a link is, and the shape that keeps it a hypothesis.

Every field here exists to make a link arguable. `basis` says why anybody believes it,
`confidence` says how much, `observed_at_s` says when, and `confirmed_by` says which person put
their name to it. There is nowhere to write an `Outcome`, no field named `passed`, `ok`,
`verified` or `true`, and no method that returns `bool` from a judgement.

**`LinkBasis` has no `unknown` member.** Every other enumeration in this repository that describes
an *absence* has one — `Occupancy.unknown`, `ScreenUnknown`, `UnlocalisedReason` — because "we
could not look" is a real answer. A basis is not an absence: it is the reason a link exists at
all, so a link without one is not a low-quality link, it is not a link. The absence case is
`UnlinkedReason`, which is returned *instead of* a link.

**Evidence travels as a content hash, not as an `EvidenceRef`.** The plan asked for the ref, and
the ref lives in `core.verify.evidence`, which imports `core.verify.models` — where `Verdict` and
`Outcome` are. Importing it would make a verdict *reachable* from this package, and
`tests/test_stage11_architecture.py` asserts it is not. A hash is what an `EvidenceRef` is
addressed by; whoever wants the picture asks `EvidenceStore` for it, from a layer that is allowed
to know about both. Recorded as revision item 1.

**A link's own description is untrusted.** It is derived from two strings the desk did not write
— a tracked object's label and an accessibility node's — so it is untrusted for the same reason
both halves are, and there is no laundering step in the middle. `f"{link.description}"` raises;
`as_display_text()` renders it on the desk.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedSource, UntrustedText

#: How long a description may be before it is elided. A link is pointed at on the desk, not read
#: aloud, so this is a label's length and not a paragraph's.
MAX_DESCRIPTION_CHARS = 120


class LinkBasis(StrEnum):
    """Why this correspondence is believed. Five values, and deliberately no `unknown`."""

    #: A serial the camera decoded appears in a screen element. The strongest thing this package
    #: can say, and still a hypothesis: two units carrying the same serial pattern on one bench is
    #: exactly the ambiguity `core.verify.identity.IdentityResolver` already refuses to resolve.
    serial_match = "serial_match"
    #: The object is where the screen is — near a display's edge, or under a pointing ray that
    #: lands on the display plane. Needs a display pose *and* a desk calibration.
    spatial_proximity = "spatial_proximity"
    #: Something happened on the desk and something changed on the screen inside one window. The
    #: weakest basis, and it ranks below the other two by value rather than by convention.
    temporal_coincidence = "temporal_coincidence"
    #: A person said these two things are the same thing.
    operator_confirmed = "operator_confirmed"
    #: A model proposed it. Carried so a reader can discount it, never promoted by agreement.
    model_suggested = "model_suggested"


#: The most a basis may ever be worth, by basis. The bands do not overlap, so a serial match
#: outranks every proximity match and every proximity match outranks every coincidence — the
#: ranking is a property of *why* we believe something, and a measurement only modulates within
#: its own band. `model_suggested` sits at the bottom on purpose: a model agreeing with itself
#: cannot climb, and Stage 5.8 already established that a model's answer is advisory.
#:
#: Ranked by value rather than by a `sorted(key=...)` convention somewhere, because a reader
#: comparing two links has only the numbers in front of them.
BASIS_CEILING: Mapping[LinkBasis, float] = MappingProxyType(
    {
        LinkBasis.operator_confirmed: 1.0,
        LinkBasis.serial_match: 0.9,
        LinkBasis.spatial_proximity: 0.6,
        LinkBasis.temporal_coincidence: 0.3,
        LinkBasis.model_suggested: 0.2,
    }
)


class UnlinkedReason(StrEnum):
    """Why there is no link. Every absence in this package carries one of these.

    The `UnlocalisedReason` precedent from Stage 5: a part with no marker sighting is reported
    with the reason it has none, never defaulted to the desk origin. A missing link is reported
    the same way, because "these two are not related" and "we had no way to tell" are different
    answers and only one of them is worth acting on.
    """

    no_display_pose = "no_display_pose"
    no_desk_calibration = "no_desk_calibration"
    no_tree = "no_tree"
    no_candidate = "no_candidate"
    ambiguous_candidates = "ambiguous_candidates"


class OperatorConfirmation(BaseModel):
    """A person said so, and when. Deliberately carries no outcome.

    `principal_id` rather than a display name: the audit log already holds the name, and a
    confirmation is checked against a principal. There is no `approved: bool` — the existence of
    this object *is* the confirmation, and a boolean would invite a `False` that reads as a denial
    nobody recorded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    principal_id: str = Field(min_length=1)
    confirmed_at_s: float = Field(ge=0.0)


class Link(BaseModel):
    """One believed correspondence between something on the desk and something on a screen."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    #: The world's own id for the physical thing. A string, because `LinkStore` is keyed by it and
    #: `core/fusion/` does not import `core.world`.
    desk_object_id: str = Field(min_length=1)
    #: A Stage 10 element **handle** — a per-session id this process minted — never a window
    #: title, a path or a selector a page could compose.
    screen_element: str = Field(min_length=1)
    basis: LinkBasis
    #: Bounded 0–1 and never compared against a literal anywhere in this package.
    confidence: float = Field(ge=0.0, le=1.0)
    observed_at_s: float = Field(ge=0.0)
    #: Present only once a person has confirmed it, and then `basis` is `operator_confirmed`
    #: *as well* — the two are checked against each other below.
    confirmed_by: OperatorConfirmation | None = None
    #: The SHA-256 of a stored picture, if a picture was kept. See the module docstring for why
    #: this is a hash rather than an `EvidenceRef`.
    evidence_hash: str | None = Field(default=None, min_length=1)
    description: UntrustedText

    @model_validator(mode="after")
    def _confirmation_matches_basis(self) -> Link:
        """A confirmed link says `operator_confirmed`, and one that says so names a person.

        Both directions, because either half alone is a lie of a different kind: a confirmation
        with another basis hides that a person was asked, and `operator_confirmed` with nobody
        named claims an authority no principal gave.
        """
        confirmed = self.confirmed_by is not None
        claims = self.basis is LinkBasis.operator_confirmed
        if confirmed and not claims:
            raise ValueError(
                "a link carrying an OperatorConfirmation must have "
                f"basis=operator_confirmed, not {self.basis}"
            )
        if claims and not confirmed:
            raise ValueError("basis=operator_confirmed needs the confirmation that names who")
        return self


class LinkResult(BaseModel):
    """What a correlator produced: some links, or the reason it produced none.

    A refusal carries no links, the way `core.world.understanding.SceneUnderstanding` carrying a
    refusal carries no things. The two are mutually exclusive and the validator enforces it, so a
    caller cannot read "we could not tell" as "there is nothing there".
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    links: tuple[Link, ...] = ()
    reason: UnlinkedReason | None = None

    @model_validator(mode="after")
    def _a_refusal_carries_nothing(self) -> LinkResult:
        if self.links and self.reason is not None:
            raise ValueError(
                f"a result carrying {len(self.links)} link(s) cannot also carry {self.reason}"
            )
        if not self.links and self.reason is None:
            raise ValueError("an empty result must say why it is empty")
        return self


def link_description(desk_label: UntrustedText, screen_label: UntrustedText) -> UntrustedText:
    """The two endpoints' own words, joined and still untrusted.

    Neither half was written by this desk, so the join is not either. The source is the *screen*
    one, which is the more aggressive of the two: a page choosing its own title is spec §9.4
    arriving one step further in than a sticker on a bracket, and a reader deciding how much to
    trust a description should be told the worse of the two provenances rather than the average.
    """
    desk = desk_label.as_display_text()
    screen = screen_label.as_display_text()
    joined = f"{desk} ↔ {screen}"
    if len(joined) > MAX_DESCRIPTION_CHARS:
        joined = joined[: MAX_DESCRIPTION_CHARS - 1] + "…"
    return UntrustedText(value=joined, source=UntrustedSource.host_screen)


__all__ = [
    "BASIS_CEILING",
    "MAX_DESCRIPTION_CHARS",
    "Link",
    "LinkBasis",
    "LinkResult",
    "OperatorConfirmation",
    "UnlinkedReason",
    "link_description",
]
