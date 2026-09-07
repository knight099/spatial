"""What the desk may say, what it may offer, and how a person says no.

Three types and three rules.

**A suggestion states a deterministic basis.** `SuggestionBasis` is enumerated over things the
desk *read* — a timeline event, an occupancy cell, a verdict already recorded, a link already
confirmed, the procedure's ordinal, a part that could not be found. There is deliberately **no
`model_inference` member**, and that absence is the rule rather than a gap: a model may *phrase*
a suggestion (`Suggestion.text` is `UntrustedText`, so it cannot be interpolated into a decision
and cannot widen a capability) and may never *be* its reason. If the only thing behind a sentence
is that a model produced it, the desk has nothing to point at, and pointing at the thing is the
whole presentation.

**A suggestion has a stable id.** `suggestion_id` is a digest of the basis and the id of the thing
observed, and nothing else — no clock, no counter, no text. That is what makes a decline mean
something: the same observation on the next cycle produces the same id, so "not now" suppresses
*this* idea rather than the next thirty seconds of every idea. It also means a *different*
observation produces a different id, which is why both halves are asserted: an id that never
changed would silence the desk permanently at the first decline.

**An offer holds no handle.** It names a skill, carries the tier that skill declares *in the
registry*, and describes what would happen. The handle is minted at acceptance, in `accept.py`,
and there is nothing on an `Offer` to call `.execute()` with. The tier is read rather than stated
for the same reason `RepairPolicy._mutating` reads it: an idea the desk had is not lower-risk than
the same idea spoken aloud, and `offer_for` refuses a caller who claims otherwise.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Container
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, field_validator

from core.do.registry import SkillRegistry
from core.do.risk import ConfirmationRequirement, RiskTier, requirement_for
from core.do.untrusted import UntrustedSource, UntrustedText

#: How long a `not_now` decline keeps its suggestion quiet. Conservative, and an instrument rather
#: than a measurement — see the note on `core.proactive.budget`.
NOT_NOW_COOL_OFF_S = 300.0

#: A basis detail is an *identifier*, so this is what one may look like. Prose does not match, which
#: is the point: "the operator seems to have finished" is a sentence somebody could be talked into
#: writing, and an id is a thing a reader can go and look at.
BASIS_DETAIL_PATTERN = re.compile(r"^[A-Za-z0-9_.:\-]{1,64}$")

#: Digest length for a suggestion id. Twelve hex characters, matching `pseudonym_for`'s truncation:
#: long enough that two live observations do not collide, short enough to read in a payload.
_ID_CHARS = 12


class SuggestionBasis(StrEnum):
    """Why the desk believes there is something worth saying.

    Every member names a **deterministic read** of state the desk already owns. Adding a member
    means adding an observer in `notice.py` that reads something real; there is no member that
    means "a model thought so", and `tests/test_stage12_models.py` asserts this set by value.
    """

    #: An event in `core.world.timeline.Timeline` — the strongest basis here, because the timeline
    #: is written by exactly three writers and a verifier already judges against it.
    timeline_event = "timeline_event"
    #: A Desk Sense occupancy cell that changed. Never an `unknown` cell: "we cannot see there" is
    #: not an observation about the desk, it is one about the camera.
    occupancy_change = "occupancy_change"
    #: A `Verdict` the `VerificationService` already recorded. Read only — this package cannot
    #: construct one, cannot name an `Outcome`, and the Stage 5.5 → 6A gate is why.
    recorded_verdict = "recorded_verdict"
    #: A Stage 11 `Link` an operator confirmed. Only that basis: a `temporal_coincidence` link is a
    #: claim at 0.3 confidence, and interrupting somebody over one is how an assistant loses a desk.
    confirmed_link = "confirmed_link"
    #: Where the loaded procedure is. The ordinal, read from the `ProcedureHost`, never a step index
    #: held here.
    procedure_position = "procedure_position"
    #: A part the marker detector could not find, with the `UnlocalisedReason` already attached.
    unlocalised_part = "unlocalised_part"


class DeclineReason(StrEnum):
    """The three ways to say no, and they are not the same answer."""

    #: Right idea, wrong moment. Quiet for `NOT_NOW_COOL_OFF_S`, then offerable again.
    not_now = "not_now"
    #: Wrong idea about this thing. Quiet for the rest of the session for *this* suggestion id.
    not_relevant = "not_relevant"
    #: Wrong idea, permanently. Quiet for the session, and counted separately, because a station
    #: collecting these is a station telling us which observer should not have been written.
    never_again = "never_again"


class TierMisstated(ValueError):
    """A caller offered a skill while claiming a tier the registry does not declare."""


def suggestion_id(basis: SuggestionBasis, basis_detail: str) -> str:
    """A stable id for one idea about one thing.

    Deterministic in both directions, and that is asserted both ways: the same observation
    recomputed gives the same id (so a decline suppresses it), and a different observation gives a
    different one (so a decline does not suppress everything). No clock and no counter goes in
    here — an id that moved with the clock would make every suppression a no-op.
    """
    digest = hashlib.sha256(f"{basis.value}\x1f{basis_detail}".encode())
    return digest.hexdigest()[:_ID_CHARS]


class Suggestion(BaseModel):
    """Something the desk noticed and could say out loud."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: `suggestion_id(basis, basis_detail)`. Held rather than derived so a payload and a decline
    #: agree without either recomputing.
    id: str
    basis: SuggestionBasis
    #: The id of the thing observed — an event id, a cell key, a step id, a part id, a link id.
    #: Never prose; `BASIS_DETAIL_PATTERN` is what makes that a rule rather than a convention.
    basis_detail: str
    #: How it would be said. `None` is fine and common: `present.py` has a deterministic line for
    #: every basis, and a model is an improvement to the phrasing, not a source of the idea.
    text: UntrustedText | None = None
    made_at_s: float

    @field_validator("basis_detail")
    @classmethod
    def _detail_is_an_identifier(cls, value: str) -> str:
        if not BASIS_DETAIL_PATTERN.match(value):
            raise ValueError(
                "basis_detail must be the identifier of the thing observed, not prose: "
                f"{value!r} does not match {BASIS_DETAIL_PATTERN.pattern}"
            )
        return value

    @field_validator("id")
    @classmethod
    def _id_is_a_digest(cls, value: str) -> str:
        if len(value) != _ID_CHARS or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"id must be a {_ID_CHARS}-character digest, not {value!r}")
        return value

    @field_validator("made_at_s")
    @classmethod
    def _made_at_is_not_negative(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("made_at_s is loop seconds and cannot be negative")
        return value


class Offer(BaseModel):
    """A suggestion plus the one thing the desk would ask the gateway to do about it.

    Read the fields: a skill *name*, a tier, a description, and the suggestion. There is no
    handle, no session, no token and no `SkillRequest`, so an offer sitting outstanding for four
    minutes is a sentence and not a pending action. `tests/test_stage12_architecture.py` walks
    these annotations, because "we did not put a handle on it" is a claim worth a release blocker.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    suggestion: Suggestion
    #: The registered skill name. A name is not authority: `accept.py` still has to get past the
    #: token, the capability set, the skill gate and the tier's confirmation requirement.
    skill: str
    #: Read from `SkillSpec.tier`, never chosen here.
    tier: RiskTier
    #: `SkillSpec.description` — the desk's own words about its own skill, so a plain `str`.
    description: str
    offered_at_s: float

    @property
    def needs_confirmation(self) -> bool:
        """Whether acceptance goes through `request_confirmation` and the hold.

        A lexical read of `core.do.risk.REQUIREMENTS`, not a decision, and not a second opinion:
        the tier→requirement table is the platform's one answer, and restating it as "anything above
        `info`" here would have held a `reversible` offer the gateway was happy to run — two answers
        to one question, which is the defect this whole file is arranged against. `accept.py` asks
        the gateway the same question again, and the gateway's answer is the one that binds.
        """
        return requirement_for(self.tier) is ConfirmationRequirement.explicit_confirm


class Decline(BaseModel):
    """A person said no, and which no it was."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suggestion_id: str
    reason: DeclineReason
    at_s: float

    @property
    def permanent(self) -> bool:
        """Whether this decline lasts the session."""
        return self.reason in {DeclineReason.not_relevant, DeclineReason.never_again}


class SuggestionBuilder:
    """Builds suggestions, and refuses to build one it cannot substantiate.

    The refusal is the feature. An observer that has an id for a thing which is no longer on the
    desk — an evicted timeline event, a part that has since been localised, a link the store has
    aged out — is an observer about to interrupt somebody over nothing. So the id has to be found
    in what the caller can still see, and every refusal is counted, because a builder that quietly
    returned `None` would make an observer look correct by making it look silent.
    """

    def __init__(self) -> None:
        self._unsubstantiated = 0
        self._made = 0

    @property
    def unsubstantiated(self) -> int:
        """How many suggestions were refused for naming something that is not there."""
        return self._unsubstantiated

    @property
    def made(self) -> int:
        """How many were built. Published beside the refusals so neither is read alone."""
        return self._made

    def build(
        self,
        *,
        basis: SuggestionBasis,
        basis_detail: str,
        observed: Container[str],
        now_s: float,
        text: UntrustedText | None = None,
    ) -> Suggestion | None:
        """A suggestion about `basis_detail`, or `None` if the desk cannot still see it.

        `observed` is whatever the observer can enumerate right now — event ids, part ids, link
        ids. Passing something that contains everything defeats this, which is why each observer's
        test asserts a zero against a control that reaches exactly one.
        """
        if basis_detail not in observed:
            self._unsubstantiated += 1
            return None
        self._made += 1
        return Suggestion(
            id=suggestion_id(basis, basis_detail),
            basis=basis,
            basis_detail=basis_detail,
            text=text,
            made_at_s=now_s,
        )


def offer_for(
    suggestion: Suggestion,
    *,
    skill: str,
    registry: SkillRegistry,
    now_s: float,
    claimed_tier: RiskTier | None = None,
) -> Offer:
    """An offer about `suggestion`, with the tier read off the registry.

    `claimed_tier` exists so a caller who has an opinion about the risk gets an exception rather
    than a quiet correction. `RepairPolicy._mutating` is the precedent: the tier belongs to the
    skill, and the route by which somebody had the idea does not change it.

    Raises `UnknownSkill` for a skill that is not registered — an offer about a skill nobody
    declared is an offer nobody could accept.
    """
    spec = registry.get(skill)
    if claimed_tier is not None and claimed_tier is not spec.tier:
        raise TierMisstated(
            f"skill {skill!r} is {spec.tier.value} in the registry, not {claimed_tier.value}: "
            "the tier comes from the registry, not from how the idea arose"
        )
    return Offer(
        suggestion=suggestion,
        skill=spec.name,
        tier=spec.tier,
        description=spec.description,
        offered_at_s=now_s,
    )


def phrased(value: str) -> UntrustedText:
    """Wrap a model's phrasing of a suggestion.

    The one construction site for `Suggestion.text` in this package. `UntrustedSource.language_model`
    rather than a new source: it is exactly what that value means, and a phrase is the only thing a
    model contributes here.
    """
    return UntrustedText(value=value, source=UntrustedSource.language_model)


__all__ = [
    "BASIS_DETAIL_PATTERN",
    "NOT_NOW_COOL_OFF_S",
    "Decline",
    "DeclineReason",
    "Offer",
    "Suggestion",
    "SuggestionBasis",
    "SuggestionBuilder",
    "TierMisstated",
    "offer_for",
    "phrased",
    "suggestion_id",
]
