"""How much a skill can cost, and therefore what has to happen before it runs.

Four tiers, and the interesting one is `prohibited`: it exists so the word has a
place in the vocabulary, not so that a prohibited action can be gated at runtime.
A prohibited action is one whose code is not written. `SkillRegistry.register`
refuses the tier outright (Task 7), which is the only enforcement that cannot be
undone by a later `if` statement.

`requirement_for` raises on anything it does not recognise. A permissive default
here — "unknown tier, treat as info" — would be the single line that undoes the
whole package, so there is no default at all.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum


class RiskTier(StrEnum):
    info = "info"
    reversible = "reversible"
    consequential = "consequential"
    prohibited = "prohibited"

    @property
    def severity(self) -> int:
        return _SEVERITY[self]


class ConfirmationRequirement(StrEnum):
    none = "none"
    visual_ack = "visual_ack"
    explicit_confirm = "explicit_confirm"
    approver_role = "approver_role"


_SEVERITY: Mapping[RiskTier, int] = {
    RiskTier.info: 0,
    RiskTier.reversible: 1,
    RiskTier.consequential: 2,
    RiskTier.prohibited: 3,
}

REQUIREMENTS: Mapping[RiskTier, ConfirmationRequirement] = {
    # `info` and `reversible` run on the strength of the request alone: reading is
    # free, and an undo that is genuinely an undo (Task 9) is cheaper than a prompt.
    RiskTier.info: ConfirmationRequirement.none,
    RiskTier.reversible: ConfirmationRequirement.none,
    RiskTier.consequential: ConfirmationRequirement.explicit_confirm,
    RiskTier.prohibited: ConfirmationRequirement.approver_role,
}


def requirement_for(tier: RiskTier) -> ConfirmationRequirement:
    requirement = REQUIREMENTS.get(tier)
    if requirement is None:
        raise ValueError(f"Risk tier {tier!r} has no confirmation rule")
    return requirement
