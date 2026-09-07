"""Stage 3 Task 4: the tier table must be exhaustive and must never default."""

from __future__ import annotations

import pytest

from core.do.risk import REQUIREMENTS, ConfirmationRequirement, RiskTier, requirement_for


def test_unknown_tier_raises_rather_than_defaulting() -> None:
    """A permissive default here is the whole security model's failure mode: every
    unrecognised tier would run with no confirmation at all."""
    with pytest.raises(ValueError, match="no confirmation rule"):
        requirement_for("catastrophic")  # type: ignore[arg-type]  # not a member of the enum


def test_consequential_requires_explicit_confirmation() -> None:
    assert requirement_for(RiskTier.consequential) is ConfirmationRequirement.explicit_confirm
    assert requirement_for(RiskTier.prohibited) is ConfirmationRequirement.approver_role


def test_reading_and_reversing_need_no_confirmation() -> None:
    assert requirement_for(RiskTier.info) is ConfirmationRequirement.none
    assert requirement_for(RiskTier.reversible) is ConfirmationRequirement.none


def test_every_tier_has_a_requirement() -> None:
    assert set(REQUIREMENTS) == set(RiskTier)
    assert len(REQUIREMENTS) == 4
    for tier in RiskTier:
        assert requirement_for(tier) in set(ConfirmationRequirement)


def test_tier_ordering_is_monotonic() -> None:
    severities = [tier.severity for tier in RiskTier]
    assert severities == [0, 1, 2, 3]
    assert (
        RiskTier.info.severity
        < RiskTier.reversible.severity
        < RiskTier.consequential.severity
        < RiskTier.prohibited.severity
    )
