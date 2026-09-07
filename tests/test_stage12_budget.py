"""Stage 12 Task 3 — the interruption budget bites, and every silence is counted.

The trap the plan names for this task: **a rate-limit test that never exceeds the limit asserts
nothing.** Deleting the limiter keeps it green. So every test here offers *more* than is allowed
and asserts both halves of the split — the exact number permitted, the exact number suppressed,
and that the two sum to what was offered. A permitted count of zero is impossible in every one of
them, which is the other half of the same rule: a budget that refused everything would satisfy a
test that only counted refusals.
"""

from __future__ import annotations

import pytest

from core.config import Settings
from core.do.risk import RiskTier
from core.proactive.budget import (
    RATE_WINDOW_S,
    InterruptionBudget,
    Permission,
    SilenceNotImplemented,
    SuppressionReason,
)
from core.proactive.models import (
    NOT_NOW_COOL_OFF_S,
    Decline,
    DeclineReason,
    Suggestion,
    SuggestionBasis,
    suggestion_id,
)
from core.telemetry.pilot import UNATTRIBUTED, PilotEvent, PilotEventKind


def suggestion(detail: str, *, at_s: float = 0.0) -> Suggestion:
    return Suggestion(
        id=suggestion_id(SuggestionBasis.timeline_event, detail),
        basis=SuggestionBasis.timeline_event,
        basis_detail=detail,
        made_at_s=at_s,
    )


def budget(*, max_per_minute: int = 3, min_gap_s: float = 0.0) -> InterruptionBudget:
    return InterruptionBudget(max_per_minute=max_per_minute, min_gap_s=min_gap_s)


def test_the_rate_limit_bites() -> None:
    """Six offers against a limit of three: exactly three through, exactly three refused."""
    limit = 3
    offered = 6
    quota = budget(max_per_minute=limit)
    answers = [
        quota.permits(suggestion(f"event-{index}"), now_s=1.0 + index)
        for index in range(offered)
    ]
    permitted = [answer for answer in answers if answer.permitted]
    refused = [answer for answer in answers if not answer.permitted]
    assert len(permitted) == limit
    assert len(refused) == offered - limit
    assert len(permitted) + len(refused) == offered
    assert {answer.refused_by for answer in refused} == {SuppressionReason.rate_limited}
    assert quota.permitted_total == limit
    assert quota.suppressed_total == offered - limit
    assert quota.suppressed_by_reason[SuppressionReason.rate_limited] == offered - limit

    # And the window really is a window: past sixty seconds the quota is available again, exactly
    # once more before the limit re-applies. Without this the test would also pass for a budget
    # that refused everything after the first three forever.
    later = quota.permits(suggestion("event-99"), now_s=1.0 + RATE_WINDOW_S + 1.0)
    assert later.permitted is True
    assert quota.permitted_total == limit + 1


def test_a_gap_is_enforced_between_two_permitted_suggestions() -> None:
    """Inside the gap, exactly one of two. Past it, the second. Both halves."""
    gap = 20.0
    quota = budget(max_per_minute=10, min_gap_s=gap)
    first = quota.permits(suggestion("event-1"), now_s=100.0)
    inside = quota.permits(suggestion("event-2"), now_s=100.0 + gap - 0.1)
    assert first.permitted is True
    assert inside.permitted is False
    assert inside.refused_by is SuppressionReason.rate_limited
    assert quota.permitted_total == 1
    assert quota.suppressed_total == 1

    outside = quota.permits(suggestion("event-2"), now_s=100.0 + gap + 0.1)
    assert outside.permitted is True
    assert quota.permitted_total == 2
    assert quota.suppressed_total == 1


def test_a_declined_suggestion_is_not_offered_again() -> None:
    """`not_now` cools off. `not_relevant` and `never_again` do not, over a long horizon."""
    quota = budget(max_per_minute=100)
    idea = suggestion("event-1")
    assert quota.permits(idea, now_s=10.0).permitted is True

    quota.decline(Decline(suggestion_id=idea.id, reason=DeclineReason.not_now, at_s=11.0))
    inside = quota.permits(idea, now_s=11.0 + NOT_NOW_COOL_OFF_S - 1.0)
    assert inside.refused_by is SuppressionReason.already_declined
    # A decline about this idea does not silence a different one — asserted before the clock moves
    # past the cool-off, because `now_s` only ever goes forwards.
    other = quota.permits(suggestion("event-2"), now_s=11.0 + NOT_NOW_COOL_OFF_S - 0.5)
    assert other.permitted is True
    # Past the cool-off it is offerable again — the half that stops `not_now` being permanent.
    past = quota.permits(idea, now_s=11.0 + NOT_NOW_COOL_OFF_S + 1.0)
    assert past.permitted is True

    for permanent in (DeclineReason.not_relevant, DeclineReason.never_again):
        forever = budget(max_per_minute=100)
        target = suggestion("event-7")
        forever.decline(Decline(suggestion_id=target.id, reason=permanent, at_s=1.0))
        # A long horizon, asserted by value: an hour, a shift, and a week.
        for now_s in (1.0 + NOT_NOW_COOL_OFF_S + 1.0, 3600.0, 28_800.0, 604_800.0):
            answer = forever.permits(target, now_s=now_s)
            assert answer.refused_by is SuppressionReason.declined_permanently, now_s
        assert forever.permitted_total == 0
        assert forever.suppressed_total == 4
        # Control on the same budget: a different idea still gets through, so the four zeroes above
        # are about this suggestion and not about a budget that had stopped answering.
        assert forever.permits(suggestion("event-8"), now_s=604_800.0).permitted is True
        assert forever.permitted_total == 1

    # A `not_now` arriving after a `never_again` does not soften it.
    stubborn = budget(max_per_minute=100)
    target = suggestion("event-9")
    stubborn.decline(Decline(suggestion_id=target.id, reason=DeclineReason.never_again, at_s=1.0))
    stubborn.decline(Decline(suggestion_id=target.id, reason=DeclineReason.not_now, at_s=2.0))
    assert (
        stubborn.permits(target, now_s=2.0 + NOT_NOW_COOL_OFF_S + 1.0).refused_by
        is SuppressionReason.declined_permanently
    )
    assert stubborn.declined_ids == {target.id: DeclineReason.never_again}


def test_the_desk_is_silent_while_a_consequential_action_is_held() -> None:
    """Zero across several offers while held; exactly one on settle. The trap-free shape."""
    quota = budget(max_per_minute=100)
    quota.note_hold(tier=RiskTier.consequential)
    answers = [
        quota.permits(suggestion(f"event-{index}"), now_s=10.0 + index) for index in range(5)
    ]
    assert [answer.permitted for answer in answers] == [False] * 5
    assert {answer.refused_by for answer in answers} == {
        SuppressionReason.consequential_in_flight
    }
    assert quota.permitted_total == 0
    assert quota.suppressed_by_reason[SuppressionReason.consequential_in_flight] == 5
    assert quota.silent_because(now_s=15.0) is SuppressionReason.consequential_in_flight

    # On settle, exactly one — the control that makes the five zeroes a measurement.
    quota.note_hold(tier=None)
    assert quota.silent_because(now_s=20.0) is None
    settled = quota.permits(suggestion("event-0"), now_s=20.0)
    assert settled.permitted is True
    assert quota.permitted_total == 1

    # A held `info` skill is not a confirmation, and does not spend the silence rule.
    quota.note_hold(tier=RiskTier.info)
    assert quota.permits(suggestion("event-50"), now_s=21.0).permitted is True
    assert quota.permitted_total == 2
    # A held `reversible` one is still something a person is looking at.
    quota.note_hold(tier=RiskTier.reversible)
    assert (
        quota.permits(suggestion("event-51"), now_s=22.0).refused_by
        is SuppressionReason.consequential_in_flight
    )


def test_a_muted_operator_outranks_every_other_rule() -> None:
    """Most durable reason first, so the route says something structural."""
    quota = budget(max_per_minute=0)
    idea = suggestion("event-1")
    quota.decline(Decline(suggestion_id=idea.id, reason=DeclineReason.never_again, at_s=1.0))
    quota.note_hold(tier=RiskTier.consequential)
    quota.mute()
    assert quota.muted is True
    assert quota.permits(idea, now_s=2.0).refused_by is SuppressionReason.operator_muted
    assert quota.silent_because(now_s=2.0) is SuppressionReason.operator_muted

    # Unmuting reveals the next rule down rather than letting anything through, which is what
    # makes the ordering assertion about ordering rather than about muting.
    quota.unmute()
    assert quota.permits(idea, now_s=3.0).refused_by is SuppressionReason.consequential_in_flight
    quota.note_hold(tier=None)
    assert quota.permits(idea, now_s=4.0).refused_by is SuppressionReason.declined_permanently
    assert quota.permits(suggestion("event-2"), now_s=5.0).refused_by is (
        SuppressionReason.rate_limited
    )
    assert quota.permitted_total == 0
    assert quota.suppressed_by_reason == {
        SuppressionReason.operator_muted: 1,
        SuppressionReason.consequential_in_flight: 1,
        SuppressionReason.declined_permanently: 1,
        SuppressionReason.already_declined: 0,
        SuppressionReason.rate_limited: 1,
    }


def test_every_suppression_is_counted_and_published() -> None:
    """The per-reason counters sum to the suppressions, exactly, with none double-counted."""
    quota = budget(max_per_minute=1, min_gap_s=0.0)
    declined = suggestion("event-1")
    quota.decline(Decline(suggestion_id=declined.id, reason=DeclineReason.not_now, at_s=0.0))

    answers: list[Permission] = [
        quota.permits(declined, now_s=1.0),
        quota.permits(suggestion("event-2"), now_s=2.0),
        quota.permits(suggestion("event-3"), now_s=3.0),
        quota.permits(suggestion("event-4"), now_s=4.0),
    ]
    permitted = sum(1 for answer in answers if answer.permitted)
    assert permitted == 1
    assert quota.permitted_total == 1
    assert quota.suppressed_total == 3
    assert sum(quota.suppressed_by_reason.values()) == quota.suppressed_total
    assert quota.suppressed_by_reason[SuppressionReason.already_declined] == 1
    assert quota.suppressed_by_reason[SuppressionReason.rate_limited] == 2
    assert quota.suppressed_by_reason[SuppressionReason.operator_muted] == 0
    assert permitted + quota.suppressed_total == len(answers)
    # Every rule has a key from the start, so a route reading the mapping cannot mistake an absent
    # key for a zero it did not measure.
    assert set(quota.suppressed_by_reason) == set(SuppressionReason)
    assert len(SuppressionReason) == 5

    # A read does not change the counts.
    quota.silent_because(now_s=5.0)
    assert quota.permitted_total == 1
    assert quota.suppressed_total == 3


def test_the_false_branch_of_the_silence_rule_is_not_implemented() -> None:
    """A station that wants to be interrupted mid-confirmation has to ask, not find a switch."""
    with pytest.raises(SilenceNotImplemented):
        InterruptionBudget(
            max_per_minute=2, min_gap_s=1.0, silence_during_consequential=False
        )
    # Paired positive: the same call with the rule on builds, so the refusal is about the flag.
    assert (
        InterruptionBudget(
            max_per_minute=2, min_gap_s=1.0, silence_during_consequential=True
        ).permitted_total
        == 0
    )
    with pytest.raises(ValueError, match="negative"):
        InterruptionBudget(max_per_minute=-1, min_gap_s=1.0)
    with pytest.raises(ValueError, match="negative"):
        InterruptionBudget(max_per_minute=1, min_gap_s=-1.0)


def test_the_settings_defaults_are_conservative_and_bounded() -> None:
    """By value: §21 item 5 is unmeasured, so these are instruments and are stated as such."""
    fresh = Settings()
    assert fresh.proactive_enabled is False
    assert fresh.proactive_max_per_minute == 2
    assert fresh.proactive_min_gap_s == 20.0
    assert fresh.proactive_silence_during_consequential is True
    # Bounded both sides in the field definitions, so a station cannot configure a torrent.
    assert Settings(proactive_max_per_minute=30).proactive_max_per_minute == 30
    with pytest.raises(ValueError, match="less than or equal to 30"):
        Settings(proactive_max_per_minute=31)
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        Settings(proactive_min_gap_s=-1.0)


def test_the_pilot_kinds_added_no_field() -> None:
    """Four new kinds, eleven fields — still. A telemetry file cannot hold an utterance."""
    assert len(PilotEvent.model_fields) == 11
    for kind in ("suggestion_made", "suggestion_accepted", "suggestion_declined",
                 "suggestion_suppressed"):
        assert kind in {member.value for member in PilotEventKind}
    assert len(PilotEventKind) == 21

    # And the basis and the refusing rule fit the existing `detail` field, as enumerated values
    # and an id — no field was needed, which is the rule working rather than a gap.
    event = PilotEvent(
        kind=PilotEventKind.suggestion_suppressed,
        station_id="bench-1",
        operator_pseudonym=UNATTRIBUTED,
        at_s=12.0,
        detail={
            "basis": SuggestionBasis.timeline_event.value,
            "basis_detail": "event-7",
            "refused_by": SuppressionReason.rate_limited.value,
        },
    )
    assert event.detail["refused_by"] == "rate_limited"
    assert set(PilotEvent.model_fields) == {
        "kind",
        "station_id",
        "operator_pseudonym",
        "at_s",
        "step_id",
        "outcome",
        "uncertain_reason",
        "defect_severity",
        "defect_disposition",
        "duration_ms",
        "detail",
    }
    # There is nowhere to put the suggestion's text, and that is asserted rather than assumed.
    with pytest.raises(ValueError, match="extra"):
        PilotEvent(
            kind=PilotEventKind.suggestion_made,
            station_id="bench-1",
            operator_pseudonym=UNATTRIBUTED,
            at_s=12.0,
            text="you left the shim off",  # type: ignore[call-arg]  # asserting extra="forbid"
        )
