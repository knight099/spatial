"""What the desk may say, and how often. The only genuinely new mechanism in this stage.

Every other package in this repository is judged on how often it is right. This one is not. An
assistant that is right nine times out of ten and speaks every eight seconds is worse than
silence, because after the third interruption the person at the bench stops reading and starts
dismissing — and the tenth suggestion, the one that was going to matter, gets dismissed with the
others. So the metric here is the **acceptance rate**, and the budget exists to protect it.

Five rules, and a refusal always names *which* one refused:

* `operator_muted` — somebody asked for quiet. Nothing gets past this, ever.
* `consequential_in_flight` — an action is held or running that a person is about to confirm. A
  prompt arriving mid-confirmation is how an operator confirms the wrong thing. The `False`
  branch of this rule is **not implemented**: `InterruptionBudget` refuses to be constructed with
  it off, so `proactive_silence_during_consequential` is a setting a station has to ask about
  rather than a switch it can find.
* `declined_permanently` — `not_relevant` or `never_again`. This idea about this thing is done
  for the session.
* `already_declined` — a `not_now`, still inside its cool-off.
* `rate_limited` — the count in the last minute, or the gap since the last thing said.

They are checked in that order, most durable first, so a reader who sees `operator_muted` on the
route learns something structural rather than the incidental fact that twenty seconds have not
passed. Every refusal is **counted, per rule**, and `suppressed_by_reason` is published — because
an absence of suggestions is equally consistent with a working budget and with an observer that
never fired, and only a counter tells those apart.

`permits` is the accounting call, not a query: when it permits, it records the grant, which is
what makes the rate limit bite. Time arrives as `now_s`, like everywhere else in `core/`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from core.do.risk import RiskTier
from core.proactive.models import (
    NOT_NOW_COOL_OFF_S,
    Decline,
    DeclineReason,
    Suggestion,
)

#: The window the rate limit counts over. Sixty seconds, because `proactive_max_per_minute` says
#: per minute; stated once here rather than divided out at each call site.
RATE_WINDOW_S = 60.0


class SuppressionReason(StrEnum):
    """Which rule refused. Enumerated, so the route can count them without parsing prose."""

    operator_muted = "operator_muted"
    consequential_in_flight = "consequential_in_flight"
    declined_permanently = "declined_permanently"
    already_declined = "already_declined"
    rate_limited = "rate_limited"


class SilenceNotImplemented(NotImplementedError):
    """Somebody asked for the desk to keep talking during a confirmation."""


class Permission(BaseModel):
    """The budget's answer about one suggestion at one moment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suggestion_id: str
    #: `None` means the suggestion may be made. A reader never has to interpret a bare `True`.
    refused_by: SuppressionReason | None
    at_s: float

    @property
    def permitted(self) -> bool:
        return self.refused_by is None


class InterruptionBudget:
    """How much of somebody's attention the desk may spend.

    One per station, held by `ProactiveRuntime`. Instance state, never module state.
    """

    def __init__(
        self,
        *,
        max_per_minute: int,
        min_gap_s: float,
        silence_during_consequential: bool = True,
        not_now_cool_off_s: float = NOT_NOW_COOL_OFF_S,
    ) -> None:
        if not silence_during_consequential:
            raise SilenceNotImplemented(
                "proactive_silence_during_consequential=False is not implemented: a suggestion "
                "arriving while an action is held is how an operator confirms the wrong thing. "
                "A station that wants this asks, and the cost is measured first."
            )
        if max_per_minute < 0:
            raise ValueError("max_per_minute cannot be negative")
        if min_gap_s < 0.0:
            raise ValueError("min_gap_s cannot be negative")
        self._max_per_minute = max_per_minute
        self._min_gap_s = min_gap_s
        self._not_now_cool_off_s = not_now_cool_off_s
        self._grants: deque[float] = deque()
        self._declines: dict[str, Decline] = {}
        self._suppressed: dict[SuppressionReason, int] = {
            reason: 0 for reason in SuppressionReason
        }
        self._permitted = 0
        self._muted = False
        self._held_tier: RiskTier | None = None

    # --- what the desk is told about its own situation -------------------------------------

    def mute(self) -> None:
        """The operator asked for quiet. Nothing is offered until `unmute`."""
        self._muted = True

    def unmute(self) -> None:
        self._muted = False

    @property
    def muted(self) -> bool:
        return self._muted

    def note_hold(self, *, tier: RiskTier | None) -> None:
        """The tier of the action currently held or in flight, or `None` if there is none.

        The *tier* rather than the `HeldAction`, and read from the registry by the caller for the
        reason `RepairPolicy._mutating` reads it there: a held `info` skill is somebody looking at
        a list, and going silent for it would spend the silence rule on nothing.
        """
        self._held_tier = tier

    def decline(self, decline: Decline) -> None:
        """Record a person saying no.

        A later decline replaces an earlier one for the same suggestion, so `not_now` followed by
        `never_again` is permanent — and never the other way round, because a `not_now` cannot
        soften a `never_again` it arrives after.
        """
        existing = self._declines.get(decline.suggestion_id)
        if existing is not None and existing.permanent and not decline.permanent:
            return
        self._declines[decline.suggestion_id] = decline

    # --- the accounting call ----------------------------------------------------------------

    def permits(self, suggestion: Suggestion, *, now_s: float) -> Permission:
        """Whether this suggestion may be made now — and record the answer either way."""
        reason = self._refusal(suggestion, now_s=now_s)
        if reason is None:
            self._grants.append(now_s)
            self._permitted += 1
        else:
            self._suppressed[reason] += 1
        return Permission(suggestion_id=suggestion.id, refused_by=reason, at_s=now_s)

    def _refusal(self, suggestion: Suggestion, *, now_s: float) -> SuppressionReason | None:
        if self._muted:
            return SuppressionReason.operator_muted
        if self._held_tier is not None and self._held_tier is not RiskTier.info:
            return SuppressionReason.consequential_in_flight
        declined = self._declines.get(suggestion.id)
        if declined is not None:
            if declined.permanent:
                return SuppressionReason.declined_permanently
            if now_s - declined.at_s < self._not_now_cool_off_s:
                return SuppressionReason.already_declined
        self._expire(now_s=now_s)
        if len(self._grants) >= self._max_per_minute:
            return SuppressionReason.rate_limited
        if self._grants and now_s - self._grants[-1] < self._min_gap_s:
            return SuppressionReason.rate_limited
        return None

    def _expire(self, *, now_s: float) -> None:
        while self._grants and now_s - self._grants[0] >= RATE_WINDOW_S:
            self._grants.popleft()

    # --- what the route publishes -----------------------------------------------------------

    @property
    def permitted_total(self) -> int:
        """How many suggestions the budget let through. Published beside the suppressions."""
        return self._permitted

    @property
    def suppressed_total(self) -> int:
        return sum(self._suppressed.values())

    @property
    def suppressed_by_reason(self) -> Mapping[SuppressionReason, int]:
        """Per rule, so "the desk is quiet" says *why* rather than merely being true."""
        return dict(self._suppressed)

    @property
    def declined_ids(self) -> Mapping[str, DeclineReason]:
        """Which suggestions were declined, and how. Ids and enumerated reasons, no prose."""
        return {
            identifier: decline.reason for identifier, decline in sorted(self._declines.items())
        }

    def silent_because(self, *, now_s: float) -> SuppressionReason | None:
        """Why the desk would refuse *anything* right now, or `None` if it would not.

        A read, unlike `permits`: nothing is counted here, because a route asking why the desk is
        quiet must not itself change how quiet it is. Deliberately does not consider the two
        per-suggestion rules — those are answers about one idea, not about the desk.
        """
        if self._muted:
            return SuppressionReason.operator_muted
        if self._held_tier is not None and self._held_tier is not RiskTier.info:
            return SuppressionReason.consequential_in_flight
        self._expire(now_s=now_s)
        if len(self._grants) >= self._max_per_minute:
            return SuppressionReason.rate_limited
        if self._grants and now_s - self._grants[-1] < self._min_gap_s:
            return SuppressionReason.rate_limited
        return None


__all__ = [
    "RATE_WINDOW_S",
    "InterruptionBudget",
    "Permission",
    "SilenceNotImplemented",
    "SuppressionReason",
]
