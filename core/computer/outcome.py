"""What happened after the desk drove the mouse.

Three outcomes, not two. "I sent the click and could not observe its consequence"
is not "the click failed", and the difference is not academic: a caller told
`failed` clicks again, and a click that already landed happening twice is the
damage this module exists to prevent.

The names are `worked` / `failed` / `unobserved` rather than `core/verify/`'s
`PASS` / `FAIL` / `UNCERTAIN` deliberately. Those three strings must not appear
in `core/computer/`: the Stage 11 gate is that no screen-derived thing reaches
verification, and a same-shaped enum in this package is how that erodes.

No waiting or clock reading here. OpenClaw pauses
(`AFTER_ACTION_SCREENSHOT_DELAY_MS`) before its follow-up screenshot; we do not,
which is exactly why an unchanged screen is `unobserved` and not `failed` — from
here, "nothing has happened yet" and "nothing will happen" are the same picture.

There is exactly one decision procedure, `_result`, and two readers over it. They
differ only in what they can see: `observe_after` compares two `ScreenSnapshot`s,
and `observe_version_moved` compares two version numbers, which is all a
`GatedPointer` holding an `ObservationSource` has. Only the second is wired today
— see its sibling's docstring for why the first stays unwired rather than being
approximated. Neither may be reimplemented by a caller: a handler that composed
its own `ActionResult` would be reporting an outcome it decided rather than one it
read.

Design adapted from OpenClaw (MIT); see `THIRD_PARTY_NOTICES.md`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from core.computer.models import ScreenSnapshot


class ActionOutcome(StrEnum):
    worked = "worked"
    failed = "failed"
    unobserved = "unobserved"


class UnobservedReason(StrEnum):
    """Why the desk cannot say what its own action did."""

    #: There was no describing observation on one side of the action.
    capture_failed = "capture_failed"
    #: The screen is identical. It may yet move; we did not wait.
    version_did_not_move = "version_did_not_move"
    #: Nobody said what to look for, so nothing observed can confirm anything.
    no_expectation = "no_expectation"


class Postcondition(StrEnum):
    """The deterministic reads this package will make. Three, and no model output.

    Every member is a comparison between two `ScreenSnapshot`s that the desk
    produced itself, on the `core.agent.postconditions` principle: a claim is
    closed by a read, never by a summary.
    """

    screen_version_moved = "screen_version_moved"
    content_hash_changed = "content_hash_changed"
    window_count_changed = "window_count_changed"


class ActionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: ActionOutcome
    #: Whether the input reached the host at all. `True` with an `unobserved`
    #: outcome is the case the module exists for.
    injected: bool
    reason: UnobservedReason | None = None
    postcondition: Postcondition | None = None

    @model_validator(mode="after")
    def _reason_matches_outcome(self) -> ActionResult:
        unobserved = self.outcome is ActionOutcome.unobserved
        if unobserved and self.reason is None:
            raise ValueError("an unobserved outcome must carry a reason")
        if not unobserved and self.reason is not None:
            raise ValueError("only an unobserved outcome carries a reason")
        return self


class OutcomeSink(Protocol):
    """Whoever counts what the desk's own actions did.

    A Protocol in this package's own vocabulary, on the `PhraseSink` /
    `SafeModeSink` precedent: `ComputerRuntime` satisfies it structurally, so
    nothing in `core/computer/` learns that a `ServerContext` exists.
    """

    def record_action(self, result: ActionResult) -> None: ...


def _result(
    *, injected: bool, observed: bool, expectation: Postcondition | None, holds: bool
) -> ActionResult:
    """The one place any of the three outcomes is decided.

    Both readers below funnel through here so that "the input never landed" always
    outranks "we could not see", and so that a second reader cannot answer the same
    four questions in a different order.
    """
    if not injected:
        # Nothing reached the host. The one outcome we can state plainly.
        return ActionResult(outcome=ActionOutcome.failed, injected=False)
    if not observed:
        return ActionResult(
            outcome=ActionOutcome.unobserved,
            injected=True,
            reason=UnobservedReason.capture_failed,
        )
    if expectation is None:
        return ActionResult(
            outcome=ActionOutcome.unobserved,
            injected=True,
            reason=UnobservedReason.no_expectation,
        )
    if holds:
        return ActionResult(
            outcome=ActionOutcome.worked, injected=True, postcondition=expectation
        )
    return ActionResult(
        outcome=ActionOutcome.unobserved,
        injected=True,
        reason=UnobservedReason.version_did_not_move,
        postcondition=expectation,
    )


def _holds(
    before: ScreenSnapshot, after: ScreenSnapshot, expectation: Postcondition
) -> bool:
    if expectation is Postcondition.screen_version_moved:
        return before.version != after.version
    if expectation is Postcondition.content_hash_changed:
        return before.content_hash != after.content_hash
    return len(before.windows) != len(after.windows)


def observe_after(
    before: ScreenSnapshot | None,
    after: ScreenSnapshot | None,
    expectation: Postcondition | None,
    *,
    injected: bool,
) -> ActionResult:
    """What the desk may honestly say about the action it just took.

    **Nothing on a running desk calls this yet**, and the absence is the point:
    a `GatedPointer` holds an `ObservationSource`, not a `ScreenModel`, so the
    wired reader is `observe_version_moved`. This one is the only reader that can
    evaluate `content_hash_changed` or `window_count_changed`, and it stays
    unwired rather than being approximated from a version number — a window count
    inferred from a version would be a confident wrong answer. Wiring it means
    giving whoever drives the mouse two real snapshots.
    """
    if before is None or after is None or not before.describing or not after.describing:
        return _result(
            injected=injected, observed=False, expectation=expectation, holds=False
        )
    return _result(
        injected=injected,
        observed=True,
        expectation=expectation,
        holds=expectation is not None and _holds(before, after, expectation),
    )


def observe_version_moved(
    before: int | None,
    after: int | None,
    expectation: Postcondition | None,
    *,
    injected: bool,
) -> ActionResult:
    """The same three outcomes, read from two `ObservationSource` versions.

    A `GatedPointer` holds an `ObservationSource` and not a `ScreenModel`: it can
    ask what version the screen is at and cannot take a picture. Two version
    numbers answer exactly one of the three postconditions, so passing either of
    the other two is a programming error rather than an outcome — reporting a
    window count from a version would be a confident wrong answer, which is the
    whole thing this module exists to refuse. A caller with no observation source
    at all passes `None` on all three, and gets `capture_failed`.
    """
    if (
        expectation is not None
        and expectation is not Postcondition.screen_version_moved
    ):
        raise ValueError("two version numbers can only say whether the version moved")
    if before is None or after is None:
        return _result(
            injected=injected, observed=False, expectation=expectation, holds=False
        )
    return _result(
        injected=injected,
        observed=True,
        expectation=expectation,
        holds=before != after,
    )


def outcome_data(result: ActionResult) -> dict[str, object]:
    """The outcome as a `SkillResult.data` fragment, for the handlers that drive.

    `unobserved_reason` is absent rather than `None` when there is nothing to say:
    a reason on a `worked` action would be a reason for nothing, and the validator
    on `ActionResult` already refuses to hold one.
    """
    data: dict[str, object] = {
        "outcome": result.outcome.value,
        "injected": result.injected,
    }
    if result.reason is not None:
        data["unobserved_reason"] = result.reason.value
    return data


__all__ = [
    "ActionOutcome",
    "ActionResult",
    "OutcomeSink",
    "Postcondition",
    "UnobservedReason",
    "observe_after",
    "observe_version_moved",
    "outcome_data",
]
