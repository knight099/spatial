"""Whether this station may drive the machine in front of it.

Commissioning is a *state*, and it has exactly two values. A third — `pending`,
`partial`, `provisional` — is the defect this module exists to avoid: any value
that is not `commissioned` gets treated as good enough by somebody eventually,
and driving a mouse is not a place to find that out.

Seven checks reach `commissioned`, and each one is recorded by whatever
established it — with the strength of the evidence in the member's own name. The
capture source records that it grabbed a frame, the pointer adapter that it
loaded, the mapping that it *measured* itself, the emergency stop that it engaged
and was obeyed, and the gateway that a principal exists. `display_configured` is
the one that rests on somebody's typing rather than on an observation, and is
named for it. Nothing here can assert a check on a promise, which is why there is
no `commission`, `force` or `override` method.

`permits` refuses by **skill name** rather than by capability, on the
`SafeMode.permits` precedent: the driving skills and `computer.revoke` require
the identical capability at different tiers, and stopping must never wait on
commissioning.
"""

from __future__ import annotations

from enum import StrEnum

NOT_COMMISSIONED = (
    "This station is not commissioned to drive the machine on the desk. "
    "Outstanding checks are published by GET /api/computer/state."
)

#: The one skill a station may reach before it is commissioned. Withdrawing
#: authority is not an exercise of it.
ALWAYS_PERMITTED = frozenset({"computer.revoke"})


class CommissioningCheck(StrEnum):
    """What somebody, or something, actually proved."""

    hardware_present = "hardware_present"
    #: Named for what really happens: two settings ints reached `ConfiguredDisplays` and it
    #: answered with a target. Nothing enumerated a display and nothing measured one, so this
    #: is not called `display_detected` — `core/fusion/display.py` keeps `configured_displays` apart
    #: from `measured_pose` for the same reason, and a check named for a detection that never
    #: ran is one of seven gates reading as stronger evidence than it is.
    display_configured = "display_configured"
    screen_capture_verified = "screen_capture_verified"
    pointer_adapter_verified = "pointer_adapter_verified"
    coordinate_mapping_verified = "coordinate_mapping_verified"
    revocation_verified = "revocation_verified"
    operator_identity_configured = "operator_identity_configured"


class CommissioningState(StrEnum):
    """Two values, deliberately."""

    not_commissioned = "not_commissioned"
    commissioned = "commissioned"


class CommissioningRecord:
    """Which checks this station has passed, and when.

    Mutable and per-station, so it lives on `ServerContext` through
    `ComputerRuntime` rather than at module scope.
    """

    def __init__(self) -> None:
        self._at_s: dict[CommissioningCheck, float] = {}

    def record(self, check: CommissioningCheck, at_s: float) -> None:
        """Note that `check` was proved at `at_s`. The first moment wins: a
        re-verification does not make a station newer than its weakest check."""
        self._at_s.setdefault(check, at_s)

    def recorded_at(self, check: CommissioningCheck) -> float | None:
        return self._at_s.get(check)

    @property
    def missing(self) -> tuple[CommissioningCheck, ...]:
        return tuple(check for check in CommissioningCheck if check not in self._at_s)

    @property
    def state(self) -> CommissioningState:
        if self.missing:
            return CommissioningState.not_commissioned
        return CommissioningState.commissioned

    def permits(self, skill_name: str) -> str | None:
        """`None` when this skill may run, else the reason it may not."""
        if skill_name in ALWAYS_PERMITTED:
            return None
        if self.state is CommissioningState.commissioned:
            return None
        return NOT_COMMISSIONED
