"""Stopping the desk from driving the machine, and staying stopped.

There is no way back in this module, and that is the whole design. A restart is
how a station is driven again, because a restart is an act somebody at the bench
performs deliberately — an `arm()` method is one a model could request.

`computer.revoke` is already `RiskTier.info` with no reverser, so it never enters
`DoGateway.undo`'s journal: "drive this machine again" must not be an undo. This
module adds the state that makes the refusal outlive the call.
"""

from __future__ import annotations

from enum import StrEnum

from core.computer.commissioning import ALWAYS_PERMITTED
from core.computer.serialize import ActionLock

REVOKED_MESSAGE = (
    "REFUSE: REVOKED — host control was withdrawn on this station. Restart the "
    "station to drive the machine again."
)


class StopSource(StrEnum):
    """Who stopped it. Three, because they are three different events to read."""

    #: Somebody said so at the desk, through the listen pipeline's `ControlSink`.
    spoken = "spoken"
    #: Somebody pressed it in the dashboard.
    operator_panel = "operator_panel"
    #: A `computer.revoke` request came through the gateway.
    skill = "skill"


class EmergencyStop:
    """Whether this station may still drive the machine on the desk."""

    def __init__(self, lock: ActionLock | None = None) -> None:
        self._lock = lock
        self._engaged = False
        self._at_s: float | None = None
        self._by: StopSource | None = None
        self.engagements = 0

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def engaged_at_s(self) -> float | None:
        return self._at_s

    @property
    def engaged_by(self) -> StopSource | None:
        return self._by

    def engage(self, at_s: float, source: StopSource) -> None:
        """Stop. Idempotent in effect, counted in fact.

        The *first* moment and source are kept: the number worth reading is when
        this station stopped, not when somebody last pressed a stopped button.
        """
        self.engagements += 1
        if not self._engaged:
            self._engaged = True
            self._at_s = at_s
            self._by = source
        if self._lock is not None:
            # Whatever was in flight is not going to complete, and a station that
            # cannot drive must not also be holding its own lock.
            self._lock.clear()

    def permits(self, skill_name: str) -> str | None:
        # Withdrawing authority never needs authority. Stopping twice is permitted.
        if skill_name in ALWAYS_PERMITTED:
            return None
        return REVOKED_MESSAGE if self._engaged else None
