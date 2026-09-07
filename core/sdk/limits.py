"""What an app is allowed to cost, and the one meter that measures it.

Every number here bounds something an app can spend on the desk's behalf: a frame of wall clock,
a megabyte of memory, a message, a gateway call. They are in their own module rather than on the
host because the host is a supervisor and this is a policy — a customer with a slower bench raises
`call_timeout_s` without touching the code that enforces it.

The one that matters most is `call_timeout_s`, and it is small on purpose. The desk redraws at
33 ms and a third-party program is not allowed to be in that path: an app that has not answered
within half a frame is *dropped for the frame*, and the previous frame stays on the desk. There is
no version of this where the host waits, because waiting is how somebody else's `while True`
becomes the desk's own latency budget.

`RateLimiter` takes its clock as an argument for the reason everything in `core/do/` does: a limiter
that read the clock itself could not be tested at a rate, only at a wall-clock speed.
"""

from __future__ import annotations

from collections import deque
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AppStatus(StrEnum):
    """Where an app is. Five states, and `throttled` is deliberately not `failed`.

    An app that flooded or missed a frame is still an app: it keeps its panel and its elements and
    is given the next frame. `failed` is reached only by running out of consecutive chances, and it
    is terminal — nothing here moves an app back out of it, because "it recovered on its own" is
    indistinguishable from "it is broken intermittently" and the second is worse on a bench.
    """

    starting = "starting"
    running = "running"
    throttled = "throttled"
    stopped = "stopped"
    failed = "failed"


class AppLimits(BaseModel):
    """The whole cost ceiling for one app. Frozen, so nothing raises its own limits.

    Bounded from both sides on every field: a zero timeout would refuse every app before it spoke,
    and an hour-long one would hang the desk, so neither is expressible.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: How long the host will wait for an app inside one frame. Half a 33 ms frame, rounded up.
    call_timeout_s: float = Field(default=0.5, gt=0.0, le=2.0)
    #: How long an app has to say `ready`. Generous: a cold Python interpreter is slow.
    start_timeout_s: float = Field(default=5.0, gt=0.0, le=30.0)
    #: Resident memory, in megabytes. Enforced by the process adapter, not by this package.
    max_rss_mb: int = Field(default=192, gt=0, le=4096)
    max_messages_per_s: float = Field(default=60.0, gt=0.0, le=10_000.0)
    max_skill_calls_per_minute: int = Field(default=30, gt=0, le=6_000)
    #: How many frames in a row an app may fail to answer before it is stopped.
    max_consecutive_failures: int = Field(default=3, gt=0, le=100)


class RateLimiter:
    """A sliding window over an injected clock. Counts what it dropped, so a refusal is reportable.

    `dropped` exists because a limiter that silently discarded would make a flooding app and a
    quiet one look identical in a log, and the difference is the whole reason to have one.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        if limit <= 0.0 or window_s <= 0.0:
            raise ValueError("a rate limit needs a positive allowance over a positive window")
        self._limit = limit
        self._window_s = window_s
        self._seen: deque[float] = deque()
        self._dropped = 0

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def window_s(self) -> float:
        return self._window_s

    def allow(self, now_s: float) -> bool:
        """Whether one more event fits in the window ending at `now_s`."""
        while self._seen and self._seen[0] <= now_s - self._window_s:
            self._seen.popleft()
        if len(self._seen) >= self._limit:
            self._dropped += 1
            return False
        self._seen.append(now_s)
        return True


__all__ = ["AppLimits", "AppStatus", "RateLimiter"]
