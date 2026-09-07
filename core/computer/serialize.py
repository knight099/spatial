"""One consequential host action at a time.

`DoGateway.execute` is synchronous today, so two skill calls cannot interleave on
this tree — which is exactly why this is worth writing down now rather than after
the first adapter. An `async` host adapter awaited inside a handler removes that
guarantee without changing a line of the gateway, and a click racing a drag
splits a mouse-down from its mouse-up.

The lock is per station and keyed by session, because a desk has one mouse: two
armed sessions serialise against each other, not beside each other.
"""

from __future__ import annotations

ACTION_IN_FLIGHT = (
    "REFUSE: ACTION_IN_FLIGHT — another host action is still running on this "
    "station. One consequential action at a time."
)


class ActionLock:
    """Who is driving the pointer, and since when.

    Mutable and per station, so it lives on a runtime rather than at module scope.
    """

    def __init__(self, timeout_s: float) -> None:
        self._timeout_s = timeout_s
        self._holder: str | None = None
        self._since_s: float | None = None
        self.expiries = 0
        self.refusals = 0

    @property
    def holder(self) -> str | None:
        return self._holder

    def begin(self, session_id: str, now_s: float) -> str | None:
        """`None` when this session may drive, else the reason it may not.

        A held lock older than `timeout_s` is taken, and the theft is counted: an
        adapter that hung is a fault, and a station that recovers from it silently
        reads as a station with no fault.
        """
        if self._holder is not None and self._since_s is not None:
            if now_s - self._since_s <= self._timeout_s:
                self.refusals += 1
                return ACTION_IN_FLIGHT
            self.expiries += 1
        self._holder = session_id
        self._since_s = now_s
        return None

    def end(self, session_id: str) -> None:
        """Release, if this session is the one holding it."""
        if self._holder == session_id:
            self._holder = None
            self._since_s = None

    def clear(self) -> None:
        """Drop a held lock outright. Task 7's emergency stop, and nothing else."""
        self._holder = None
        self._since_s = None
