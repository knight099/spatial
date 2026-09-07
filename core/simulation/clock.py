"""A deterministic time source.

Simulation results must be reproducible run to run, so nothing here reads a wall
clock. This is not a substitute for `surface_hub.now_ms()`, which must be real wall
clock because the browser compares it against `Date.now()`.
"""

from __future__ import annotations


class SimClock:
    def __init__(self, start_ms: float = 0.0) -> None:
        self._now_ms = start_ms

    def now_ms(self) -> float:
        return self._now_ms

    def advance(self, ms: float) -> None:
        if ms < 0.0:
            raise ValueError("clock cannot move backwards")
        self._now_ms += ms
