"""Scripted fingertip trajectories.

Drives the real pipeline through the same shape as detector output, so latency and
interaction behaviour are testable without a camera. Positions are desk millimetres,
as everywhere else in this system. Jitter uses a seeded generator: simulation results
must be reproducible run to run.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from pydantic import BaseModel, ConfigDict

from core.simulation.clock import SimClock


class Fingertip(BaseModel):
    model_config = ConfigDict(frozen=True)

    x_mm: float
    y_mm: float
    t_ms: float


def _sample_count(duration_ms: float, hz: float) -> int:
    return max(1, round(duration_ms * hz / 1000.0))


def _origin_ms(clock: SimClock | None) -> float:
    return 0.0 if clock is None else clock.now_ms()


class SyntheticHandDriver:
    def __init__(self, path: Sequence[Fingertip]) -> None:
        self._path = tuple(path)

    def frames(self) -> Iterator[Fingertip]:
        return iter(self._path)

    @classmethod
    def line(
        cls,
        start: tuple[float, float],
        end: tuple[float, float],
        duration_ms: float,
        hz: float,
        clock: SimClock | None = None,
    ) -> SyntheticHandDriver:
        count = _sample_count(duration_ms, hz)
        origin_ms = _origin_ms(clock)
        path: list[Fingertip] = []
        for index in range(count):
            # Closed at both ends, so `hz` sets the sample count rather than an exact
            # interval: 30 samples over 1000 ms sit 34.5 ms apart, not 33.3. Nothing
            # in Stage 0 asserts the interval, and everything asserts the endpoints.
            fraction = 1.0 if count == 1 else index / (count - 1)
            path.append(
                Fingertip(
                    x_mm=start[0] + (end[0] - start[0]) * fraction,
                    y_mm=start[1] + (end[1] - start[1]) * fraction,
                    t_ms=origin_ms + duration_ms * fraction,
                )
            )
        return cls(path)

    @classmethod
    def dwell(
        cls,
        at: tuple[float, float],
        duration_ms: float,
        hz: float,
        jitter_mm: float = 0.0,
        seed: int = 20260901,
        clock: SimClock | None = None,
    ) -> SyntheticHandDriver:
        count = _sample_count(duration_ms, hz)
        origin_ms = _origin_ms(clock)
        rng = random.Random(seed)
        path: list[Fingertip] = []
        for index in range(count):
            fraction = 1.0 if count == 1 else index / (count - 1)
            path.append(
                Fingertip(
                    x_mm=at[0] + rng.uniform(-jitter_mm, jitter_mm),
                    y_mm=at[1] + rng.uniform(-jitter_mm, jitter_mm),
                    t_ms=origin_ms + duration_ms * fraction,
                )
            )
        return cls(path)

    @classmethod
    def withdraw(
        cls,
        at: tuple[float, float],
        hold_ms: float,
        retreat_to: tuple[float, float],
        retreat_ms: float,
        hz: float,
        clock: SimClock | None = None,
    ) -> SyntheticHandDriver:
        """Dwell partway, then leave. Exercises cancellation."""
        origin_ms = _origin_ms(clock)
        hold = cls.dwell(at=at, duration_ms=hold_ms, hz=hz, jitter_mm=1.0, clock=SimClock(origin_ms))
        retreat = cls.line(
            start=at,
            end=retreat_to,
            duration_ms=retreat_ms,
            hz=hz,
            clock=SimClock(origin_ms + hold_ms),
        )
        return cls((*hold.frames(), *retreat.frames()))

    @classmethod
    def edge_graze(
        cls,
        edge_x_mm: float,
        y_mm: float,
        wobble_mm: float,
        duration_ms: float,
        hz: float,
        clock: SimClock | None = None,
    ) -> SyntheticHandDriver:
        """Park exactly on a boundary. Exercises hover hysteresis."""
        count = _sample_count(duration_ms, hz)
        origin_ms = _origin_ms(clock)
        step = duration_ms / count
        path = [
            Fingertip(
                # Alternating sides of the edge every frame: the worst case for a
                # hit-test without hysteresis, which would enter and leave 30 times.
                x_mm=edge_x_mm + (wobble_mm if index % 2 else -wobble_mm),
                y_mm=y_mm,
                t_ms=origin_ms + step * index,
            )
            for index in range(count)
        ]
        return cls(path)
