"""Latency measurement primitives.

Stage 0 of the spatial design is judged entirely by numbers, so measurement is a
first-class module rather than test scaffolding: the same recorders feed CI
assertions and the runtime diagnostics panel.
"""

from __future__ import annotations

import time
from types import TracebackType
from typing import Self

from pydantic import BaseModel


class LatencyRecorder:
    """Collects millisecond samples per named pipeline stage."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = {}

    def record(self, name: str, ms: float) -> None:
        self._samples.setdefault(name, []).append(ms)

    def samples(self, name: str) -> list[float]:
        return list(self._samples.get(name, ()))

    def worst(self, name: str) -> float:
        series = self._require(name)
        return max(series)

    def percentile(self, name: str, p: float) -> float:
        series = sorted(self._require(name))
        if not 0.0 <= p <= 100.0:
            raise ValueError(f"percentile out of range: {p}")
        index = round((p / 100.0) * (len(series) - 1))
        return series[index]

    def reset(self) -> None:
        self._samples.clear()

    def _require(self, name: str) -> list[float]:
        series = self._samples.get(name)
        if not series:
            raise ValueError(f"no samples recorded for {name!r}")
        return series


class StageTimer:
    """Context manager timing one pipeline stage."""

    def __init__(self, name: str, recorder: LatencyRecorder | None = None) -> None:
        self.name = name
        self._recorder = recorder
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        if self._recorder is not None:
            self._recorder.record(self.name, self.elapsed_ms)


class BudgetResult(BaseModel):
    name: str
    limit_ms: float
    measured_ms: float
    samples: int
    ok: bool


class LatencyBudget:
    """One row of the spec §3.4 table."""

    def __init__(self, name: str, limit_ms: float, percentile: float = 95.0) -> None:
        self.name = name
        self.limit_ms = limit_ms
        self.percentile = percentile

    def check(self, recorder: LatencyRecorder) -> BudgetResult:
        series = recorder.samples(self.name)
        if not series:
            # An unmeasured budget must fail. Silently passing is how the
            # current JPEG transport missed its budget by 4-6x unnoticed.
            return BudgetResult(
                name=self.name,
                limit_ms=self.limit_ms,
                measured_ms=float("inf"),
                samples=0,
                ok=False,
            )
        measured = recorder.percentile(self.name, self.percentile)
        return BudgetResult(
            name=self.name,
            limit_ms=self.limit_ms,
            measured_ms=measured,
            samples=len(series),
            ok=measured < self.limit_ms,
        )


STAGE0_BUDGETS: tuple[LatencyBudget, ...] = (
    LatencyBudget("scene_diff", 10.0),
    LatencyBudget("ws_transport", 10.0),
    LatencyBudget("browser_update", 10.0),
    LatencyBudget("projector_update", 30.0),
    LatencyBudget("end_to_end", 100.0),
    LatencyBudget("full_snapshot", 500.0),
    LatencyBudget("reconnect_resync", 1000.0),
)
