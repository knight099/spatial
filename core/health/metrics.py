from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic


@dataclass(frozen=True)
class LatencyBudget:
    capture_ms: float = 10
    perception_ms: float = 50
    tracking_ms: float = 20
    world_update_ms: float = 10
    interaction_ms: float = 20
    projection_update_ms: float = 30
    end_to_end_ms: float = 100


@dataclass(frozen=True)
class StageMetric:
    stage: str
    duration_ms: float
    within_budget: bool


@dataclass
class MetricsRecorder:
    budget: LatencyBudget = field(default_factory=LatencyBudget)
    metrics: list[StageMetric] = field(default_factory=list)

    def record(self, stage: str, duration_ms: float) -> StageMetric:
        limit = getattr(self.budget, f"{stage}_ms", None)
        metric = StageMetric(stage, duration_ms, limit is None or duration_ms <= limit)
        self.metrics.append(metric)
        return metric

    def measure(self, stage: str) -> Callable[[], StageMetric]:
        start = monotonic()

        def finish() -> StageMetric:
            return self.record(stage, (monotonic() - start) * 1000)

        return finish
