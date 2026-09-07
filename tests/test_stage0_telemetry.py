import time

import pytest

from core.telemetry import (
    STAGE0_BUDGETS,
    LatencyBudget,
    LatencyRecorder,
    StageTimer,
)


def test_stage_timer_records_elapsed_into_recorder() -> None:
    recorder = LatencyRecorder()
    with StageTimer("scene_diff", recorder) as timer:
        time.sleep(0.005)
    assert timer.elapsed_ms >= 5.0
    assert len(recorder.samples("scene_diff")) == 1
    assert recorder.samples("scene_diff")[0] >= 5.0


def test_recorder_percentile_and_worst() -> None:
    recorder = LatencyRecorder()
    for value in (1.0, 2.0, 3.0, 4.0, 100.0):
        recorder.record("transport", value)
    assert recorder.worst("transport") == 100.0
    assert recorder.percentile("transport", 50.0) == pytest.approx(3.0)


def test_recorder_percentile_on_empty_series_raises() -> None:
    recorder = LatencyRecorder()
    with pytest.raises(ValueError, match="no samples"):
        recorder.percentile("missing", 95.0)


def test_budget_passes_when_within_limit() -> None:
    recorder = LatencyRecorder()
    for _ in range(20):
        recorder.record("scene_diff", 4.0)
    result = LatencyBudget("scene_diff", limit_ms=10.0).check(recorder)
    assert result.ok is True
    assert result.samples == 20
    assert result.measured_ms == pytest.approx(4.0)


def test_budget_fails_when_p95_exceeds_limit() -> None:
    recorder = LatencyRecorder()
    for _ in range(19):
        recorder.record("scene_diff", 4.0)
    for _ in range(6):
        recorder.record("scene_diff", 40.0)
    result = LatencyBudget("scene_diff", limit_ms=10.0).check(recorder)
    assert result.ok is False
    assert result.measured_ms > 10.0


def test_budget_with_no_samples_is_not_ok() -> None:
    """A budget nobody measured must fail, not silently pass."""
    result = LatencyBudget("scene_diff", limit_ms=10.0).check(LatencyRecorder())
    assert result.ok is False
    assert result.samples == 0


def test_budget_boundary_at_limit_fails() -> None:
    """A p95 exactly at the limit must fail (spec uses strict < notation)."""
    recorder = LatencyRecorder()
    # 20 samples: p95 is at index round(0.95 * 19) = round(18.05) = 18
    # So we need samples[18] to be exactly 10.0
    for _ in range(19):
        recorder.record("stage", 5.0)
    recorder.record("stage", 10.0)  # This becomes samples[19], the last one
    # After sorting: 19 × 5.0, then 1 × 10.0
    # p95 at index 18 = 5.0... wait, let me recalculate
    # With 20 samples, p95 index = round(0.95 * (20 - 1)) = round(18.05) = 18
    # So samples[18] needs to be 10.0
    # If sorted: [5.0, 5.0, ..., 5.0 (19 times), 10.0]
    # Index 18 would be the 19th element (0-indexed), which is 5.0
    # Index 19 would be 10.0
    # So I need more 10.0 values. Let me use a different approach.
    recorder2 = LatencyRecorder()
    for _ in range(19):
        recorder2.record("stage", 9.0)
    recorder2.record("stage", 10.0)
    # Sorted: [9.0] * 19 + [10.0]
    # p95 at index round(0.95 * 19) = round(18.05) = 18
    # samples[18] = 9.0... still not right

    # Let me think differently. With 20 samples:
    # p95 index = round(0.95 * (20-1)) = round(0.95 * 19) = round(18.05) = 18
    # If I want samples[18] = 10.0, I need at least 19 samples to be <= 10.0
    # So: 18 samples < 10.0, then samples from index 18 onward should be 10.0
    recorder3 = LatencyRecorder()
    for _ in range(18):
        recorder3.record("stage", 9.0)
    for _ in range(2):
        recorder3.record("stage", 10.0)
    # Sorted: [9.0] * 18 + [10.0] * 2
    # Index 18 = 10.0, Index 19 = 10.0
    result = LatencyBudget("stage", limit_ms=10.0).check(recorder3)
    assert result.measured_ms == pytest.approx(10.0)
    assert result.ok is False


def test_budget_boundary_below_limit_passes() -> None:
    """A p95 just below the limit must pass."""
    recorder = LatencyRecorder()
    # Create samples where p95 is 9.99, just below 10.0
    for _ in range(18):
        recorder.record("stage", 9.0)
    for _ in range(2):
        recorder.record("stage", 9.99)
    # Sorted: [9.0] * 18 + [9.99] * 2
    # p95 at index 18 = 9.99
    result = LatencyBudget("stage", limit_ms=10.0).check(recorder)
    assert result.measured_ms == pytest.approx(9.99)
    assert result.ok is True


def test_recorder_reset_clears_all_samples() -> None:
    """reset() must empty all recorded samples."""
    recorder = LatencyRecorder()
    recorder.record("stage_a", 5.0)
    recorder.record("stage_a", 10.0)
    recorder.record("stage_b", 15.0)
    assert len(recorder.samples("stage_a")) == 2
    assert len(recorder.samples("stage_b")) == 1

    recorder.reset()

    assert recorder.samples("stage_a") == []
    assert recorder.samples("stage_b") == []
    # Operations on empty series should raise as they did before any recording
    with pytest.raises(ValueError, match="no samples"):
        recorder.worst("stage_a")
    with pytest.raises(ValueError, match="no samples"):
        recorder.percentile("stage_b", 95.0)


def test_stage0_budgets_match_spec_table() -> None:
    limits = {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS}
    assert limits == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }
