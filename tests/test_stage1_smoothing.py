import random

import pytest

from core.interaction.smoothing import OneEuroFilter, Point2DFilter


def test_first_sample_passes_through() -> None:
    assert OneEuroFilter(freq_hz=60.0).filter(5.0, 0.0) == pytest.approx(5.0)


def test_filter_reduces_jitter_on_a_stationary_noisy_signal() -> None:
    rng = random.Random(7)
    smoother = OneEuroFilter(freq_hz=60.0)
    raw: list[float] = []
    smoothed: list[float] = []
    for index in range(200):
        sample = 100.0 + rng.uniform(-3.0, 3.0)
        raw.append(sample)
        smoothed.append(smoother.filter(sample, index / 60.0))

    def spread(series: list[float]) -> float:
        window = series[50:]
        mean = sum(window) / len(window)
        return sum((value - mean) ** 2 for value in window) / len(window)

    assert spread(smoothed) < spread(raw) / 4.0


def test_filter_tracks_a_fast_ramp_without_excessive_lag() -> None:
    """Beta term must let real motion through; a laggy pointer is unusable."""
    smoother = OneEuroFilter(freq_hz=60.0)
    result = 0.0
    for index in range(60):
        result = smoother.filter(index * 5.0, index / 60.0)
    assert result > 59 * 5.0 * 0.9


def test_reset_clears_history() -> None:
    smoother = OneEuroFilter(freq_hz=60.0)
    smoother.filter(0.0, 0.0)
    smoother.filter(0.0, 1 / 60)
    smoother.reset()
    assert smoother.filter(50.0, 2 / 60) == pytest.approx(50.0)


def test_non_monotonic_timestamps_are_rejected() -> None:
    smoother = OneEuroFilter(freq_hz=60.0)
    smoother.filter(1.0, 1.0)
    with pytest.raises(ValueError, match="monotonic"):
        smoother.filter(1.0, 0.5)


def test_point_filter_smooths_both_axes_independently() -> None:
    smoother = Point2DFilter(freq_hz=60.0)
    assert smoother.filter((1.0, 2.0), 0.0) == pytest.approx((1.0, 2.0))
    result = smoother.filter((10.0, 20.0), 1 / 60)
    assert 1.0 < result[0] < 10.0
    assert 2.0 < result[1] < 20.0
