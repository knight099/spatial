"""One-Euro filter for fingertip landmarks.

Chosen over a moving average because the trade-off it makes is exactly the one
touch needs: heavy smoothing while the finger is still (kills jitter, which is
what makes dwell feel solid) and light smoothing while it moves (keeps drag from
feeling laggy). The adaptive cutoff is driven by estimated speed.

Reference: Casiez, Roussel & Vogel, "1 Euro Filter" (CHI 2012).
"""

from __future__ import annotations

from math import pi


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(
        self,
        freq_hz: float,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        if freq_hz <= 0.0:
            raise ValueError("freq_hz must be positive")
        if min_cutoff <= 0.0 or d_cutoff <= 0.0:
            raise ValueError("cutoffs must be positive")
        self._freq_hz = freq_hz
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._last_value: float | None = None
        self._last_derivative = 0.0
        self._last_t: float | None = None

    def reset(self) -> None:
        self._last_value = None
        self._last_derivative = 0.0
        self._last_t = None

    def filter(self, value: float, t_s: float) -> float:
        """The smoothed value at `t_s`, which must not precede the previous sample.

        A backwards timestamp is an error rather than a clamp: it means two cameras or
        two loops are feeding one filter, and silently accepting it produces a pointer
        that jumps without anything logging why.
        """
        if self._last_t is not None and t_s < self._last_t:
            raise ValueError("timestamps must be monotonic")
        if self._last_value is None or self._last_t is None:
            self._last_value = value
            self._last_t = t_s
            return value

        dt = t_s - self._last_t
        if dt <= 0.0:
            # Two samples at one timestamp: fall back to the nominal period rather than
            # dividing by zero. Monotonicity is already guaranteed above.
            dt = 1.0 / self._freq_hz

        raw_derivative = (value - self._last_value) / dt
        derivative_alpha = _alpha(self._d_cutoff, dt)
        derivative = (
            derivative_alpha * raw_derivative + (1.0 - derivative_alpha) * self._last_derivative
        )
        cutoff = self._min_cutoff + self._beta * abs(derivative)
        alpha = _alpha(cutoff, dt)
        filtered = alpha * value + (1.0 - alpha) * self._last_value

        self._last_value = filtered
        self._last_derivative = derivative
        self._last_t = t_s
        return filtered


class Point2DFilter:
    """Two independent filters, one per axis.

    Independent rather than coupled on speed magnitude: the axes of a fingertip on a desk
    move independently, and coupling them makes fast horizontal motion loosen the vertical
    smoothing for no reason.
    """

    def __init__(self, freq_hz: float, min_cutoff: float = 1.0, beta: float = 0.007) -> None:
        self._x = OneEuroFilter(freq_hz, min_cutoff, beta)
        self._y = OneEuroFilter(freq_hz, min_cutoff, beta)

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()

    def filter(self, point: tuple[float, float], t_s: float) -> tuple[float, float]:
        return (self._x.filter(point[0], t_s), self._y.filter(point[1], t_s))
