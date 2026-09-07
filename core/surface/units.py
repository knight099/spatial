"""The single metre/millimetre boundary.

Calibration and interaction predate the scene model and work in metres
(`bounds_m`, `desk_position_m`). The scene works in millimetres. Both are
reasonable; mixing them silently is not. Every conversion goes through here so
the seam is greppable.
"""

from __future__ import annotations

from core.surface.scene import RectMM

MM_PER_M = 1000.0


def m_to_mm(value: float) -> float:
    return value * MM_PER_M


def mm_to_m(value: float) -> float:
    return value / MM_PER_M


def point_m_to_mm(point: tuple[float, float]) -> tuple[float, float]:
    return (m_to_mm(point[0]), m_to_mm(point[1]))


def point_mm_to_m(point: tuple[float, float]) -> tuple[float, float]:
    """Both an origin and a size convert this way, which is why it takes a bare pair."""
    return (mm_to_m(point[0]), mm_to_m(point[1]))


def rect_from_bounds_m(bounds_m: tuple[float, float, float, float]) -> RectMM:
    x, y, w, h = bounds_m
    return RectMM(x_mm=m_to_mm(x), y_mm=m_to_mm(y), w_mm=m_to_mm(w), h_mm=m_to_mm(h))


def bounds_m_from_rect(rect: RectMM) -> tuple[float, float, float, float]:
    return (mm_to_m(rect.x_mm), mm_to_m(rect.y_mm), mm_to_m(rect.w_mm), mm_to_m(rect.h_mm))
