import pytest

from core.surface import RectMM
from core.surface.units import (
    bounds_m_from_rect,
    m_to_mm,
    mm_to_m,
    point_m_to_mm,
    rect_from_bounds_m,
)


def test_metres_to_millimetres() -> None:
    assert m_to_mm(0.25) == pytest.approx(250.0)
    assert mm_to_m(250.0) == pytest.approx(0.25)


def test_point_conversion() -> None:
    assert point_m_to_mm((0.1, 0.2)) == pytest.approx((100.0, 200.0))


def test_bounds_m_tuple_becomes_rect_mm() -> None:
    rect = rect_from_bounds_m((0.1, 0.2, 0.3, 0.15))
    # The scene's own type, not a tuple of numbers: the seam exists so metres stop
    # travelling any further than this call.
    assert isinstance(rect, RectMM)
    assert (rect.x_mm, rect.y_mm, rect.w_mm, rect.h_mm) == pytest.approx((100.0, 200.0, 300.0, 150.0))


def test_round_trip_is_lossless_at_typical_scale() -> None:
    original = (0.123, 0.456, 0.078, 0.09)
    assert bounds_m_from_rect(rect_from_bounds_m(original)) == pytest.approx(original)


def test_zero_extent_bounds_are_rejected_not_silently_clamped() -> None:
    with pytest.raises(ValueError):
        rect_from_bounds_m((0.1, 0.1, 0.0, 0.2))
