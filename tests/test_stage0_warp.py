"""The one desk-millimetre to projector-pixel conversion.

The scale argument is millimetres per CSS pixel: the homography's source units are
desk millimetres, the CSS transform's input is CSS pixels, so the factor is the
reciprocal of the browser's layout scale. The physical test below is written from
the projector setup rather than from `h @ diag(...)` on purpose — a test that
reproduces the implementation's arithmetic cannot catch an inverted direction, and
that is exactly how the two contradictory readings of this parameter survived.
"""

import numpy as np
import pytest

from core.surface.warp import css_matrix3d, matrix3d_from_homography

# A projector calibration stated as arithmetic, not as a matrix: the desk origin sits
# at projector pixel (50, 30), and one desk millimetre is two projector pixels.
PROJECTOR_PX_PER_DESK_MM = 2.0
PROJECTOR_ORIGIN_PX = (50.0, 30.0)

DESK_CALIBRATION = np.array(
    [
        [PROJECTOR_PX_PER_DESK_MM, 0.0, PROJECTOR_ORIGIN_PX[0]],
        [0.0, PROJECTOR_PX_PER_DESK_MM, PROJECTOR_ORIGIN_PX[1]],
        [0.0, 0.0, 1.0],
    ]
)


def projector_pixel_for(desk_mm: tuple[float, float]) -> tuple[float, float]:
    """Where the calibration says a desk point is projected. No matrices involved."""
    return (
        PROJECTOR_PX_PER_DESK_MM * desk_mm[0] + PROJECTOR_ORIGIN_PX[0],
        PROJECTOR_PX_PER_DESK_MM * desk_mm[1] + PROJECTOR_ORIGIN_PX[1],
    )


def css_transform(values: tuple[float, ...], css_px: tuple[float, float]) -> tuple[float, float]:
    """Apply the matrix the way the browser does: M @ [x, y, z, 1], then divide by w."""
    matrix = np.array(values).reshape(4, 4).T  # column-major -> row-major
    projected = matrix @ np.array([css_px[0], css_px[1], 0.0, 1.0])
    return float(projected[0] / projected[3]), float(projected[1] / projected[3])


def test_identity_homography_yields_scaled_identity() -> None:
    values = matrix3d_from_homography(np.eye(3), mm_per_css_px=2.0)
    assert len(values) == 16
    # CSS matrix3d is column-major: m11 at index 0, m22 at index 5, m44 at 15.
    assert values[0] == pytest.approx(2.0)
    assert values[5] == pytest.approx(2.0)
    assert values[15] == pytest.approx(1.0)


def test_translation_lands_in_fourth_column() -> None:
    homography = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 40.0], [0.0, 0.0, 1.0]])
    values = matrix3d_from_homography(homography, mm_per_css_px=1.0)
    assert values[12] == pytest.approx(30.0)
    assert values[13] == pytest.approx(40.0)


def test_perspective_terms_land_in_fourth_row() -> None:
    homography = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.002, 0.003, 1.0]])
    values = matrix3d_from_homography(homography, mm_per_css_px=1.0)
    assert values[3] == pytest.approx(0.002)
    assert values[7] == pytest.approx(0.003)


@pytest.mark.parametrize("layout_css_px_per_mm", [1.0, 4.0, 0.5])
def test_a_desk_point_lands_on_the_pixel_the_calibration_says(
    layout_css_px_per_mm: float,
) -> None:
    """The physical claim, at three layout scales.

    A desk point at a known millimetre offset must reach the projector pixel the
    calibration puts it at, whatever the browser's layout scale — the layout scale is
    a DOM detail and must not move a single projector pixel. Passing the layout scale
    instead of its reciprocal moves this point by a factor of L squared, which is the
    error the old test could not see.
    """
    desk_mm = (300.0, 200.0)
    # The browser lays the element out at this many CSS pixels per millimetre, so the
    # transform's input is the desk point in CSS pixels.
    css_px = (desk_mm[0] * layout_css_px_per_mm, desk_mm[1] * layout_css_px_per_mm)
    values = matrix3d_from_homography(
        DESK_CALIBRATION, mm_per_css_px=1.0 / layout_css_px_per_mm
    )
    x_px, y_px = css_transform(values, css_px)
    expected_x_px, expected_y_px = projector_pixel_for(desk_mm)
    # Stated absolutely, not derived: 300 mm at 2 px/mm past a 50 px origin is 650 px.
    assert (expected_x_px, expected_y_px) == (650.0, 430.0)
    assert x_px == pytest.approx(expected_x_px)
    assert y_px == pytest.approx(expected_y_px)


def test_the_desk_origin_lands_on_the_calibrated_origin_pixel() -> None:
    """Bounds the other end of the range: the offset must not be scaled either."""
    values = matrix3d_from_homography(DESK_CALIBRATION, mm_per_css_px=0.25)
    assert css_transform(values, (0.0, 0.0)) == pytest.approx(PROJECTOR_ORIGIN_PX)


def test_a_perspective_calibration_keeps_z_out_of_the_result() -> None:
    """Z is passed through untouched: the desk is a plane, the warp is 2D."""
    homography = np.array([[1.5, 0.2, 10.0], [0.1, 1.4, 20.0], [0.0005, 0.0007, 1.0]])
    values = matrix3d_from_homography(homography, mm_per_css_px=1.0)
    matrix = np.array(values).reshape(4, 4).T
    projected = matrix @ np.array([300.0, 200.0, 0.0, 1.0])
    assert projected[2] / projected[3] == pytest.approx(0.0)


def test_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="3x3"):
        matrix3d_from_homography(np.eye(4), mm_per_css_px=1.0)


def test_rejects_singular_matrix() -> None:
    with pytest.raises(ValueError, match="singular"):
        matrix3d_from_homography(np.zeros((3, 3)), mm_per_css_px=1.0)


def test_rejects_non_positive_scale() -> None:
    with pytest.raises(ValueError, match="mm_per_css_px"):
        matrix3d_from_homography(np.eye(3), mm_per_css_px=0.0)
    with pytest.raises(ValueError, match="mm_per_css_px"):
        matrix3d_from_homography(np.eye(3), mm_per_css_px=-1.5)


def test_css_formatting_is_column_major_csv() -> None:
    text = css_matrix3d(range(16))
    expected = "matrix3d(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)"
    assert text == expected
