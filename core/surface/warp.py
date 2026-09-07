"""Desk-millimetre to projector-pixel warp, expressed as a CSS matrix3d.

This is the only module in the surface stack aware that projector pixels exist.
The browser applies the result to the root element, so the GPU performs the
projective warp once per frame and every widget above it is written in
millimetres.

CSS matrix3d takes 16 values in column-major order:

    matrix3d(m11, m12, m13, m14,
             m21, m22, m23, m24,
             m31, m32, m33, m34,
             m41, m42, m43, m44)

A 2D planar homography maps to that 4x4 by treating the homography's third
column as the translation column and its third row as the perspective row,
leaving the z axis untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from core.surface.units import MM_PER_M


def matrix3d_from_homography(h: NDArray[np.float64], *, mm_per_css_px: float) -> tuple[float, ...]:
    """Convert a planar homography into a CSS matrix3d for GPU-accelerated warping.

    The homography's source units are desk millimetres. The CSS transform's input is
    CSS pixels. The scale factor is therefore the px -> mm conversion, which is the
    reciprocal of the browser's layout scale.

    Args:
        h: A 3x3 row-major planar homography as produced by OpenCV or PlanarHomography;
            desk millimetres in, projector pixels out.
        mm_per_css_px: Desk millimetres per CSS pixel. Applied on the right:
            h @ diag(mm_per_css_px, mm_per_css_px, 1), so for a CSS-pixel point p the
            returned matrix computes h(mm_per_css_px · p) — that is, h of the desk
            millimetres p stands for.

    Returns:
        16 floats in CSS column-major order, ready for matrix3d(...).

    With a browser layout of L CSS px per desk millimetre, the caller passes 1/L;
    today L = 1, so the call site passes 1.0.
    """
    if h.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {h.shape}")
    if mm_per_css_px <= 0.0:
        raise ValueError(f"mm_per_css_px must be positive, got {mm_per_css_px}")
    scaled = h @ np.diag([mm_per_css_px, mm_per_css_px, 1.0])

    # The scaled matrix, not `h`: `scaled` is what is emitted, and the scale is squared
    # into its determinant. A metres-in homography is rescaled by 1e-3 on each of two
    # axes, so it loses 1e-6 of its determinant on the way here — guarding the input
    # would pass a matrix that leaves as a degenerate CSS transform.
    if abs(float(np.linalg.det(scaled))) < 1e-12:
        raise ValueError("homography is singular")

    # Row-major 4x4 with z passed through untouched.
    matrix = np.array(
        [
            [scaled[0, 0], scaled[0, 1], 0.0, scaled[0, 2]],
            [scaled[1, 0], scaled[1, 1], 0.0, scaled[1, 2]],
            [0.0, 0.0, 1.0, 0.0],
            [scaled[2, 0], scaled[2, 1], 0.0, scaled[2, 2]],
        ]
    )
    return tuple(float(value) for value in matrix.T.flatten())


def matrix3d_from_desk_metre_homography(
    h: NDArray[np.float64], *, mm_per_css_px: float = 1.0
) -> tuple[float, ...]:
    """As `matrix3d_from_homography`, for a homography whose source units are desk metres.

    `PlanarCalibration.desk_to_projector_matrix` is metres-in, projector-pixels-out:
    calibration predates the millimetre scene. Folding the factor into the existing scale
    argument keeps one matrix-composition implementation rather than a second, subtly
    different one. `mm_per_css_px / MM_PER_M` is metres per CSS pixel, which is what the
    composition needs when `h` takes metres.
    """
    return matrix3d_from_homography(h, mm_per_css_px=mm_per_css_px / MM_PER_M)


def desk_mm_to_projector_matrix(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """The desk-millimetre → projector-pixel homography, row-major.

    `PlanarCalibration.desk_to_projector_matrix` takes desk *metres*, because
    calibration predates the millimetre scene; the scene is millimetres. The
    conversion is folded into the homography here for the same reason
    `matrix3d_from_desk_metre_homography` folds it into the CSS scale: this module is
    the only place in the surface stack that knows projector pixels exist, and the
    server-side rasterizer has to agree with the browser's transform to the pixel.

    Args:
        h: A 3x3 row-major homography, desk metres in, projector pixels out.

    Returns:
        A 3x3 row-major homography, desk millimetres in, projector pixels out.
    """
    if h.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {h.shape}")
    per_mm = 1.0 / MM_PER_M
    scaled = h @ np.diag([per_mm, per_mm, 1.0])
    # As in `matrix3d_from_homography`: the scaled matrix is what is returned, and the
    # 1e-3 on each of two axes costs the determinant 1e-6, so guarding the input would
    # pass a matrix that leaves here degenerate.
    if abs(float(np.linalg.det(scaled))) < 1e-12:
        raise ValueError("homography is singular")
    return np.asarray(scaled, dtype=np.float64)


def css_matrix3d(values: Sequence[float]) -> str:
    items = list(values)
    if len(items) != 16:
        raise ValueError(f"matrix3d needs 16 values, got {len(items)}")
    return "matrix3d(" + ", ".join(f"{value:g}" for value in items) + ")"
