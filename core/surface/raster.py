"""The raster the projector is painting, derived from the scene the server owns.

Normalization (spec §4.4) divides the camera frame by the light the projector is
putting on the desk, and it has never had that light: `desk_projector_image` was
`None` on every desk, so Desk Sense occupancy, drift detection, marker localisation
and every verifier in `core/verify/` have only ever run against a simulated raster.

The raster is *derived* here rather than read back from the browser. The browser holds
no opinion about content (Stage 0), and a readback path would make the projector's own
render loop authoritative about what perception believes it projected — two answers to
one question, with the wrong one holding the camera.

The prediction is geometric, and deliberately one-sided. Claiming light that is not
there makes normalization divide by it, and the albedo comes back too dark: an object
that is not on the desk. Claiming darkness that is in fact lit leaves the pixel below
`MIN_ILLUMINATION`, and the answer is `unknown` — which is what spec §4.4 asks for
where we cannot see. So a kind whose light this module cannot vouch for contributes
none: `text`, whose glyphs are a few percent of their box and whose panel is a `rect`
that *is* claimed, and `group`, which is a container with no ink of its own.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.warp import desk_mm_to_projector_matrix

# The projector paints white; the question normalization asks is how much of it comes
# back, so the raster is one channel and a lit pixel is full scale.
LIT = 255
# A stroked element's ink, in desk millimetres. Not read from the element's style: a
# stroke width is a CSS length the browser resolves, and a raster that guessed it wide
# would claim light beside the line. Under-claiming is the safe direction.
STROKE_MM = 2.0
# A ring is drawn as a circle inscribed in its bounds; the warp is projective, so the
# circle is approximated in millimetres and each vertex is mapped.
RING_SEGMENTS = 48

FILLED_KINDS = frozenset({"rect", "image"})
STROKED_KINDS = frozenset({"outline", "arrow", "ring"})


def rasterize(
    scene: Scene, calibration: PlanarCalibration, resolution: tuple[int, int]
) -> NDArray[np.uint8]:
    """Render `scene` into projector pixels. Pure: no clock, no I/O, no cache.

    Args:
        scene: The authoritative scene, in desk millimetres.
        calibration: Supplies the desk→projector homography the browser also warps by.
        resolution: Projector `(width, height)` in pixels.
    """
    width, height = resolution
    if width <= 0 or height <= 0:
        raise ValueError(f"projector resolution must be positive, got {resolution}")
    matrix = desk_mm_to_projector_matrix(
        np.asarray(calibration.desk_to_projector_matrix, dtype=np.float64)
    )
    raster: NDArray[np.uint8] = np.zeros((height, width), dtype=np.uint8)
    # `Scene` orders its elements by `(z, id)`, so the raster is painted in the order
    # the browser stacks them. Overlap only ever adds light, so the order changes
    # nothing today; it will the moment an element subtracts.
    for element in scene.elements:
        _draw(raster, element, matrix)
    return raster


def _draw(raster: NDArray[np.uint8], element: SceneElement, matrix: NDArray[np.float64]) -> None:
    if element.kind in FILLED_KINDS:
        cv2.fillConvexPoly(raster, _pixels(_box_mm(element.bounds), matrix), LIT)
        return
    if element.kind not in STROKED_KINDS:
        return
    outline_mm, closed = _stroke_mm(element)
    if outline_mm is None:
        return
    cv2.polylines(
        raster,
        [_pixels(outline_mm, matrix)],
        closed,
        LIT,
        thickness=_stroke_px(element.bounds, matrix),
    )


def _stroke_mm(element: SceneElement) -> tuple[NDArray[np.float64] | None, bool]:
    """The path an element strokes, in absolute desk millimetres, and whether it closes.

    Every element is positioned absolutely by its own bounds — the renderer nests
    nothing — so `parent` does not offset anything here.
    """
    if element.kind == "ring":
        return _ring_mm(element.bounds), True
    return _points_mm(element), element.kind == "outline"


def _points_mm(element: SceneElement) -> NDArray[np.float64] | None:
    """An `outline`/`arrow` element's own geometry, from `style["points"]`.

    Guidance travels its geometry as an element-local SVG points string
    (`core.guidance.render`). Without one there is no path, and the bounds are *not* a
    substitute: stroking the bounding box would claim light along four edges the
    projector never draws.
    """
    raw = element.style.get("points")
    if not isinstance(raw, str):
        return None
    points: list[tuple[float, float]] = []
    for pair in raw.split():
        x, _, y = pair.partition(",")
        try:
            points.append((float(x), float(y)))
        except ValueError:
            return None
    if len(points) < 2:
        return None
    return np.asarray(points, dtype=np.float64) + np.asarray(
        [element.bounds.x_mm, element.bounds.y_mm], dtype=np.float64
    )


def _ring_mm(bounds: RectMM) -> NDArray[np.float64]:
    angles = np.linspace(0.0, 2.0 * np.pi, RING_SEGMENTS, endpoint=False)
    centre_x = bounds.x_mm + bounds.w_mm / 2.0
    centre_y = bounds.y_mm + bounds.h_mm / 2.0
    return np.stack(
        [
            centre_x + np.cos(angles) * bounds.w_mm / 2.0,
            centre_y + np.sin(angles) * bounds.h_mm / 2.0,
        ],
        axis=1,
    )


def _box_mm(bounds: RectMM) -> NDArray[np.float64]:
    return np.asarray(
        [
            (bounds.x_mm, bounds.y_mm),
            (bounds.x_mm + bounds.w_mm, bounds.y_mm),
            (bounds.x_mm + bounds.w_mm, bounds.y_mm + bounds.h_mm),
            (bounds.x_mm, bounds.y_mm + bounds.h_mm),
        ],
        dtype=np.float64,
    )


def _pixels(points_mm: NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.int32]:
    warped = cv2.perspectiveTransform(points_mm.reshape(-1, 1, 2), matrix)
    return np.asarray(warped, dtype=np.float64).reshape(-1, 2).round().astype(np.int32)


def _stroke_px(bounds: RectMM, matrix: NDArray[np.float64]) -> int:
    """`STROKE_MM` in projector pixels, at this element's own place on the desk.

    Averaged over the two axes of the mapped box: under a projective warp there is no
    single millimetre-to-pixel scale, and one line has one thickness.
    """
    box = _pixels(_box_mm(bounds), matrix).astype(np.float64)
    across = float(np.linalg.norm(box[1] - box[0])) / bounds.w_mm
    down = float(np.linalg.norm(box[3] - box[0])) / bounds.h_mm
    return max(1, round(STROKE_MM * (across + down) / 2.0))
