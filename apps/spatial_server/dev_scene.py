"""A development-only seed scene and warp, so the projector renderer has something
to draw before Task 11's simulation harness exists.

This is configuration, not behaviour: `lifespan` applies it only when
`settings.surface_dev_scene` is set, which defaults to off. Seeding in
`ServerContext.create()` instead would change the initial scene version for every
app the test suite builds and break the surface protocol tests.

The warp is deliberately NOT the identity. Chrome normalises an identity `matrix3d`
to `matrix(1, 0, 0, 1, 0, 0)` in `getComputedStyle`, so an identity warp would make
the renderer's own test unable to see whether a warp was applied at all.

Since Stage 1 this matrix is a *fallback*, not the only writer: `ServerContext.warp_matrix`
derives the real warp from the active `PlanarCalibration` and only falls back to what this
module writes when no calibration is active. A desk with a calibration never sees it.
"""

from __future__ import annotations

import numpy as np

from apps.spatial_server.context import ServerContext
from core.surface import RectMM, Scene, SceneElement, matrix3d_from_homography

DEV_SCENE = Scene(
    elements=(
        SceneElement(
            id="dev-backdrop",
            kind="rect",
            bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=600.0, h_mm=400.0),
            z=0,
            style={"background": "#111"},
        ),
        SceneElement(
            id="dev-target",
            kind="rect",
            bounds=RectMM(x_mm=100.0, y_mm=60.0, w_mm=40.0, h_mm=30.0),
            z=1,
            # `left` is here on purpose: the renderer must not let a server style
            # move an element, and its test asserts exactly that.
            style={"background": "#39f", "left": "0"},
        ),
        SceneElement(
            id="dev-label",
            kind="text",
            bounds=RectMM(x_mm=100.0, y_mm=100.0, w_mm=200.0, h_mm=20.0),
            z=2,
            content="dev scene",
            style={"color": "#fff"},
        ),
        # A charging dwell ring, so the ring renderer has something to draw without a
        # calibrated camera and a real hand. The id deliberately avoids the
        # `dwell-ring-` prefix that `apply_dwell_rings` owns: the fast loop removes
        # every prefixed ring no hand is charging, and would delete this one on its
        # first iteration.
        SceneElement(
            id="dev-dwell-ring",
            kind="ring",
            bounds=RectMM(x_mm=220.0, y_mm=60.0, w_mm=34.0, h_mm=34.0),
            z=1000,
            style={"progress": 0.45, "complete": False},
        ),
    )
)

# A mild rotation, scale and perspective: enough that the composed CSS matrix is
# genuinely three-dimensional.
_DEV_HOMOGRAPHY = np.array(
    [
        [1.05, 0.02, 12.0],
        [0.01, 1.03, 8.0],
        [0.00008, 0.00005, 1.0],
    ]
)


def apply_dev_scene(context: ServerContext) -> None:
    # 1.0 because Renderer.tsx lays out at 1 CSS px per desk millimetre: the argument
    # is millimetres per CSS pixel, the reciprocal of that layout scale.
    context.dev_warp_matrix = matrix3d_from_homography(_DEV_HOMOGRAPHY, mm_per_css_px=1.0)
    context.scene_store.set_scene(DEV_SCENE)
