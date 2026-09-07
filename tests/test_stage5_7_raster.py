"""Stage 5.7 Task 1: the projector raster seam.

The claim under test is not "a raster exists" but "the raster is the light the camera
is looking at": every camera-side inference since Stage 2 has been dark behind
`desk_projector_image`, and a rasterizer that returns a plausibly-shaped array of
zeros would satisfy a typed seam while changing nothing. So the paired assertions here
are deliberate — an empty scene is dark *and* a populated one is not, a cached call
renders exactly once *and* a mutated one renders exactly twice, and the albedo of a lit
patch of desk differs from the albedo of an unlit one by a bounded amount.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from apps.spatial_server.context import ServerContext
from apps.spatial_server.desk_runtime import observe_desk
from apps.spatial_server.raster_runtime import RasterRuntime
from core.calibration.models import PlanarCalibration
from core.calibration.planar import PlanarCalibrationService
from core.config import settings
from core.desk_sense.normalize import ProjectorNormalizer
from core.simulation.desk import VirtualDesk
from core.surface import RectMM, Scene, SceneElement, SceneStore
from core.surface.raster import rasterize

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)
# Two patches of desk, in millimetres, far enough apart that neither's light reaches the
# other after the warp.
LIT_RECT = RectMM(x_mm=150.0, y_mm=120.0, w_mm=300.0, h_mm=200.0)
DARK_RECT = RectMM(x_mm=800.0, y_mm=400.0, w_mm=250.0, h_mm=180.0)


@pytest.fixture(autouse=True)
def projector_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runtime reads the projector's resolution from settings; the virtual desk's
    homography was fitted to `PROJECTOR`, so the two must be the same image."""
    monkeypatch.setattr(settings, "projector_resolution", f"{PROJECTOR[0]}x{PROJECTOR[1]}")


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    desk_points = [(0.0, 0.0), (DESK[0], 0.0), (DESK[0], DESK[1]), (0.0, DESK[1])]
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    return PlanarCalibrationService().create(
        calibration_id="cal-raster",
        camera_id="cam-1",
        desk_id="virtual",
        projector_id="proj-1",
        camera_points=[desk_to_camera.apply(point) for point in desk_points],
        desk_points=desk_points,
        projector_points=[virtual.truth_desk_to_projector.apply(point) for point in desk_points],
    )


def panel(element_id: str, bounds: RectMM) -> SceneElement:
    return SceneElement(id=element_id, kind="rect", bounds=bounds, style={"background": "#fff"})


def lit_centroid(raster: NDArray[np.uint8]) -> tuple[float, float]:
    rows, columns = np.nonzero(raster)
    assert rows.size > 0, "nothing was lit, so there is no centroid to compare"
    return (float(columns.mean()), float(rows.mean()))


def camera_mask(
    calibration: PlanarCalibration, bounds: RectMM
) -> NDArray[np.bool_]:
    """A desk rectangle's footprint in camera pixels, straight off the calibration.

    Deliberately not derived from the raster or from `NormalizedFrame.illumination`:
    asking the raster where it put light and then checking there is a tautology.
    """
    desk_to_camera = calibration.camera_to_desk().inverse()
    corners = [
        desk_to_camera.apply((bounds.x_mm / 1000.0, bounds.y_mm / 1000.0)),
        desk_to_camera.apply(((bounds.x_mm + bounds.w_mm) / 1000.0, bounds.y_mm / 1000.0)),
        desk_to_camera.apply(
            ((bounds.x_mm + bounds.w_mm) / 1000.0, (bounds.y_mm + bounds.h_mm) / 1000.0)
        ),
        desk_to_camera.apply((bounds.x_mm / 1000.0, (bounds.y_mm + bounds.h_mm) / 1000.0)),
    ]
    mask = np.zeros((CAMERA[1], CAMERA[0]), dtype=np.uint8)
    # Inset by four pixels: the edge of a warped rectangle is interpolated, so the
    # boundary pixels are neither fully lit nor fully dark.
    polygon = np.asarray(corners, dtype=np.float64)
    centre = polygon.mean(axis=0)
    shrunk = centre + (polygon - centre) * 0.9
    cv2.fillPoly(mask, [shrunk.round().astype(np.int32)], 1)
    return np.asarray(mask, dtype=np.uint8).astype(bool)


def test_a_rasterized_element_lands_where_the_warp_says(
    calibration: PlanarCalibration,
) -> None:
    raster = rasterize(Scene(elements=(panel("panel", LIT_RECT),)), calibration, PROJECTOR)

    centre_m = (
        (LIT_RECT.x_mm + LIT_RECT.w_mm / 2.0) / 1000.0,
        (LIT_RECT.y_mm + LIT_RECT.h_mm / 2.0) / 1000.0,
    )
    expected_x, expected_y = calibration.desk_to_projector().apply(centre_m)
    actual_x, actual_y = lit_centroid(raster)

    assert abs(actual_x - expected_x) < 2.0
    assert abs(actual_y - expected_y) < 2.0
    # The rectangle is a fifth of the desk's width: a raster that lit everything would
    # also put its centroid near the middle of a centred panel.
    lit_fraction = float((raster == 255).mean())
    assert 0.03 < lit_fraction < 0.20


def test_an_empty_scene_rasterizes_to_a_dark_frame_and_a_populated_one_does_not(
    calibration: PlanarCalibration,
) -> None:
    empty = rasterize(Scene(), calibration, PROJECTOR)
    populated = rasterize(Scene(elements=(panel("panel", LIT_RECT),)), calibration, PROJECTOR)

    assert empty.shape == (PROJECTOR[1], PROJECTOR[0])
    assert int(empty.max()) == 0
    assert 5.0 < float(populated.mean()) < 250.0
    assert int(populated.max()) == 255


def test_only_the_kinds_whose_light_we_can_vouch_for_are_claimed(
    calibration: PlanarCalibration,
) -> None:
    """A caption's glyphs are a few percent of its box, so `text` claims nothing — and
    an `outline` without geometry claims nothing rather than stroking its bounds."""
    text = SceneElement(id="caption", kind="text", bounds=LIT_RECT, content="step 1")
    bare_outline = SceneElement(id="outline", kind="outline", bounds=LIT_RECT)
    drawn_outline = SceneElement(
        id="part",
        kind="outline",
        bounds=LIT_RECT,
        style={"points": "0,0 300,0 300,200 0,200"},
    )

    assert int(rasterize(Scene(elements=(text,)), calibration, PROJECTOR).max()) == 0
    assert int(rasterize(Scene(elements=(bare_outline,)), calibration, PROJECTOR).max()) == 0
    stroked = rasterize(Scene(elements=(drawn_outline,)), calibration, PROJECTOR)
    assert int(stroked.max()) == 255
    # A stroke, not a fill: the same rectangle filled lights an order of magnitude more.
    filled = float((rasterize(Scene(elements=(panel("p", LIT_RECT),)), calibration, PROJECTOR) > 0).mean())
    assert 0.0 < float((stroked > 0).mean()) < filled / 5.0


def test_the_raster_is_cached_against_the_scene_version(
    calibration: PlanarCalibration,
) -> None:
    store = SceneStore()
    runtime = RasterRuntime()
    store.set_scene(Scene(elements=(panel("panel", LIT_RECT),)))

    first = runtime.image(store, calibration)
    second = runtime.image(store, calibration)
    assert runtime.renders == 1
    assert np.array_equal(first, second)

    store.set_scene(Scene(elements=(panel("panel", DARK_RECT),)))
    third = runtime.image(store, calibration)
    assert runtime.renders == 2
    assert not np.array_equal(second, third)


def test_normalization_consumes_the_raster(
    virtual: VirtualDesk, calibration: PlanarCalibration
) -> None:
    """The test that proves the seam is closed rather than merely typed."""
    raster = rasterize(Scene(elements=(panel("panel", LIT_RECT),)), calibration, PROJECTOR)
    camera_frame = virtual.render_camera(raster)
    frame = ProjectorNormalizer(calibration, CAMERA).normalize(camera_frame, raster)

    lit = camera_mask(calibration, LIT_RECT)
    unlit = camera_mask(calibration, DARK_RECT)

    # The virtual desk's albedo is 150/255 = 0.588 where the projector lights it.
    assert 0.45 < float(frame.albedo[lit].mean()) < 0.75
    assert float(frame.reliable[lit].mean()) > 0.98
    # Unlit desk is not dark albedo — it is *unknown*, which normalization reports as
    # unreliable and zero. Asserting both is what separates the two answers.
    assert float(frame.reliable[unlit].mean()) < 0.02
    assert float(frame.albedo[unlit].max()) == 0.0


def test_a_desk_with_no_projector_still_observes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, virtual: VirtualDesk
) -> None:
    """No calibration and no surface client is a supported configuration — a headless
    server with a camera — and it must count the skip rather than raise or invent light.
    """
    monkeypatch.setattr(settings, "calibration_directory", tmp_path)
    context = ServerContext.create()
    rgb = virtual.render_camera(np.zeros((PROJECTOR[1], PROJECTOR[0]), dtype=np.uint8))

    assert context.desk_projector_image is None
    assert observe_desk(context, rgb, [], 1.0) is False
    assert context.desk_observation_skips == 1
    # Nothing was invented: Desk Sense has no state and no frame to answer from.
    assert context.desk_sense.state is None
    assert context.desk_sense.last_frame is None


def test_a_calibrated_desk_with_a_connected_surface_has_a_raster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibration: PlanarCalibration
) -> None:
    """The positive half of the branch above: both conditions met, and there is light."""
    monkeypatch.setattr(settings, "calibration_directory", tmp_path)
    context = ServerContext.create()
    context.latest_planar_calibration = calibration
    context.scene_store.set_scene(Scene(elements=(panel("panel", LIT_RECT),)))

    assert context.desk_projector_image is None, "a calibration alone is not a projector"

    class FakeSocket:
        async def send_json(self, data: dict[str, object]) -> None:  # pragma: no cover
            raise AssertionError("this test never broadcasts")

    context.surface_hub.add(FakeSocket(), lambda: context.warp_matrix)
    image = context.desk_projector_image
    assert image is not None
    assert int(image().max()) == 255


def test_rasterizing_never_enters_the_fast_loop() -> None:
    """The fast loop's budgets are single-digit milliseconds; a warp per frame is not
    its work. Asserted by reading the source, as the Stage 5 architecture test does."""
    loops = Path("apps/spatial_server/loops.py").read_text(encoding="utf-8")
    perception = Path("apps/spatial_server/desk_runtime.py").read_text(encoding="utf-8")

    assert "raster" not in loops
    # The positive half over the same pair of files: the raster is reached from the
    # perception path, so "absent from loops.py" is a placement and not an absence.
    assert "desk_projector_image" in perception
