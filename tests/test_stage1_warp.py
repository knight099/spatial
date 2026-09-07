"""The real desk→projector warp, derived from the active planar calibration.

Stage 0 built the whole warp delivery path and then fed it a development constant.
These tests are what make the warp a measurement.
"""

import numpy as np
import pytest

from apps.spatial_server.context import ServerContext
from apps.spatial_server.dev_scene import apply_dev_scene
from core.calibration.models import PlanarCalibration
from core.surface.warp import matrix3d_from_desk_metre_homography, matrix3d_from_homography
from tests.test_stage0_surface_ws import RecordingSocket

# Metres in, projector pixels out: roughly 1400 px across a 700 mm desk, with a little
# rotation and perspective so the composed matrix is genuinely three-dimensional.
DESK_TO_PROJECTOR_M = [
    [2000.0, 30.0, 40.0],
    [25.0, 1950.0, 60.0],
    [0.08, 0.05, 1.0],
]


def calibration(
    matrix: list[list[float]] | None = None, calibration_id: str = "cal-1"
) -> PlanarCalibration:
    return PlanarCalibration(
        id=calibration_id,
        camera_id="camera-0",
        desk_id="desk-0",
        projector_id="projector-0",
        camera_to_desk_matrix=[[0.001, 0.0, 0.0], [0.0, 0.001, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=matrix or DESK_TO_PROJECTOR_M,
        camera_to_desk_error=0.4,
        desk_to_projector_error_px=0.9,
    )


@pytest.fixture()
def context() -> ServerContext:
    return ServerContext.create()


def test_metre_homography_scaling_matches_hand_composition() -> None:
    """The convenience wrapper must equal the millimetre form of the same homography."""
    metres = np.asarray(DESK_TO_PROJECTOR_M, dtype=float)
    by_hand = matrix3d_from_homography(metres @ np.diag([0.001, 0.001, 1.0]), mm_per_css_px=1.0)
    assert matrix3d_from_desk_metre_homography(metres) == pytest.approx(by_hand)


def test_a_millimetre_of_desk_moves_about_two_pixels() -> None:
    """Both sides bounded: catches a 1000x error, which no single-sided bound can."""
    values = matrix3d_from_desk_metre_homography(np.asarray(DESK_TO_PROJECTOR_M, dtype=float))
    # Column-major: m11 is the x scale, in projector pixels per CSS pixel (= per desk mm).
    assert 1.5 < values[0] < 2.5


def test_the_singularity_guard_is_on_the_matrix_that_is_emitted() -> None:
    """A homography can be fine in millimetres and degenerate in metres.

    The scale is squared into the determinant, so a metres-in homography loses 1e-6 of it
    on the way to a CSS matrix. Guarding the input rather than the composed output would
    let a matrix through that leaves as a degenerate transform.
    """
    near = np.asarray([[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # det 1e-8 — usable as a millimetre homography...
    assert len(matrix3d_from_homography(near, mm_per_css_px=1.0)) == 16
    # ...and degenerate once rescaled for metres, det 1e-14.
    with pytest.raises(ValueError, match="singular"):
        matrix3d_from_desk_metre_homography(near)


def test_no_calibration_and_no_dev_scene_means_no_warp(context: ServerContext) -> None:
    assert context.latest_planar_calibration is None
    assert context.warp_matrix is None


def test_the_warp_is_derived_from_the_active_calibration(context: ServerContext) -> None:
    context.latest_planar_calibration = calibration()
    expected = matrix3d_from_desk_metre_homography(np.asarray(DESK_TO_PROJECTOR_M, dtype=float))
    assert context.warp_matrix == pytest.approx(expected)
    assert context.warp_matrix is not None
    assert len(context.warp_matrix) == 16


def test_a_real_calibration_overrides_the_development_matrix(context: ServerContext) -> None:
    apply_dev_scene(context)
    dev = context.warp_matrix
    assert dev is not None
    context.latest_planar_calibration = calibration()
    assert context.warp_matrix is not None
    assert context.warp_matrix != pytest.approx(dev)


def test_replacing_the_calibration_replaces_the_warp(context: ServerContext) -> None:
    context.latest_planar_calibration = calibration()
    first = context.warp_matrix
    other = [[2100.0, 10.0, 55.0], [12.0, 2050.0, 70.0], [0.06, 0.07, 1.0]]
    context.latest_planar_calibration = calibration(other, calibration_id="cal-2")
    second = context.warp_matrix
    assert first is not None and second is not None
    assert first != pytest.approx(second)
    assert second == pytest.approx(
        matrix3d_from_desk_metre_homography(np.asarray(other, dtype=float))
    )


def test_clearing_the_calibration_clears_the_warp(context: ServerContext) -> None:
    context.latest_planar_calibration = calibration()
    assert context.warp_matrix is not None
    context.latest_planar_calibration = None
    assert context.warp_matrix is None


def test_a_calibration_too_near_singular_to_scale_yields_no_warp_and_is_counted(
    context: ServerContext,
) -> None:
    """`PlanarCalibration` accepts |det| > 1e-12; the millimetre rescale costs 1e-6 of it.

    So a calibration that validates can still be unusable here. The socket path reads this
    property once per frame per client, so it must return None rather than raise.
    """
    near_singular = [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1.0]]
    context.latest_planar_calibration = calibration(near_singular)
    assert context.warp_matrix is None
    assert context.warp_derivation_failures == 1


async def test_a_warp_change_alone_reaches_an_already_connected_client(
    context: ServerContext,
) -> None:
    """The failure this fixes: `_flush_connection` sends only when `ops_since` is non-empty,
    so recalibrating a still desk delivered nothing until the scene next changed."""
    socket = RecordingSocket()
    connection = context.surface_hub.add(socket, lambda: context.warp_matrix)
    await context.surface_hub.send_state(connection, 0)
    socket.frames.clear()

    context.latest_planar_calibration = calibration()
    await context.surface_hub.broadcast()

    assert len(socket.frames) == 1
    frame = socket.frames[0]
    assert frame["type"] == "update"
    assert frame["ops"] == []
    assert context.warp_matrix is not None
    assert frame["warp"] == pytest.approx(list(context.warp_matrix))

    # And exactly once: an unchanged warp must not re-send every 5 ms.
    socket.frames.clear()
    await context.surface_hub.broadcast()
    assert socket.frames == []
