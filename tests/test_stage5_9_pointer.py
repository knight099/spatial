"""Stage 5.9 Task 4: the pointer stops being a one-camera, one-scale thing.

Two defects, both of which made the projected pointer worse than the geometry behind it.

A pinch was a normalized-image distance against a fixed threshold, so how hard you had to
squeeze depended on how far your hand was from the camera — and that is what drives clicks.
Where a hand carries a metric skeleton the aperture is now millimetres, which mean the same
thing at any distance.

And multi-camera work reached the world but never the desk: `planar_interaction.update` was
driven by the primary camera's own 2D hands, so association, triangulation and fusion
improved `world.hands` and left the projection exactly where it was. A world-frame fingertip
now reaches the desk by being reprojected into the primary camera and put through the same
homography — so the pointer needs that camera to be *calibrated*, not to have seen the hand.

Every number here is exact rather than approximate: a pinhole camera with fx=fy=1000 and a
centre at (640, 360) puts a world point at a stated pixel, and a scale-only desk homography
puts that pixel at a stated place on the desk. Nothing is asserted as "close enough", because
a pointer that lands within a few centimetres of an element is a pointer that misses it.
"""

from __future__ import annotations

import pytest

from apps.spatial_server.perception import pointer_hands
from core.calibration.models import CameraExtrinsics, CameraIntrinsics, PlanarCalibration
from core.events.bus import EventBus
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.interaction.planar import PlanarInteractionController
from core.perception.fusion.triangulation import CameraPixelProjector, MultiViewTriangulator
from core.projection.planar import PlanarUIElement
from core.world.models import Vector3

CAMERA_ID = "camera-1"
RESOLUTION = (1280, 720)
# Pixels per metre of desk, so the desk homography below is a pure scale and every desk
# coordinate in this file can be read straight off the pixel it came from.
PX_PER_M = 1000.0


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_id=CAMERA_ID,
        image_size=RESOLUTION,
        matrix=[[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]],
        reprojection_error_px=0.0,
    )


def extrinsics() -> CameraExtrinsics:
    """The camera at the world origin, looking down +z, axes aligned with the world's."""
    return CameraExtrinsics(
        camera_id=CAMERA_ID,
        camera_to_world_matrix=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def calibration() -> PlanarCalibration:
    scale = 1.0 / PX_PER_M
    return PlanarCalibration(
        id="planar-1",
        camera_id=CAMERA_ID,
        desk_id="desk-1",
        projector_id="projector-1",
        camera_to_desk_matrix=[[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )


def projector() -> CameraPixelProjector:
    return CameraPixelProjector(
        MultiViewTriangulator({CAMERA_ID: intrinsics()}, {CAMERA_ID: extrinsics()}), CAMERA_ID
    )


def element_at(identifier: str, desk_point: tuple[float, float]) -> PlanarUIElement:
    """A 4 cm square centred on a desk point."""
    x, y = desk_point
    return PlanarUIElement(
        id=identifier, label=identifier, action=identifier, bounds_m=(x - 0.02, y - 0.02, 0.04, 0.04)
    )


def hand_at_pixel(pixel: tuple[float, float], *, hand_id: str = "hand_001") -> HandState:
    """A hand whose whole image skeleton sits on one pixel of the primary camera."""
    normalized = (pixel[0] / RESOLUTION[0], pixel[1] / RESOLUTION[1])
    return HandState(
        id=hand_id,
        landmarks_2d={joint: normalized for joint in REQUIRED_HAND_JOINTS},
        palm_position_2d=normalized,
        confidence=0.9,
    )


def with_world_fingertip(hand: HandState, point: Vector3) -> HandState:
    """The same hand, triangulated: a world-frame skeleton with its index tip at `point`."""
    landmarks = {joint: point for joint in REQUIRED_HAND_JOINTS}
    return hand.model_copy(
        update={
            "id": f"triangulated_{hand.id}",
            "landmarks_3d": landmarks,
            "wrist_position_3d": point,
            "palm_position_3d": point,
        }
    )


def controller() -> PlanarInteractionController:
    return PlanarInteractionController(EventBus(), pinch_threshold_mm=35.0)


# --- Where the pointer thinks the finger is. ------------------------------------


def test_a_world_frame_fingertip_reaches_the_desk_through_the_primary_camera() -> None:
    """The world route, and the image route would have answered somewhere else entirely.

    The hand's own image landmarks sit at pixel (0, 0) — desk (0, 0) — while its triangulated
    fingertip is at world (0.1, 0.05, 1.0), which this camera images at (740, 410) and the
    homography places at desk (0.74, 0.41). Two elements, so the assertion is not "it hovered
    something" but "it hovered the one the world frame points at and not the one the image
    landmarks point at".
    """
    near_the_image_landmark = element_at("image-route", (0.0, 0.0))
    where_the_world_says = element_at("world-route", (0.74, 0.41))
    pointer = controller()

    pointer.update(
        [with_world_fingertip(hand_at_pixel((0.0, 0.0)), Vector3(x=0.1, y=0.05, z=1.0))],
        calibration(),
        RESOLUTION,
        [near_the_image_landmark, where_the_world_says],
        t_ms=0.0,
        projector=projector(),
    )

    assert pointer.hovered_target_ids() == {"world-route"}


def test_the_same_hand_with_no_world_frame_uses_its_own_image_coordinates() -> None:
    """The single-camera case, which is every desk today: the homography, exactly as before."""
    pointer = controller()

    pointer.update(
        [hand_at_pixel((740.0, 410.0))],
        calibration(),
        RESOLUTION,
        [element_at("image-route", (0.74, 0.41)), element_at("elsewhere", (0.1, 0.1))],
        t_ms=0.0,
        projector=projector(),
    )

    assert pointer.hovered_target_ids() == {"image-route"}


def test_a_fingertip_the_primary_camera_cannot_see_falls_back_to_the_image() -> None:
    """A world point behind the lens has no pixel, so the older answer is used, not none.

    `project_to_pixel` refuses it rather than dividing through a negative depth into a pixel
    that would sit inside the frame and look like a hand in the wrong place.
    """
    behind_the_camera = Vector3(x=0.1, y=0.05, z=-1.0)
    with pytest.raises(ValueError, match="in front of the camera"):
        projector().project_to_pixel(behind_the_camera)
    pointer = controller()

    pointer.update(
        [with_world_fingertip(hand_at_pixel((740.0, 410.0)), behind_the_camera)],
        calibration(),
        RESOLUTION,
        [element_at("image-route", (0.74, 0.41))],
        t_ms=0.0,
        projector=projector(),
    )

    assert pointer.hovered_target_ids() == {"image-route"}


def test_an_uncalibrated_desk_gets_no_projector_and_still_points() -> None:
    """`projector=None` is the default, so nothing that exists today changed behaviour."""
    pointer = controller()

    pointer.update(
        [with_world_fingertip(hand_at_pixel((740.0, 410.0)), Vector3(x=0.1, y=0.05, z=1.0))],
        calibration(),
        RESOLUTION,
        [element_at("image-route", (0.74, 0.41)), element_at("world-route", (0.74, 0.41))],
        t_ms=0.0,
    )

    # Both elements sit at the same place, so this asserts a hover happened at the *image*
    # position with no projector — the world fingertip would land there too, which is why the
    # discriminating test above exists and this one only guards the default.
    assert pointer.hovered_target_ids() != set()


def test_project_to_pixel_puts_a_world_point_on_an_exact_pixel() -> None:
    """The pinhole arithmetic itself, both components, from two different depths."""
    assert projector().project_to_pixel(Vector3(x=0.1, y=0.05, z=1.0)) == pytest.approx((740.0, 410.0))
    # Twice as far is half as far from the principal point, which is what a projection does
    # and what an affine stand-in would not.
    assert projector().project_to_pixel(Vector3(x=0.1, y=0.05, z=2.0)) == pytest.approx((690.0, 385.0))


def test_project_to_pixel_refuses_a_camera_it_has_no_calibration_for() -> None:
    triangulator = MultiViewTriangulator({CAMERA_ID: intrinsics()}, {CAMERA_ID: extrinsics()})
    with pytest.raises(ValueError, match="intrinsics"):
        triangulator.project_to_pixel("camera-9", Vector3(x=0.0, y=0.0, z=1.0))
    with pytest.raises(ValueError, match="extrinsics"):
        MultiViewTriangulator({"camera-9": intrinsics()}, {}).project_to_pixel(
            "camera-9", Vector3(x=0.0, y=0.0, z=1.0)
        )
    # Paired positive: the same call on a camera it does know returns a pixel.
    assert triangulator.project_to_pixel(CAMERA_ID, Vector3(x=0.0, y=0.0, z=1.0)) == pytest.approx((640.0, 360.0))


# --- How hard you have to squeeze. ---------------------------------------------


def pinch_hand(*, image_gap: float, aperture_mm: float | None) -> HandState:
    """A hand at desk (0.1, 0.1) with a stated image gap and a stated metric aperture.

    The two are set independently on purpose: that is what makes it possible to assert which
    of them the decision was taken from, rather than assuming.
    """
    pixel = (0.1 * PX_PER_M, 0.1 * PX_PER_M)
    hand = hand_at_pixel(pixel)
    normalized = (pixel[0] / RESOLUTION[0], pixel[1] / RESOLUTION[1])
    landmarks = dict(hand.landmarks_2d)
    landmarks["thumb_tip"] = (normalized[0] + image_gap, normalized[1])
    update: dict[str, object] = {"landmarks_2d": landmarks}
    if aperture_mm is not None:
        metric = {joint: Vector3(x=0.0, y=0.0, z=0.0) for joint in REQUIRED_HAND_JOINTS}
        metric["thumb_tip"] = Vector3(x=aperture_mm / 1000.0, y=0.0, z=0.0)
        update["landmarks_metric"] = metric
    return hand.model_copy(update=update)


def pressed_on(hand_open: HandState, hand_closed: HandState) -> bool:
    """Whether closing the hand pressed the element under it.

    Two frames, because a press is the *transition* into pinching: one frame of a closed hand
    cannot be told from a hand that was already closed when it arrived.
    """
    pointer = controller()
    target = element_at("button", (0.1, 0.1))
    pointer.update([hand_open], calibration(), RESOLUTION, [target], t_ms=0.0)
    events = pointer.update([hand_closed], calibration(), RESOLUTION, [target], t_ms=16.0)
    return any(event.type == "pointer.down" for event in events)


def test_a_metric_pinch_is_judged_in_millimetres_not_in_image_units() -> None:
    """20 mm presses and 60 mm does not, with the image gap held at a value that would not.

    The image gap is 0.5 of the frame in both cases — nine times the normalized threshold —
    so if the millimetre branch were removed, neither of these would press and the first
    assertion fails.
    """
    assert pressed_on(pinch_hand(image_gap=0.5, aperture_mm=60.0), pinch_hand(image_gap=0.5, aperture_mm=20.0)) is True
    assert pressed_on(pinch_hand(image_gap=0.5, aperture_mm=90.0), pinch_hand(image_gap=0.5, aperture_mm=60.0)) is False


def test_a_wide_metric_pinch_does_not_press_however_close_the_image_looks() -> None:
    """The other direction, which is the one that used to misfire.

    A hand near the camera images its thumb and index a fraction of a frame apart even when
    they are 60 mm from each other. The image gap here is 0.001 — well inside the 0.055
    normalized threshold — so the image branch would call this a pinch. The metric branch
    says 60 mm and does not.
    """
    assert pressed_on(pinch_hand(image_gap=0.001, aperture_mm=90.0), pinch_hand(image_gap=0.001, aperture_mm=60.0)) is False
    # Paired positive: at the same image gap, a genuinely closed hand still presses.
    assert pressed_on(pinch_hand(image_gap=0.001, aperture_mm=90.0), pinch_hand(image_gap=0.001, aperture_mm=15.0)) is True


def test_a_legacy_hand_with_no_metric_skeleton_still_pinches_by_image_distance() -> None:
    """`hands_backend="legacy"` is the default and produces no metric skeleton at all."""
    assert pressed_on(pinch_hand(image_gap=0.5, aperture_mm=None), pinch_hand(image_gap=0.01, aperture_mm=None)) is True
    assert pressed_on(pinch_hand(image_gap=0.5, aperture_mm=None), pinch_hand(image_gap=0.2, aperture_mm=None)) is False


def test_the_millimetre_threshold_is_a_setting_and_is_checked() -> None:
    with pytest.raises(ValueError, match="millimetres"):
        PlanarInteractionController(EventBus(), pinch_threshold_mm=0.0)
    # Paired positive: a positive threshold constructs, and lands on the attribute the
    # comparison reads rather than on some other one.
    assert PlanarInteractionController(EventBus(), pinch_threshold_mm=12.5).pinch_threshold_mm == 12.5


# --- Which hands drive it. ------------------------------------------------------


def test_world_frame_hands_take_the_pointer_when_there_are_any() -> None:
    """And the primary camera's own view of the same finger does not also drive it.

    Two ids for one physical hand would hover two elements and click twice.
    """
    primary = hand_at_pixel((740.0, 410.0))
    triangulated = with_world_fingertip(primary, Vector3(x=0.1, y=0.05, z=1.0))
    secondary = hand_at_pixel((10.0, 10.0), hand_id="camera-2:hand_001")

    chosen = pointer_hands([primary, secondary, triangulated], [primary])

    assert [hand.id for hand in chosen] == ["triangulated_hand_001"]


def test_a_desk_with_no_world_frame_hands_falls_back_to_the_primary_camera() -> None:
    primary = hand_at_pixel((740.0, 410.0))
    secondary = hand_at_pixel((10.0, 10.0), hand_id="camera-2:hand_001")

    # The secondary camera's hand is never a pointer: its pixels are in another camera's
    # image, and the desk homography would place them somewhere with total confidence.
    assert [hand.id for hand in pointer_hands([primary, secondary], [primary])] == ["hand_001"]
    assert pointer_hands([], []) == []
