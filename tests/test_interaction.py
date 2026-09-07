import pytest

from core.calibration.models import CameraExtrinsics, CameraIntrinsics
from core.geometry.homography import PlanarHomography
from core.interaction.capabilities import InteractionCapabilities
from core.interaction.engine import InteractionEngine, InteractionState
from core.interaction.gestures.palm_twist import PalmTwistRecognizer
from core.interaction.gestures.pinch import PinchRecognizer
from core.interaction.gestures.point import PointRecognizer
from core.interaction.gestures.two_hand_scale import TwoHandScaleRecognizer
from core.interaction.hand_triangulation import MultiViewHandTriangulator
from core.interaction.manipulation import ObjectTransform
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.interaction.pointing import PointingController
from core.interaction.raycast import RayTargetSelector
from core.interaction.rotation import VirtualObjectRotationController
from core.interaction.scaling import VirtualObjectScaleController
from core.interaction.three_d import ThreeDManipulationController
from core.interaction.three_d_runtime import ThreeDInteractionRuntime
from core.perception.fusion.triangulation import MultiViewTriangulator
from core.world.models import Vector3, WorldObject
from core.world.world import SpatialWorld


def _hand(**landmarks: tuple[float, float]) -> HandState:
    points = {joint: (0.0, 0.0) for joint in REQUIRED_HAND_JOINTS}
    points.update(landmarks)
    return HandState(id="hand_1", landmarks_2d=points, confidence=0.95)


def hand_at_desk_point(
    desk_point_m: tuple[float, float],
    camera_to_desk: PlanarHomography,
    camera_resolution: tuple[int, int],
) -> HandState:
    """A complete hand skeleton sitting over one point on the desk.

    `HandState.landmarks_2d` is normalized to the camera image, so the desk point is
    inverted into camera pixels and divided by the resolution. Every joint gets the
    same coordinate: callers of this helper care where the hand is, not its pose.
    """
    width, height = camera_resolution
    pixel = camera_to_desk.inverse().apply(desk_point_m)
    normalized = (pixel[0] / width, pixel[1] / height)
    return HandState(
        id="hand_desk",
        landmarks_2d={joint: normalized for joint in REQUIRED_HAND_JOINTS},
        palm_position_2d=normalized,
        confidence=0.9,
    )


def test_hand_model_requires_complete_2d_skeleton_and_allows_missing_3d():
    hand = _hand()
    assert len(hand.landmarks_2d) == 21
    assert hand.landmarks_3d is None
    assert not hand.has_3d


def test_pinch_recognizer_uses_2d_when_depth_is_unavailable():
    gestures = PinchRecognizer().recognize([_hand(thumb_tip=(0.1, 0.1), index_tip=(0.13, 0.1))])
    assert gestures[0].parameters["dimension"] == "2d"


def test_pinch_recognizer_uses_3d_when_available():
    hand = _hand(thumb_tip=(0.1, 0.1), index_tip=(0.13, 0.1)).model_copy(update={
        "landmarks_3d": {
            "thumb_tip": Vector3(x=0, y=0, z=0),
            "index_tip": Vector3(x=0.04, y=0, z=0),
        },
        "palm_position_3d": Vector3(x=0, y=0, z=0),
    })
    gestures = PinchRecognizer().recognize([hand])
    assert gestures[0].parameters["dimension"] == "3d"


def test_point_recognizer_emits_a_normalized_3d_index_finger_ray():
    hand = _hand().model_copy(
        update={
            "landmarks_3d": {"index_tip": Vector3(x=1.0, y=0.0, z=0.0)},
            "wrist_position_3d": Vector3(x=0.0, y=0.0, z=0.0),
            "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0),
        }
    )

    gesture = PointRecognizer().recognize([hand])[0]

    assert gesture.type == "point"
    assert gesture.position_3d == Vector3(x=1.0, y=0.0, z=0.0)
    assert gesture.parameters["direction_x"] == 1.0
    assert gesture.parameters["direction_y"] == 0.0
    assert gesture.parameters["direction_z"] == 0.0


def test_ray_target_selector_chooses_nearest_visible_object_on_the_pointing_ray():
    gesture = PointRecognizer().recognize(
        [
            _hand().model_copy(
                update={
                    "landmarks_3d": {"index_tip": Vector3(x=0.0, y=0.0, z=0.0)},
                    "wrist_position_3d": Vector3(x=-1.0, y=0.0, z=0.0),
                }
            )
        ]
    )[0]
    objects = [
        WorldObject(id="near", label="near", confidence=1.0, position_3d=Vector3(x=1.0, y=0.02, z=0.0)),
        WorldObject(id="far", label="far", confidence=1.0, position_3d=Vector3(x=2.0, y=0.0, z=0.0)),
        WorldObject(id="off-ray", label="off-ray", confidence=1.0, position_3d=Vector3(x=0.5, y=0.5, z=0.0)),
    ]

    target = RayTargetSelector().select(gesture, objects)

    assert target is not None
    assert target.id == "near"


def test_pointing_controller_updates_and_clears_world_relationships():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="target", label="target", confidence=1.0, position_3d=Vector3(x=1.0, y=0.0, z=0.0)))
    gesture = PointRecognizer().recognize([_hand().model_copy(update={"landmarks_3d": {"index_tip": Vector3(x=0.0, y=0.0, z=0.0)}, "wrist_position_3d": Vector3(x=-1.0, y=0.0, z=0.0)})])[0]
    controller = PointingController(world)

    controller.update([gesture])
    assert world.relationships_for("hand_1")[0].object_id == "target"
    controller.update([])
    assert world.relationships_for("hand_1") == []


def test_two_hand_scale_recognizer_emits_relative_3d_scale_factor():
    recognizer = TwoHandScaleRecognizer()
    first = _hand().model_copy(update={"id": "left", "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0)})
    second = _hand().model_copy(update={"id": "right", "palm_position_3d": Vector3(x=0.1, y=0.0, z=0.0)})

    assert recognizer.recognize([first, second]) == []
    gesture = recognizer.recognize([first, second.model_copy(update={"palm_position_3d": Vector3(x=0.2, y=0.0, z=0.0)})])[0]

    assert gesture.type == "two_hand_scale"
    assert gesture.parameters["scale_factor"] == pytest.approx(2.0)


def test_virtual_object_scale_controller_applies_a_bounded_3d_scale_gesture():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual", scale=1.0))
    gesture = TwoHandScaleRecognizer()
    first = _hand().model_copy(update={"id": "left", "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0)})
    second = _hand().model_copy(update={"id": "right", "palm_position_3d": Vector3(x=0.1, y=0.0, z=0.0)})
    gesture.recognize([first, second])
    scale_gesture = gesture.recognize([first, second.model_copy(update={"palm_position_3d": Vector3(x=0.2, y=0.0, z=0.0)})])[0]

    scaled = VirtualObjectScaleController(world).apply("virtual", scale_gesture)

    assert scaled.scale == pytest.approx(2.0)


def test_palm_twist_rotates_a_virtual_object_with_a_relative_quaternion():
    recognizer = PalmTwistRecognizer()
    hand = _hand().model_copy(update={"orientation_3d": (0.0, 0.0, 0.0, 1.0)})
    assert recognizer.recognize([hand]) == []
    gesture = recognizer.recognize([hand.model_copy(update={"orientation_3d": (0.0, 0.0, 1.0, 0.0)})])[0]
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual"))

    rotated = VirtualObjectRotationController(world).apply("virtual", gesture)

    assert rotated.rotation_3d == pytest.approx((0.0, 0.0, 1.0, 0.0))


def test_3d_interaction_runtime_publishes_pointing_and_grabs_virtual_objects():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual", position_3d=Vector3(x=0.1, y=0.0, z=0.0)))
    hand = _hand().model_copy(update={
        "landmarks_3d": {"thumb_tip": Vector3(x=0.0, y=0.0, z=0.0), "index_tip": Vector3(x=0.02, y=0.0, z=0.0)},
        "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0),
        "wrist_position_3d": Vector3(x=-1.0, y=0.0, z=0.0),
    })

    gestures = ThreeDInteractionRuntime(world).update([hand])

    assert {gesture.type for gesture in gestures} >= {"pinch", "point"}
    assert world.relationships_for("hand_1")[0].object_id == "virtual"
    assert ThreeDInteractionRuntime(world).engine.capabilities.true_3d_position


def test_3d_interaction_runtime_scales_the_object_grabbed_by_two_pinching_hands():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual", position_3d=Vector3(x=0.1, y=0.0, z=0.0)))
    runtime = ThreeDInteractionRuntime(world)

    def hand(hand_id: str, palm_x: float) -> HandState:
        return _hand().model_copy(
            update={
                "id": hand_id,
                "landmarks_3d": {"thumb_tip": Vector3(x=palm_x, y=0.0, z=0.0), "index_tip": Vector3(x=palm_x + 0.02, y=0.0, z=0.0)},
                "palm_position_3d": Vector3(x=palm_x, y=0.0, z=0.0),
            }
        )

    runtime.update([hand("left", 0.0), hand("right", 0.02)])
    runtime.update([hand("left", 0.0), hand("right", 0.04)])

    item = world.objects.get("virtual")
    assert item is not None
    assert item.scale == pytest.approx(2.0)


def test_two_hand_grab_keeps_constraint_until_the_last_hand_releases():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual", position_3d=Vector3(x=0.1, y=0.0, z=0.0)))
    engine = InteractionEngine(InteractionCapabilities.three_d())
    controller = ThreeDManipulationController(world, engine)

    def hand(hand_id: str, palm_x: float) -> HandState:
        return _hand().model_copy(update={"id": hand_id, "landmarks_3d": {"thumb_tip": Vector3(x=palm_x, y=0.0, z=0.0), "index_tip": Vector3(x=palm_x + 0.02, y=0.0, z=0.0)}, "palm_position_3d": Vector3(x=palm_x, y=0.0, z=0.0)})

    left = hand("left", 0.0)
    right = hand("right", 0.02)
    controller.update([left, right])
    controller.update([right])
    controller.update([right.model_copy(update={"palm_position_3d": Vector3(x=0.05, y=0.0, z=0.0)})])

    assert "virtual" in engine.constraints


def test_3d_interaction_runtime_rotates_the_object_grabbed_by_a_pinching_hand():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="virtual", label="virtual", confidence=1.0, entity_kind="virtual", position_3d=Vector3(x=0.1, y=0.0, z=0.0)))
    runtime = ThreeDInteractionRuntime(world)
    hand = _hand().model_copy(
        update={
            "landmarks_3d": {"thumb_tip": Vector3(x=0.0, y=0.0, z=0.0), "index_tip": Vector3(x=0.02, y=0.0, z=0.0)},
            "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0),
            "orientation_3d": (0.0, 0.0, 0.0, 1.0),
        }
    )

    runtime.update([hand])
    runtime.update([hand.model_copy(update={"orientation_3d": (0.0, 0.0, 1.0, 0.0)})])

    item = world.objects.get("virtual")
    assert item is not None
    assert item.rotation_3d == pytest.approx((0.0, 0.0, 1.0, 0.0))


def test_same_manipulation_api_supports_planar_and_3d_transforms():
    engine = InteractionEngine(InteractionCapabilities.rgb_only())
    actions: list[str] = []
    engine.add_listener(lambda action, object_id, pose: actions.append(f"{action}:{object_id}"))
    engine.grab("cube_1", "hand_1", ObjectTransform(position_2d=(0.1, 0.2)))
    engine.move("cube_1", ObjectTransform(position_2d=(0.3, 0.2)))
    engine.release("cube_1")
    assert actions == ["grab_start:cube_1", "grab_move:cube_1", "grab_end:cube_1"]
    assert engine.state == InteractionState.idle


def test_3d_pinch_grabs_moves_and_releases_a_virtual_object():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cube", label="cube", confidence=1.0, entity_kind="virtual", position_3d=Vector3(x=0.1, y=0.0, z=0.0)))
    engine = InteractionEngine(InteractionCapabilities.three_d())
    actions: list[str] = []
    engine.add_listener(lambda action, object_id, pose: actions.append(f"{action}:{object_id}"))
    controller = ThreeDManipulationController(world, engine)
    pinched = _hand(thumb_tip=(0.1, 0.1), index_tip=(0.1, 0.1)).model_copy(
        update={
            "landmarks_3d": {"thumb_tip": Vector3(x=0.0, y=0.0, z=0.0), "index_tip": Vector3(x=0.02, y=0.0, z=0.0)},
            "palm_position_3d": Vector3(x=0.0, y=0.0, z=0.0),
        }
    )

    controller.update([pinched])
    controller.update([pinched.model_copy(update={"palm_position_3d": Vector3(x=0.2, y=0.0, z=0.0)})])
    controller.update([])

    cube = world.objects.get("cube")
    assert cube is not None
    assert cube.position_3d is not None
    assert cube.position_3d.x == pytest.approx(0.3)
    assert actions == ["grab_start:cube", "grab_move:cube", "grab_end:cube"]


def test_multi_view_hand_triangulator_enriches_a_complete_hand_skeleton():
    intrinsics = {
        camera_id: CameraIntrinsics(camera_id=camera_id, image_size=(1, 1), matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], reprojection_error_px=0.0)
        for camera_id in ("camera-1", "camera-2")
    }
    extrinsics = {
        "camera-1": CameraExtrinsics(camera_id="camera-1", camera_to_world_matrix=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        "camera-2": CameraExtrinsics(camera_id="camera-2", camera_to_world_matrix=[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
    }
    first = _hand()
    second = first.model_copy(update={"id": "hand_2", "landmarks_2d": {joint: (-0.2, 0.0) for joint in REQUIRED_HAND_JOINTS}})

    hand = MultiViewHandTriangulator(MultiViewTriangulator(intrinsics, extrinsics), {"camera-1": (1, 1), "camera-2": (1, 1)}).triangulate({"camera-1": first, "camera-2": second})

    assert hand.has_3d
    assert hand.wrist_position_3d is not None
    assert hand.wrist_position_3d.z == pytest.approx(5.0)


# Association used to be a handedness-label match and is now geometric, so it needs a
# calibrated pair of cameras and hands projected into both of them to say anything at all:
# `tests/test_stage5_9_association.py` is where it is asserted, including the two ways the
# label match failed on a real desk.
