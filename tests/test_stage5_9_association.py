"""Stage 5.9 Task 5: which camera's hand is which other camera's hand, by geometry.

Defect 6 was a label match. Hands were bucketed by handedness and a bucket was dropped
unless it held exactly one hand per camera, which fails two ways that both happen on a real
desk, and both are asserted here:

* **Two people.** A camera that sees two left hands has an ambiguous left bucket, so the old
  rule dropped it — for everybody, including the person whose hands were never in doubt.
* **A mirrored camera beside an unmirrored one.** MediaPipe labels handedness *assuming* a
  mirrored frame, so with labels as the only cue a real left hand in camera A pairs with a
  real right hand in camera B. Triangulating two rays that do not meet only fails when they
  are parallel, so the result is a confident world point floating between two real hands.

Every hand in this file is built by placing a skeleton in world metres and projecting it
through the real `MultiViewTriangulator.project_to_pixel`, so the pixels the associator reads
are the pixels two calibrated cameras would actually have produced. Nothing is approximated
into place: the tests below assert *which* hand paired with which, and a test that only
counted groups would pass on a cross-pairing.

Two cameras, 0.30 m apart along x, both looking down +z with fx=fy=1000 and a centre at
(640, 360) in a 1280x720 frame.
"""

from __future__ import annotations

import inspect

import pytest

from apps.spatial_server import perception as perception_module
from core.calibration.models import CameraExtrinsics, CameraIntrinsics
from core.interaction.hand_association import MultiViewHandAssociator
from core.interaction.hand_triangulation import MultiViewHandTriangulator
from core.interaction.models import REQUIRED_HAND_JOINTS, Handedness, HandState
from core.perception.fusion.multicam import MultiCameraHandFusion
from core.perception.fusion.triangulation import MultiViewTriangulator
from core.world.models import Vector3

RESOLUTION = (1280, 720)
BASELINE_M = 0.30
CAMERAS = ("camera-1", "camera-2")
# Wrist to middle fingertip. Inside the associator's 0.10-0.30 m band, and close to the
# anatomical 0.19 m, so a rejection in these tests is about the pairing and not the hand.
SPAN_M = 0.19


def intrinsics(camera_id: str) -> CameraIntrinsics:
    return CameraIntrinsics(
        camera_id=camera_id,
        image_size=RESOLUTION,
        matrix=[[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]],
        reprojection_error_px=0.0,
    )


def extrinsics(camera_id: str, x_offset_m: float) -> CameraExtrinsics:
    return CameraExtrinsics(
        camera_id=camera_id,
        camera_to_world_matrix=[
            [1.0, 0.0, 0.0, x_offset_m],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def geometry() -> MultiViewHandTriangulator:
    return MultiViewHandTriangulator(
        MultiViewTriangulator(
            {camera_id: intrinsics(camera_id) for camera_id in CAMERAS},
            {"camera-1": extrinsics("camera-1", 0.0), "camera-2": extrinsics("camera-2", BASELINE_M)},
        ),
        dict.fromkeys(CAMERAS, RESOLUTION),
    )


def skeleton_at(wrist: Vector3, *, span_m: float = SPAN_M) -> dict[str, Vector3]:
    """A hand in world metres: every joint on the wrist, the middle fingertip `span_m` along.

    A hand is a span and a position as far as the two gates are concerned, and collapsing the
    rest onto the wrist is what makes the span in each test the number written in it.
    """
    landmarks = {joint: wrist for joint in REQUIRED_HAND_JOINTS}
    landmarks["middle_tip"] = Vector3(x=wrist.x, y=wrist.y + span_m, z=wrist.z)
    return landmarks


def normalized(camera_id: str, point: Vector3, projector: MultiViewTriangulator) -> tuple[float, float]:
    """A world point as this camera's detector would report it: normalized to the frame."""
    pixel = projector.project_to_pixel(camera_id, point)
    return pixel[0] / RESOLUTION[0], pixel[1] / RESOLUTION[1]


def seen_by(
    camera_id: str,
    landmarks_3d: dict[str, Vector3],
    *,
    hand_id: str,
    handedness: Handedness = Handedness.unknown,
    gesture: str | None = None,
    metric_span_m: float | None = None,
) -> HandState:
    """What one camera's detector would report for a hand really standing there."""
    landmarks_2d = {
        joint: normalized(camera_id, point, geometry().triangulator)
        for joint, point in landmarks_3d.items()
    }
    metric = None
    if metric_span_m is not None:
        metric = {joint: Vector3(x=0.0, y=0.0, z=0.0) for joint in REQUIRED_HAND_JOINTS}
        metric["middle_tip"] = Vector3(x=0.0, y=metric_span_m, z=0.0)
    return HandState(
        id=hand_id,
        landmarks_2d=landmarks_2d,
        palm_position_2d=landmarks_2d["wrist"],
        landmarks_metric=metric,
        handedness=handedness,
        gesture_category=gesture,
        confidence=0.9,
    )


def wrist_pixel_of(group: dict[str, HandState], camera_id: str) -> tuple[float, float]:
    return geometry().pixel_of(camera_id, group[camera_id], "wrist")


def paired_wrists(groups: list[dict[str, HandState]]) -> set[tuple[int, int]]:
    """Each group as the rounded x pixel each camera saw its wrist at.

    Pixels rather than ids: an id says which detection was paired, and rounded pixels say
    whether the two detections were looking at the same physical hand, which is the question.
    """
    return {
        (round(wrist_pixel_of(group, "camera-1")[0]), round(wrist_pixel_of(group, "camera-2")[0]))
        for group in groups
    }


# --- Defect 6, first half: more than one hand wearing the same label. -----------


def test_two_people_at_one_desk_all_four_hands_associate() -> None:
    """Two left hands in one image used to void the left bucket for everybody.

    Four hands at four places, so there are 16 candidate pairings and only 4 correct ones.
    The assertion is which wrists were paired, not that four groups came back.

    Camera 2 reports the two people the other way round, which matters: with both cameras
    listing the hands in one order, detection order alone produces the correct answer for the
    wrong reason. Swapped, the hand at each index is the *other person's hand with the same
    handedness label* — so neither the index nor the label can pair them and only geometry
    can.
    """
    hands = {
        "alice-left": Vector3(x=-0.20, y=0.0, z=1.0),
        "alice-right": Vector3(x=-0.05, y=0.0, z=1.0),
        "bob-left": Vector3(x=0.35, y=0.0, z=1.0),
        "bob-right": Vector3(x=0.50, y=0.0, z=1.0),
    }
    labels = {
        "alice-left": Handedness.left,
        "alice-right": Handedness.right,
        "bob-left": Handedness.left,
        "bob-right": Handedness.right,
    }
    associator = MultiViewHandAssociator()

    def detections(camera_id: str) -> list[HandState]:
        seen = [
            seen_by(camera_id, skeleton_at(wrist), hand_id=f"{camera_id}:{name}", handedness=labels[name])
            for name, wrist in hands.items()
        ]
        # Camera 2 lists the two people the other way round, so detection order pairs each of
        # Alice's hands with Bob's hand *wearing the same label*. Neither the index nor the
        # label can produce the right answer; only the geometry can.
        return seen if camera_id == "camera-1" else seen[2:] + seen[:2]

    groups = associator.associate({camera_id: detections(camera_id) for camera_id in CAMERAS}, geometry())

    expected = {
        (
            round(geometry().triangulator.project_to_pixel("camera-1", wrist)[0]),
            round(geometry().triangulator.project_to_pixel("camera-2", wrist)[0]),
        )
        for wrist in hands.values()
    }
    assert len(expected) == 4
    assert paired_wrists(groups) == expected
    assert all(set(group) == set(CAMERAS) for group in groups)


# --- Defect 6, second half: one camera mirrored, one not. ----------------------


def test_a_mirrored_camera_beside_an_unmirrored_one_still_pairs_by_position() -> None:
    """Camera 2 reports every label inverted, and the pairing is unaffected.

    Two hands 0.15 m apart, each labelled `left` in camera 1 and `right` in camera 2 — the
    exact input that used to cross-pair. Both groups here disagree about handedness, which is
    asserted, so this cannot pass by the labels having quietly agreed.
    """
    wrists = [Vector3(x=-0.10, y=0.0, z=1.0), Vector3(x=0.05, y=0.0, z=1.0)]
    hands_by_camera = {
        "camera-1": [
            seen_by("camera-1", skeleton_at(wrist), hand_id=f"c1-{index}", handedness=Handedness.left)
            for index, wrist in enumerate(wrists)
        ],
        # Reversed, for the same reason the two-people test reverses: detection order must not
        # be able to produce the right pairing by itself.
        "camera-2": [
            seen_by("camera-2", skeleton_at(wrist), hand_id=f"c2-{index}", handedness=Handedness.right)
            for index, wrist in reversed(list(enumerate(wrists)))
        ],
    }

    groups = MultiViewHandAssociator().associate(hands_by_camera, geometry())

    expected = {
        (
            round(geometry().triangulator.project_to_pixel("camera-1", wrist)[0]),
            round(geometry().triangulator.project_to_pixel("camera-2", wrist)[0]),
        )
        for wrist in wrists
    }
    assert len(expected) == 2
    assert paired_wrists(groups) == expected
    assert all(
        group["camera-1"].handedness is not group["camera-2"].handedness for group in groups
    )


def test_the_cross_pairing_those_two_hands_offer_is_refused_outright() -> None:
    """The other side of the same input: swapping the two views is not merely costlier.

    Correct pairings are priced, the two cross pairings return `None`, and the counter says
    which gate refused them rather than leaving "no candidates" and "two phantoms rejected"
    looking the same.
    """
    near, far = Vector3(x=-0.10, y=0.0, z=1.0), Vector3(x=0.05, y=0.0, z=1.0)
    first = seen_by("camera-1", skeleton_at(near), hand_id="c1-near")
    second = seen_by("camera-2", skeleton_at(far), hand_id="c2-far")
    associator = MultiViewHandAssociator()

    cost = associator.cost({"camera-1": first, "camera-2": second}, geometry())

    assert cost is None
    assert associator.rejected["span"] == 1
    assert associator.rejected["reprojection"] == 0
    # Paired positive: the correct pairing of the same two hands is a real number.
    correct = associator.cost(
        {"camera-1": first, "camera-2": seen_by("camera-2", skeleton_at(near), hand_id="c2-near")},
        geometry(),
    )
    assert correct is not None and 0.0 <= correct < 1.0


# --- The two hard gates. -------------------------------------------------------


def test_a_pairing_whose_hand_is_the_wrong_size_is_refused() -> None:
    """A phantom's span is nothing like a hand's, and one distance rejects it."""
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()
    views = {
        camera_id: seen_by(camera_id, skeleton_at(wrist, span_m=0.02), hand_id=camera_id)
        for camera_id in CAMERAS
    }

    assert associator.cost(views, geometry()) is None
    assert associator.rejected["span"] == 1
    # And the same at the other end of the band, so the check is a band and not a floor.
    assert (
        associator.cost(
            {
                camera_id: seen_by(camera_id, skeleton_at(wrist, span_m=0.60), hand_id=camera_id)
                for camera_id in CAMERAS
            },
            geometry(),
        )
        is None
    )
    assert associator.rejected["span"] == 2
    # Paired positive: a hand-sized hand at the same place is priced.
    priced = associator.cost(
        {camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id) for camera_id in CAMERAS},
        geometry(),
    )
    assert priced is not None and 0.0 <= priced < 1.0


def test_a_pairing_whose_rays_do_not_meet_is_refused() -> None:
    """The epipolar test, as the residual it is.

    The baseline is along x, so two views disagreeing about the wrist's *y* cannot both be
    looking at one point however the triangulation is solved. The camera-2 hand here is
    shifted 0.20 m in y — one hand's length — and its span is unchanged, so the span gate has
    nothing to say and only the reprojection gate can refuse it.
    """
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()
    views = {
        "camera-1": seen_by("camera-1", skeleton_at(wrist), hand_id="c1"),
        "camera-2": seen_by(
            "camera-2", skeleton_at(Vector3(x=wrist.x, y=0.20, z=1.0)), hand_id="c2"
        ),
    }

    assert associator.cost(views, geometry()) is None
    assert associator.rejected["reprojection"] == 1
    assert associator.rejected["span"] == 0
    # Paired positive: the same pairing with the y disagreement removed is priced.
    agreed = associator.cost(
        {camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id) for camera_id in CAMERAS},
        geometry(),
    )
    assert agreed is not None and 0.0 <= agreed < 1.0


def test_a_camera_the_geometry_has_no_calibration_for_is_not_a_number() -> None:
    """`ungeometric`, counted apart: nothing was measured, so nothing was rejected."""
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    views = {
        camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id) for camera_id in CAMERAS
    }
    uncalibrated = MultiViewHandTriangulator(
        MultiViewTriangulator({"camera-1": intrinsics("camera-1")}, {}), dict.fromkeys(CAMERAS, RESOLUTION)
    )
    associator = MultiViewHandAssociator()

    assert associator.cost(views, uncalibrated) is None
    assert associator.rejected["ungeometric"] == 1
    assert associator.associate({camera_id: [views[camera_id]] for camera_id in CAMERAS}, uncalibrated) == []
    # Paired positive: the same views against calibrated geometry price and associate.
    assert associator.cost(views, geometry()) is not None


# --- Handedness, gesture and shape as weights rather than gates. ---------------


def test_disagreeing_handedness_costs_more_but_is_not_refused() -> None:
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()
    agreeing = associator.cost(
        {
            camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id, handedness=Handedness.left)
            for camera_id in CAMERAS
        },
        geometry(),
    )
    disagreeing = associator.cost(
        {
            "camera-1": seen_by("camera-1", skeleton_at(wrist), hand_id="c1", handedness=Handedness.left),
            "camera-2": seen_by("camera-2", skeleton_at(wrist), hand_id="c2", handedness=Handedness.right),
        },
        geometry(),
    )

    assert agreeing is not None and disagreeing is not None
    assert disagreeing - agreeing == pytest.approx(associator.handedness_disagreement_px)


def test_an_unknown_label_disagrees_with_nothing() -> None:
    """The legacy backend can report `unknown`, and an absent label must not be a penalty."""
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()
    unlabelled = associator.cost(
        {camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id) for camera_id in CAMERAS},
        geometry(),
    )
    one_labelled = associator.cost(
        {
            "camera-1": seen_by("camera-1", skeleton_at(wrist), hand_id="c1", handedness=Handedness.left),
            "camera-2": seen_by("camera-2", skeleton_at(wrist), hand_id="c2"),
        },
        geometry(),
    )

    assert unlabelled is not None and one_labelled is not None
    assert one_labelled == pytest.approx(unlabelled)


def test_disagreeing_gesture_categories_cost_more() -> None:
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()
    agreeing = associator.cost(
        {
            camera_id: seen_by(camera_id, skeleton_at(wrist), hand_id=camera_id, gesture="Open_Palm")
            for camera_id in CAMERAS
        },
        geometry(),
    )
    disagreeing = associator.cost(
        {
            "camera-1": seen_by("camera-1", skeleton_at(wrist), hand_id="c1", gesture="Open_Palm"),
            "camera-2": seen_by("camera-2", skeleton_at(wrist), hand_id="c2", gesture="Closed_Fist"),
        },
        geometry(),
    )

    assert agreeing is not None and disagreeing is not None
    assert disagreeing - agreeing == pytest.approx(associator.gesture_disagreement_px)


def test_two_differently_shaped_metric_skeletons_cost_more_than_two_alike() -> None:
    """The Tasks API's own contribution: a hand's shape, compared without its pose.

    Both views are of the same place, so geometry cannot separate them; the only difference is
    that one pairing's two hands measure 0.19 m from wrist to middle tip and the other's
    disagree by 0.06 m. And a view with no metric skeleton — the legacy backend — costs the
    same as two that agree, because an absent measurement is not evidence of a mismatch.
    """
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    associator = MultiViewHandAssociator()

    def cost_for(first_span: float | None, second_span: float | None) -> float:
        cost = associator.cost(
            {
                "camera-1": seen_by("camera-1", skeleton_at(wrist), hand_id="c1", metric_span_m=first_span),
                "camera-2": seen_by("camera-2", skeleton_at(wrist), hand_id="c2", metric_span_m=second_span),
            },
            geometry(),
        )
        assert cost is not None
        return cost

    alike = cost_for(0.19, 0.19)
    unalike = cost_for(0.19, 0.25)
    # 0.06 m of disagreement over 21 joints, of which only `middle_tip` differs.
    assert unalike - alike == pytest.approx(associator.shape_scale_px_per_m * 0.06 / len(REQUIRED_HAND_JOINTS))
    assert cost_for(0.19, None) == pytest.approx(alike)
    assert cost_for(None, None) == pytest.approx(alike)


# --- Assignment: no detection used twice, a third camera welcome. --------------


def test_one_hand_cannot_pair_with_two_hands_from_the_same_camera() -> None:
    """Two detections of one hand in camera 2 — a duplicate box — must not both pair.

    Both candidates are geometrically fine, so this asserts the assignment and not a gate:
    the cheaper one wins and the other is left out entirely.
    """
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    nudged = Vector3(x=0.004, y=0.0, z=1.0)
    groups = MultiViewHandAssociator().associate(
        {
            "camera-1": [seen_by("camera-1", skeleton_at(wrist), hand_id="c1")],
            "camera-2": [
                seen_by("camera-2", skeleton_at(nudged), hand_id="c2-duplicate"),
                seen_by("camera-2", skeleton_at(wrist), hand_id="c2-exact"),
            ],
        },
        geometry(),
    )

    assert [sorted(group) for group in groups] == [list(CAMERAS)]
    assert groups[0]["camera-2"].id == "c2-exact"


def test_a_third_camera_joins_the_group_rather_than_starting_one() -> None:
    wrist = Vector3(x=0.0, y=0.0, z=1.0)
    third = "camera-3"
    triangulator = MultiViewTriangulator(
        {camera_id: intrinsics(camera_id) for camera_id in (*CAMERAS, third)},
        {
            "camera-1": extrinsics("camera-1", 0.0),
            "camera-2": extrinsics("camera-2", BASELINE_M),
            third: extrinsics(third, 2 * BASELINE_M),
        },
    )
    wide = MultiViewHandTriangulator(triangulator, dict.fromkeys((*CAMERAS, third), RESOLUTION))
    landmarks_2d = {
        camera_id: {
            joint: normalized(camera_id, point, triangulator)
            for joint, point in skeleton_at(wrist).items()
        }
        for camera_id in (*CAMERAS, third)
    }

    groups = MultiViewHandAssociator().associate(
        {
            camera_id: [
                HandState(
                    id=camera_id,
                    landmarks_2d=landmarks_2d[camera_id],
                    palm_position_2d=landmarks_2d[camera_id]["wrist"],
                    confidence=0.9,
                )
            ]
            for camera_id in (*CAMERAS, third)
        },
        wide,
    )

    assert len(groups) == 1
    assert sorted(groups[0]) == ["camera-1", "camera-2", "camera-3"]


def test_a_lone_camera_associates_nothing_and_rejects_nothing() -> None:
    """One camera has no pairings to price, which is not the same as refusing any."""
    associator = MultiViewHandAssociator()
    hand = seen_by("camera-1", skeleton_at(Vector3(x=0.0, y=0.0, z=1.0)), hand_id="c1")

    assert associator.associate({"camera-1": [hand]}, geometry()) == []
    assert associator.rejected == {"ungeometric": 0, "reprojection": 0, "span": 0}


def test_the_gates_are_settings_and_are_checked() -> None:
    with pytest.raises(ValueError, match="reprojection"):
        MultiViewHandAssociator(max_reprojection_error_px=0.0)
    with pytest.raises(ValueError, match="span"):
        MultiViewHandAssociator(min_span_m=0.30, max_span_m=0.10)
    # Paired positive: a coherent band constructs and lands on the attributes the gates read.
    associator = MultiViewHandAssociator(max_reprojection_error_px=4.0, min_span_m=0.14, max_span_m=0.24)
    assert (associator.max_reprojection_error_px, associator.min_span_m, associator.max_span_m) == (4.0, 0.14, 0.24)


# --- Defect 5: fusion was handed hands it can never fuse. ----------------------


def test_fusion_only_ever_considers_hands_that_carry_a_world_frame() -> None:
    """`MultiCameraHandFusion.fuse` returned `[]` on every frame of every desk.

    It filters to hands carrying `wrist_position_3d` *and* `landmarks_3d`, and the perception
    loop handed it the raw 2D detections, where neither is ever set — so the stable
    across-frame ids it exists to issue were never issued once. Both halves are asserted here:
    the detections fuse to nothing, and the triangulated hand fuses to one hand that keeps its
    id on the next frame.
    """
    detections = {
        camera_id: seen_by(camera_id, skeleton_at(Vector3(x=0.0, y=0.0, z=1.0)), hand_id=camera_id)
        for camera_id in CAMERAS
    }
    fusion = MultiCameraHandFusion()

    assert fusion.fuse(list(detections.values())) == []
    triangulated = geometry().triangulate(detections)
    first = fusion.fuse([triangulated])
    assert len(first) == 1
    assert first[0].has_3d
    # A second frame of the same hand is the same hand, which is the whole point of fusing.
    second = fusion.fuse([triangulated])
    assert len(second) == 1
    assert second[0].id == first[0].id


def test_the_perception_loop_fuses_the_triangulated_hands_and_not_the_detections() -> None:
    """The call site itself, read as text, because the defect was one argument.

    A behavioural version needs two calibrated cameras on a `ServerContext`, which is a rig
    this suite does not have; what it would catch is exactly this one substitution.
    """
    source = inspect.getsource(perception_module)
    assert "fuse(triangulated_hands)" in source
    assert "fuse(detected_hands)" not in source
