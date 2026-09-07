"""Stage 5.9 Task 3: hand-local metres, and the invariant that keeps them out of the world.

`HandState.landmarks_metric` is MediaPipe's `hand_world_landmarks`: metres, origin at the
hand's approximate geometric centre. One camera produces it, which is what makes it worth
having — a pinch aperture in real millimetres and a fingertip direction, on every desk in this
repository, none of which has two calibrated cameras.

It is also the most dangerous field added in this stage. `landmarks_metric` and
`landmarks_3d` are both `dict[str, Vector3]` in metres, so assigning one to the other raises
nothing, type-checks clean, and puts a coordinate measured from the middle of somebody's hand
into a hit-test against the desk. The answer would be a plausible number in the right units
about the wrong place. So the invariant is asserted two ways: behaviourally, that a hand with
a metric skeleton and no triangulation still reports `has_3d is False`; and by reading the
source of every module under `core/`, `providers/`, `apps/` and `devices/` for an assignment
between the two names, with `ast` — the way this repository's architecture tests read source,
because grep reads a docstring as code.

No module this repository's edition builder leaves out of an artefact is named anywhere in
this file, and neither is the builder itself: it prunes any shipped test that mentions an
absent module, to a fixed point, so one such name would delete this file from every artefact
and take the invariant with it.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path

import pytest

from core.interaction.gestures.pinch import PinchRecognizer
from core.interaction.gestures.point import PointRecognizer
from core.interaction.models import REQUIRED_HAND_JOINTS, Handedness, HandState
from core.world.models import Vector3
from providers.vision.hands_tasks import JOINT_NAMES, hand_states_from_result

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCANNED_PACKAGES = ("core", "providers", "apps/spatial_server", "devices")


@dataclass(frozen=True)
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FakeResult:
    hand_landmarks: list[list[FakeLandmark]]
    hand_world_landmarks: list[list[FakeLandmark]] = field(default_factory=list)
    handedness: list[list[object]] = field(default_factory=list)
    gestures: list[list[object]] = field(default_factory=list)


def image_skeleton() -> list[FakeLandmark]:
    return [FakeLandmark(x=0.4 + 0.002 * index, y=0.5) for index in range(len(JOINT_NAMES))]


def metric_skeleton(*, thumb_index_gap_m: float = 0.018) -> list[FakeLandmark]:
    """A hand-local skeleton with a stated thumb-to-index gap along x.

    Everything sits at the origin except the two fingertips, so the aperture the recognizer
    reports is an input to the test rather than an emergent property of 21 fabricated points.
    """
    points = {name: FakeLandmark(x=0.0, y=0.0, z=0.0) for name in JOINT_NAMES}
    points["thumb_tip"] = FakeLandmark(x=-thumb_index_gap_m / 2, y=0.0, z=0.0)
    points["index_tip"] = FakeLandmark(x=thumb_index_gap_m / 2, y=0.0, z=0.0)
    # Wrist below the fingertips in hand-local y, so wrist→index_tip is a direction and not
    # the zero vector.
    points["wrist"] = FakeLandmark(x=0.0, y=0.08, z=0.0)
    return [points[name] for name in JOINT_NAMES]


def metric_hand(*, thumb_index_gap_m: float = 0.018) -> HandState:
    (hand,) = hand_states_from_result(
        FakeResult(
            hand_landmarks=[image_skeleton()],
            hand_world_landmarks=[metric_skeleton(thumb_index_gap_m=thumb_index_gap_m)],
        ),
        mirrored=True,
        gesture_threshold=0.5,
    )
    return hand


def flat_hand() -> HandState:
    """A legacy-path hand: image landmarks only, no metric skeleton and no 3D."""
    return HandState(
        id="hand_001",
        landmarks_2d={joint: (0.5, 0.5) for joint in REQUIRED_HAND_JOINTS}
        | {"thumb_tip": (0.40, 0.5), "index_tip": (0.46, 0.5)},
        palm_position_2d=(0.5, 0.5),
        handedness=Handedness.right,
        confidence=0.9,
    )


def triangulated_hand(*, aperture_m: float = 0.02) -> HandState:
    """A world-frame hand, the way `MultiViewHandTriangulator` returns one."""
    world = {joint: Vector3(x=0.30, y=0.20, z=0.0) for joint in REQUIRED_HAND_JOINTS}
    world["thumb_tip"] = Vector3(x=0.30, y=0.20, z=0.0)
    world["index_tip"] = Vector3(x=0.30 + aperture_m, y=0.20, z=0.0)
    return flat_hand().model_copy(
        update={
            "landmarks_3d": world,
            "wrist_position_3d": Vector3(x=0.28, y=0.20, z=0.0),
            "palm_position_3d": Vector3(x=0.29, y=0.20, z=0.0),
        }
    )


# --- The invariant. ------------------------------------------------------------


def test_a_metric_skeleton_does_not_make_a_hand_3d() -> None:
    """**The test that matters.** One camera, a full metric skeleton, and still no 3D."""
    hand = metric_hand()
    # Paired positive: the metric skeleton really is there, so `has_3d` is answering about a
    # hand that has one — not about an empty `HandState`.
    assert hand.landmarks_metric is not None
    assert set(hand.landmarks_metric) == set(JOINT_NAMES)
    assert hand.landmarks_3d is None
    assert hand.palm_position_3d is None
    assert hand.has_3d is False
    # And with a palm position arriving from some other path — fusion, or a hand that was
    # triangulated a frame ago — a metric skeleton still cannot complete `has_3d`. Without
    # this line the assertion above survives `has_3d` being widened to read the metric field,
    # because the missing `palm_position_3d` would keep answering False for the wrong reason.
    assert hand.model_copy(update={"palm_position_3d": Vector3(x=0.3, y=0.2, z=0.0)}).has_3d is False
    # And triangulation is what changes the answer, so False above is a state and not a
    # property of `HandState`.
    assert triangulated_hand().has_3d is True


def test_the_metric_skeleton_carries_the_numbers_the_bundle_gave() -> None:
    hand = metric_hand(thumb_index_gap_m=0.018)
    assert hand.landmarks_metric is not None
    assert hand.landmarks_metric["thumb_tip"].x == pytest.approx(-0.009)
    assert hand.landmarks_metric["index_tip"].x == pytest.approx(0.009)
    assert hand.landmarks_metric["wrist"].y == pytest.approx(0.08)


def test_a_bundle_that_returned_no_world_landmarks_leaves_the_field_none() -> None:
    """`None`, not an empty dict: "no metric skeleton" must not read as one with no joints."""
    (hand,) = hand_states_from_result(
        FakeResult(hand_landmarks=[image_skeleton()]), mirrored=True, gesture_threshold=0.5
    )
    assert hand.landmarks_metric is None
    # Paired positive: the hand itself mapped fine, so the absence is the world landmarks'.
    assert set(hand.landmarks_2d) == set(JOINT_NAMES)


def test_has_3d_does_not_read_the_metric_field() -> None:
    """Read from the source of the property, so widening it later fails here."""
    # `HandState.has_3d` is a `property` object on the class; mypy types the attribute as the
    # bound method it becomes on an instance, hence the assertion rather than an ignore.
    descriptor = inspect.getattr_static(HandState, "has_3d")
    assert isinstance(descriptor, property) and descriptor.fget is not None
    source = inspect.getsource(descriptor.fget)
    assert "landmarks_metric" not in source
    # Paired positive: this really is the property's body and not an empty string.
    assert "landmarks_3d" in source and "palm_position_3d" in source


def scanned_modules() -> list[Path]:
    return sorted(
        path
        for package in SCANNED_PACKAGES
        for path in (REPOSITORY_ROOT / package).rglob("*.py")
    )


@dataclass
class Write:
    """One assignment to a landmark field, and the source text of what it was given."""

    module: Path
    target: str
    value: str


def landmark_writes() -> list[Write]:
    """Every assignment to `landmarks_3d` or `landmarks_metric` in the scanned packages.

    Covers three shapes, because there are three ways to write one of these fields: a plain
    assignment, a keyword argument, and a string key in a dict — which is how
    `model_copy(update={...})` does it, and how a frozen model is *always* written.
    """
    writes: list[Write] = []
    fields = ("landmarks_3d", "landmarks_metric")
    for module in scanned_modules():
        tree = ast.parse(module.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    name = target.attr if isinstance(target, ast.Attribute) else None
                    if name in fields:
                        writes.append(Write(module, str(name), ast.dump(node.value)))
            elif isinstance(node, ast.keyword) and node.arg in fields:
                writes.append(Write(module, str(node.arg), ast.dump(node.value)))
            elif isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if isinstance(key, ast.Constant) and key.value in fields:
                        writes.append(Write(module, str(key.value), ast.dump(value)))
    return writes


def test_no_module_writes_one_landmark_frame_from_the_other() -> None:
    """Hand-local metres never become world metres, or the reverse, by assignment.

    Both directions, because the reverse is just as wrong and just as silent: writing a
    triangulated world skeleton into `landmarks_metric` would have a pinch recognizer report
    an aperture of 300 mm because that is how far the hand is from the desk's origin.
    """
    crossings = [
        write
        for write in landmark_writes()
        if ("landmarks_metric" in write.value) is (write.target == "landmarks_3d")
        and ("landmarks_3d" in write.value or "landmarks_metric" in write.value)
    ]
    assert crossings == []


def test_the_source_scan_actually_found_both_fields_being_written() -> None:
    """The paired positive for the walk above: a mistyped path would satisfy it silently."""
    writes = landmark_writes()
    targets = [write.target for write in writes]
    assert targets.count("landmarks_3d") >= 2
    assert targets.count("landmarks_metric") >= 1
    modules = {write.module.name for write in writes}
    assert {"hand_triangulation.py", "hands_tasks.py"} <= modules


# --- What one camera can now report. -------------------------------------------


def test_a_metric_pinch_is_reported_in_millimetres() -> None:
    """18 mm across, from one camera, on a hand with no 3D at all."""
    (gesture,) = PinchRecognizer().recognize([metric_hand(thumb_index_gap_m=0.018)])
    assert gesture.parameters["dimension"] == "metric"
    assert float(gesture.parameters["distance_mm"]) == pytest.approx(18.0)
    # No world position, because this frame's origin is the hand.
    assert gesture.position_3d is None
    # And a place on the image, so a caller is not left with nothing to point at.
    assert gesture.position_2d is not None


def test_a_wider_metric_pinch_reads_wider() -> None:
    """Two apertures, two answers — the mm figure is a measurement, not a constant."""
    narrow, wide = (
        PinchRecognizer().recognize([metric_hand(thumb_index_gap_m=gap)])[0]
        for gap in (0.012, 0.055)
    )
    assert float(narrow.parameters["distance_mm"]) == pytest.approx(12.0)
    assert float(wide.parameters["distance_mm"]) == pytest.approx(55.0)


def test_the_world_frame_branch_still_wins_when_a_hand_has_both() -> None:
    """A triangulated hand that also carries a metric skeleton is judged in the world.

    The metric branch is a fallback for one camera, not a replacement: only the world-frame
    answer knows *where* the pinch was, which is what `ThreeDManipulationController` acts on.
    """
    hand = triangulated_hand(aperture_m=0.02).model_copy(
        update={"landmarks_metric": metric_hand().landmarks_metric}
    )
    (gesture,) = PinchRecognizer().recognize([hand])
    assert gesture.parameters["dimension"] == "3d"
    assert float(gesture.parameters["distance"]) == pytest.approx(0.02)
    assert "distance_mm" not in gesture.parameters
    assert gesture.position_3d is not None


def test_a_legacy_hand_still_falls_through_to_normalized_image_units() -> None:
    """The default backend produces no metric skeleton, so this branch has to stay."""
    (gesture,) = PinchRecognizer().recognize([flat_hand()])
    assert gesture.parameters["dimension"] == "2d"
    assert float(gesture.parameters["distance"]) == pytest.approx(0.06)


def test_one_camera_can_now_report_a_pointing_direction() -> None:
    """The defect: a single-camera desk produced no `point` gesture at all.

    The fabricated hand puts its index tip 9 mm along +x and 80 mm along -y from its wrist,
    so a *unit* direction is (0.009, -0.08, 0) / 0.0805. Both components asserted: a
    normalization that dropped the divide would leave x at 0.009 and y at -0.08.
    """
    (gesture,) = PointRecognizer().recognize([metric_hand()])
    assert gesture.parameters["dimension"] == "metric"
    assert float(gesture.parameters["direction_x"]) == pytest.approx(0.009 / hypot(0.009, 0.08))
    assert float(gesture.parameters["direction_y"]) == pytest.approx(-0.08 / hypot(0.009, 0.08))
    assert float(gesture.parameters["direction_z"]) == pytest.approx(0.0)
    # A direction and no place: combining the two is Task 4, at the edge, with a homography.
    assert gesture.position_3d is None
    assert gesture.position_2d is not None


def test_pointing_still_prefers_the_world_frame() -> None:
    hand = triangulated_hand().model_copy(
        update={"landmarks_metric": metric_hand().landmarks_metric}
    )
    (gesture,) = PointRecognizer().recognize([hand])
    assert gesture.parameters["dimension"] == "3d"
    assert gesture.position_3d is not None


def test_a_hand_with_neither_frame_points_nowhere() -> None:
    """Not a zero direction, and not a guess: no gesture."""
    assert PointRecognizer().recognize([flat_hand()]) == []


def test_a_metric_skeleton_with_a_closed_hand_points_nowhere() -> None:
    """Wrist and fingertip at the same hand-local point is no direction, so nothing is said."""
    hand = metric_hand()
    assert hand.landmarks_metric is not None
    collapsed = dict(hand.landmarks_metric)
    collapsed["wrist"] = collapsed["index_tip"]
    assert PointRecognizer().recognize([hand.model_copy(update={"landmarks_metric": collapsed})]) == []
    # Paired positive: the same hand un-collapsed does report a direction.
    assert PointRecognizer().recognize([hand]) != []
