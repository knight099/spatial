"""Stage 5.9 Task 6: the person at the desk, decimated, and whose hands are whose.

The question this task had to answer first was how many people stand at one station, and the
answer is **one** — `core/verify/` records one unit at a time at one bench, and a procedure is
authored for whoever is in front of it. So the pose provider is MediaPipe's single-person
`HolisticLandmarker`, `BodyRegistry` holds one body, and the multi-person path that
`YOLOPoseDetector` existed for was deleted rather than wired up. That deletion is asserted
here: dead code that stays dead reads as capability.

Nothing in this file imports MediaPipe or touches a bundle. `body_state_from_result` is pure,
so the mapping is tested over fabricated results, and the decimation is tested by counting the
cycles a stand-in provider actually ran.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apps.spatial_server import vision_runtime
from core.config import settings
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.world.bodies import OPERATOR_ID, POSE_WRISTS, BodyRegistry, BodyState, attach_hands
from core.world.models import Vector3
from core.world.world import SpatialWorld
from devices.sensors.base import Observation
from providers.vision import holistic as holistic_module
from providers.vision.holistic import (
    POSE_LANDMARK_NAMES,
    MediaPipeHolisticProvider,
    body_state_from_result,
)


@dataclass(frozen=True)
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FakeHolisticResult:
    """`HolisticLandmarkerResult` as this adapter reads it, and nothing more."""

    pose_landmarks: Any


def pose_points(count: int = len(POSE_LANDMARK_NAMES)) -> list[FakeLandmark]:
    """One landmark per pose joint, each at a coordinate that identifies its index."""
    return [FakeLandmark(x=index / 100.0, y=index / 200.0) for index in range(count)]


def observation(sensor_id: str = "camera-1", *, second: int = 0) -> Observation:
    return Observation(
        sensor_id=sensor_id,
        rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        timestamp=datetime(2026, 9, 4, 12, 0, second, tzinfo=UTC),
    )


# --- The mapping. --------------------------------------------------------------


def test_a_pose_becomes_a_named_skeleton_in_the_operator_slot() -> None:
    """Names, not indices: `attach_hands` looks the wrists up by name."""
    body = body_state_from_result(FakeHolisticResult(pose_landmarks=pose_points()), confidence=0.7)

    assert body is not None
    assert body.id == OPERATOR_ID
    assert set(body.landmarks_2d) == set(POSE_LANDMARK_NAMES)
    assert body.confidence == pytest.approx(0.7)
    # The 16th and 17th pose landmarks are the two wrists, and the coordinates identify them.
    assert body.landmarks_2d["left_wrist"] == pytest.approx((0.15, 0.075))
    assert body.landmarks_2d["right_wrist"] == pytest.approx((0.16, 0.08))
    assert set(POSE_WRISTS) <= set(body.landmarks_2d)


def test_a_result_with_no_pose_is_no_body_rather_than_an_empty_one() -> None:
    """"Nobody in frame" must not arrive as a body standing at the origin."""
    assert body_state_from_result(FakeHolisticResult(pose_landmarks=[]), confidence=0.5) is None
    assert body_state_from_result(FakeHolisticResult(pose_landmarks=None), confidence=0.5) is None
    assert body_state_from_result(FakeHolisticResult(pose_landmarks=[[]]), confidence=0.5) is None
    # Paired positive: the same call with landmarks returns one.
    assert body_state_from_result(FakeHolisticResult(pose_landmarks=pose_points()), confidence=0.5) is not None


def test_the_one_persons_landmarks_are_read_whether_nested_or_flat() -> None:
    """The Tasks API spells a single-person field both ways across versions."""
    flat = body_state_from_result(FakeHolisticResult(pose_landmarks=pose_points()), confidence=0.5)
    nested = body_state_from_result(FakeHolisticResult(pose_landmarks=[pose_points()]), confidence=0.5)

    assert flat is not None and nested is not None
    assert flat.landmarks_2d == nested.landmarks_2d


def test_a_single_cameras_pose_is_never_world_framed() -> None:
    """`BodyState.has_3d` means world metres, exactly as `HandState.has_3d` does.

    One camera's pose carries an estimated depth. There is nowhere in this adapter to write a
    world frame, and this asserts it over the whole mapping rather than over one field.
    """
    body = body_state_from_result(FakeHolisticResult(pose_landmarks=pose_points()), confidence=0.9)

    assert body is not None
    assert body.landmarks_3d is None
    assert body.has_3d is False
    # And no code in the adapter writes one: `landmarks_3d` appears in this module only in
    # prose saying why it is absent, which is asserted by there being no assignment to it.
    assert "landmarks_3d=" not in inspect.getsource(holistic_module)
    # Paired positive: a triangulated body would say so, so the property is not a constant.
    assert body.model_copy(update={"landmarks_3d": {"left_wrist": Vector3(x=0.0, y=0.0, z=1.0)}}).has_3d is True


# --- The decimation. -----------------------------------------------------------


class StubHolistic(MediaPipeHolisticProvider):
    """The real provider with the MediaPipe call replaced, so the counting is the real code."""

    def _detect_sync(self, frame: Any, timestamp_ms: int) -> BodyState | None:
        return body_state_from_result(FakeHolisticResult(pose_landmarks=pose_points()), confidence=0.5)


async def test_the_pose_runs_once_every_n_cycles_and_not_every_cycle() -> None:
    """37.6 ms of holistic and gestures does not fit a 33.3 ms period, so this is the fit.

    Twenty cycles at one in five is exactly four runs — asserted as the count, because "it ran
    fewer times than it was offered" is also what a provider that never ran looks like.
    """
    provider = StubHolistic(Path("nowhere.task"), every_n_cycles=5)

    bodies = [await provider.detect(observation(second=index)) for index in range(20)]

    assert provider.cycles_offered == 20
    assert provider.cycles_run == 4
    assert sum(body is not None for body in bodies) == 4
    # The first cycle runs, so a desk that has just started shows a pose rather than waiting.
    assert bodies[0] is not None
    assert bodies[1] is None


async def test_every_cycle_is_a_legal_setting_and_runs_every_cycle() -> None:
    """The other end of the range, so the modulo is a rate and not a hard-coded skip."""
    provider = StubHolistic(Path("nowhere.task"), every_n_cycles=1)

    bodies = [await provider.detect(observation(second=index)) for index in range(3)]

    assert provider.cycles_run == 3
    assert all(body is not None for body in bodies)


def test_a_decimation_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least once"):
        MediaPipeHolisticProvider(Path("nowhere.task"), every_n_cycles=0)
    # Paired positive: a legal rate constructs and lands on the attribute `due` reads.
    assert MediaPipeHolisticProvider(Path("nowhere.task"), every_n_cycles=7).every_n_cycles == 7


async def test_a_frame_with_no_pixels_costs_a_cycle_and_produces_nothing() -> None:
    provider = StubHolistic(Path("nowhere.task"), every_n_cycles=1)
    empty = Observation(sensor_id="camera-1", rgb=None, timestamp=datetime(2026, 9, 4, tzinfo=UTC))

    assert await provider.detect(empty) is None
    assert provider.cycles_offered == 1
    assert provider.cycles_run == 0


# --- Whose hands are whose. ----------------------------------------------------


def hand(hand_id: str, wrist: Vector3 | None) -> HandState:
    landmarks = {joint: (0.5, 0.5) for joint in REQUIRED_HAND_JOINTS}
    return HandState(
        id=hand_id,
        landmarks_2d=landmarks,
        wrist_position_3d=wrist,
        landmarks_3d=None if wrist is None else {joint: wrist for joint in REQUIRED_HAND_JOINTS},
        palm_position_3d=wrist,
        confidence=0.9,
    )


def triangulated_body() -> BodyState:
    """A body whose two pose wrists are world points 0.60 m apart."""
    return BodyState(
        landmarks_2d={name: (0.5, 0.5) for name in POSE_LANDMARK_NAMES},
        landmarks_3d={
            "left_wrist": Vector3(x=-0.30, y=0.0, z=1.0),
            "right_wrist": Vector3(x=0.30, y=0.0, z=1.0),
        },
        confidence=0.8,
    )


def test_hands_near_a_pose_wrist_are_the_operators_and_a_bystanders_are_not() -> None:
    """Both directions in one call, so this cannot pass by attaching everything."""
    mine = hand("mine", Vector3(x=-0.28, y=0.0, z=1.0))
    also_mine = hand("also-mine", Vector3(x=0.31, y=0.02, z=1.0))
    theirs = hand("theirs", Vector3(x=1.20, y=0.0, z=1.0))

    attached = attach_hands(triangulated_body(), [mine, also_mine, theirs], max_wrist_distance_m=0.25)

    assert attached.hand_ids == ("mine", "also-mine")


def test_a_body_with_no_world_frame_attributes_nothing() -> None:
    """A normalized image coordinate and a world metre are not comparable.

    The hand here is 0.02 m from where the *pixel* pose says a wrist is, so a version that
    compared the two frames would attach it.
    """
    single_camera_body = BodyState(landmarks_2d={name: (0.5, 0.5) for name in POSE_LANDMARK_NAMES})

    attached = attach_hands(
        single_camera_body, [hand("mine", Vector3(x=0.5, y=0.5, z=0.0))], max_wrist_distance_m=0.25
    )

    assert attached.hand_ids == ()
    assert attached.has_3d is False
    # Paired positive: the same hand against a triangulated body whose wrist is there attaches.
    near = BodyState(
        landmarks_2d=single_camera_body.landmarks_2d,
        landmarks_3d={"left_wrist": Vector3(x=0.5, y=0.5, z=0.0)},
    )
    assert attach_hands(near, [hand("mine", Vector3(x=0.5, y=0.5, z=0.0))], max_wrist_distance_m=0.25).hand_ids == ("mine",)


def test_a_hand_with_no_world_frame_is_not_attributed_either() -> None:
    """Every hand on a one-camera desk. Unattributed is the honest answer, not the nearest."""
    attached = attach_hands(triangulated_body(), [hand("flat", None)], max_wrist_distance_m=10.0)

    assert attached.hand_ids == ()


def test_attaching_replaces_the_previous_attribution() -> None:
    """The hands at the desk change; a stale id must not survive into the next cycle."""
    body = attach_hands(triangulated_body(), [hand("first", Vector3(x=-0.30, y=0.0, z=1.0))], max_wrist_distance_m=0.25)
    assert body.hand_ids == ("first",)

    again = attach_hands(body, [hand("second", Vector3(x=0.30, y=0.0, z=1.0))], max_wrist_distance_m=0.25)

    assert again.hand_ids == ("second",)


# --- One body, on the world, in the snapshot. ----------------------------------


def test_the_registry_holds_one_body_because_a_station_has_one_operator() -> None:
    registry = BodyRegistry()
    assert registry.get() is None
    assert list(registry.all()) == []

    registry.upsert(BodyState(landmarks_2d={"nose": (0.1, 0.1)}, confidence=0.4))
    registry.upsert(BodyState(landmarks_2d={"nose": (0.9, 0.9)}, confidence=0.6))

    assert len(list(registry.all())) == 1
    held = registry.get()
    assert held is not None
    assert held.landmarks_2d["nose"] == pytest.approx((0.9, 0.9))
    registry.clear()
    assert registry.get() is None


def test_the_world_carries_the_body_and_publishes_it() -> None:
    """A registry nothing serializes is a registry no dashboard can show."""
    world = SpatialWorld()
    assert world.snapshot()["bodies"] == []

    world.update_body(attach_hands(triangulated_body(), [hand("mine", Vector3(x=-0.30, y=0.0, z=1.0))], max_wrist_distance_m=0.25))

    published = world.snapshot()["bodies"]
    assert isinstance(published, list)
    assert len(published) == 1
    assert published[0]["id"] == OPERATOR_ID
    assert published[0]["hand_ids"] == ["mine"]
    assert published[0]["landmarks_3d"]["left_wrist"] == {"x": -0.30, "y": 0.0, "z": 1.0}


# --- Off by default, and the retirement. ---------------------------------------


def test_the_pose_is_off_by_default_and_the_bundle_is_named_once() -> None:
    assert settings.holistic_enabled is False
    assert settings.holistic_every_n_cycles == 10
    assert vision_runtime.holistic_bundle_path() == settings.models_directory / "holistic_landmarker.task"
    # `holistic_unavailable` reports the bundle only for a desk that asked for one, so a
    # default desk is not told it is missing a model it does not want.
    from apps.spatial_server.context import ServerContext

    context = ServerContext.create()
    assert context.holistic is None
    assert context.holistic_unavailable is False


def test_the_dead_multi_person_pose_detector_is_gone() -> None:
    """`YOLOPoseDetector` was unreferenced, unexercised and multi-person.

    A station has one operator, so nothing was ever going to call it. Asserted by absence from
    both the module and the package aggregate, because a re-export is how dead code comes back.
    """
    from providers import vision
    from providers.vision import yolo

    assert not hasattr(yolo, "YOLOPoseDetector")
    assert not hasattr(vision, "YOLOPoseDetector")
    assert "YOLOPoseDetector" not in vision.__all__
    assert "pose" not in inspect.getsource(yolo)
    # Paired positive: the object detector beside it is still there and still exported.
    assert hasattr(yolo, "YOLOObjectDetector")
    assert "YOLOObjectDetector" in vision.__all__
