from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from core.calibration.models import CameraExtrinsics, CameraIntrinsics, PlanarCalibration
from core.interaction.models import REQUIRED_HAND_JOINTS, Handedness, HandState
from core.perception.base import PerceptionResult
from core.perception.fusion.multicam import (
    MultiCameraHandFusion,
    MultiCameraObjectFusion,
    MultiCameraSynchronizer,
)
from core.perception.fusion.planar import PlanarWorldProjector
from core.perception.fusion.runtime import MultiCameraFusionRuntime
from core.perception.fusion.triangulation import ImagePointObservation, MultiViewTriangulator
from core.world.models import Vector3, WorldObject
from devices.sensors.base import Observation


def test_synchronizer_groups_only_observations_within_skew_window():
    timestamp = datetime.now(UTC)
    observations = [
        Observation(sensor_id="camera-1", timestamp=timestamp),
        Observation(sensor_id="camera-2", timestamp=timestamp + timedelta(milliseconds=30)),
        Observation(sensor_id="camera-3", timestamp=timestamp + timedelta(milliseconds=80)),
    ]

    groups = MultiCameraSynchronizer(max_skew_ms=50).group(observations)

    assert [[item.sensor_id for item in group] for group in groups] == [["camera-1", "camera-2"], ["camera-3"]]


def test_synchronizer_applies_configured_camera_clock_offsets():
    timestamp = datetime.now(UTC)
    observations = [
        Observation(sensor_id="camera-1", timestamp=timestamp),
        Observation(sensor_id="camera-2", timestamp=timestamp + timedelta(milliseconds=80)),
    ]

    groups = MultiCameraSynchronizer(max_skew_ms=50, time_offsets_ms={"camera-2": -60}).group(observations)

    assert [[item.sensor_id for item in group] for group in groups] == [["camera-1", "camera-2"]]


def test_fusion_associates_views_of_same_world_object_with_one_stable_id():
    fusion = MultiCameraObjectFusion()
    first = PerceptionResult(
        objects=[
            WorldObject(id="camera-1-object-1", label="cup", confidence=0.8, position_3d=Vector3(x=1.0, y=2.0, z=0.0), observation_sources=["camera-1"]),
        ]
    )
    second = PerceptionResult(
        objects=[
            WorldObject(id="camera-2-object-1", label="cup", confidence=0.7, position_3d=Vector3(x=1.1, y=2.0, z=0.0), observation_sources=["camera-2"]),
        ]
    )

    fused = fusion.fuse([first, second]).objects[0]

    assert fused.id == "fused_001"
    assert fused.observation_sources == ["camera-1", "camera-2"]
    assert fused.confidence == 0.94


def test_fusion_keeps_distinct_same_label_objects_and_stable_ids_during_motion():
    fusion = MultiCameraObjectFusion(max_world_distance_m=0.35)

    first = fusion.fuse(
        [
            PerceptionResult(
                objects=[
                    WorldObject(id="camera-1-a", label="cup", confidence=0.8, position_3d=Vector3(x=1.0, y=1.0, z=0.0), observation_sources=["camera-1"]),
                    WorldObject(id="camera-1-b", label="cup", confidence=0.8, position_3d=Vector3(x=2.0, y=1.0, z=0.0), observation_sources=["camera-1"]),
                ]
            ),
            PerceptionResult(
                objects=[
                    WorldObject(id="camera-2-a", label="cup", confidence=0.7, position_3d=Vector3(x=1.1, y=1.0, z=0.0), observation_sources=["camera-2"]),
                    WorldObject(id="camera-2-b", label="cup", confidence=0.7, position_3d=Vector3(x=2.1, y=1.0, z=0.0), observation_sources=["camera-2"]),
                ]
            ),
        ]
    )
    second = fusion.fuse(
        [
            PerceptionResult(
                objects=[
                    WorldObject(id="camera-1-a", label="cup", confidence=0.8, position_3d=Vector3(x=1.15, y=1.0, z=0.0), observation_sources=["camera-1"]),
                    WorldObject(id="camera-1-b", label="cup", confidence=0.8, position_3d=Vector3(x=2.15, y=1.0, z=0.0), observation_sources=["camera-1"]),
                ]
            )
        ]
    )

    assert [item.id for item in first.objects] == ["fused_001", "fused_002"]
    assert [item.id for item in second.objects] == ["fused_001", "fused_002"]
    assert all(len(item.observation_sources) == 2 for item in first.objects)


def test_hand_fusion_averages_3d_skeleton_and_keeps_stable_id():
    fusion = MultiCameraHandFusion()
    landmarks = {name: Vector3(x=1.0, y=2.0, z=0.0) for name in REQUIRED_HAND_JOINTS}
    first = HandState(
        id="camera-1-hand",
        landmarks_2d={name: (0.5, 0.5) for name in REQUIRED_HAND_JOINTS},
        landmarks_3d=landmarks,
        palm_position_3d=Vector3(x=1.0, y=2.0, z=0.0),
        wrist_position_3d=Vector3(x=1.0, y=2.0, z=0.0),
        handedness=Handedness.right,
        confidence=0.8,
    )
    second = first.model_copy(
        update={
            "id": "camera-2-hand",
            "landmarks_3d": {name: Vector3(x=1.1, y=2.0, z=0.0) for name in REQUIRED_HAND_JOINTS},
            "palm_position_3d": Vector3(x=1.1, y=2.0, z=0.0),
            "wrist_position_3d": Vector3(x=1.1, y=2.0, z=0.0),
            "confidence": 0.9,
        }
    )

    initial = fusion.fuse([first, second])[0]
    moved = fusion.fuse([second.model_copy(update={"wrist_position_3d": Vector3(x=1.18, y=2.0, z=0.0)})])[0]

    assert initial.id == "fused_hand_001"
    assert initial.confidence == pytest.approx(0.85)
    assert initial.wrist_position_3d == Vector3(x=1.05, y=2.0, z=0.0)
    assert moved.id == "fused_hand_001"


def test_planar_projector_only_enriches_calibrated_views_in_the_common_desk_frame():
    calibration = PlanarCalibration(
        id="camera-1-desk",
        camera_id="camera-1",
        desk_id="desk-1",
        projector_id="projector-1",
        camera_to_desk_matrix=[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )
    observation = Observation(sensor_id="camera-1", timestamp=datetime.now(UTC), rgb=np.zeros((100, 200, 3), dtype=np.uint8))
    result = PerceptionResult(objects=[WorldObject(id="cup", label="cup", confidence=0.9, position_2d=(0.5, 0.5))])

    projected = PlanarWorldProjector({"camera-1": calibration}, world_desk_id="desk-1").enrich(observation, result)
    rejected = PlanarWorldProjector({"camera-1": calibration}).enrich(observation, result)

    assert projected.objects[0].position_3d == Vector3(x=1.0, y=0.5, z=0.0)
    assert rejected.objects[0].position_3d is None


def test_triangulator_recovers_a_world_point_from_two_calibrated_rgb_cameras():
    intrinsics = {
        camera_id: CameraIntrinsics(
            camera_id=camera_id,
            image_size=(640, 480),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        )
        for camera_id in ("camera-1", "camera-2")
    }
    extrinsics = {
        "camera-1": CameraExtrinsics(
            camera_id="camera-1",
            camera_to_world_matrix=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        ),
        "camera-2": CameraExtrinsics(
            camera_id="camera-2",
            camera_to_world_matrix=[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        ),
    }

    point = MultiViewTriangulator(intrinsics, extrinsics).triangulate(
        [
            ImagePointObservation(camera_id="camera-1", point=(0.0, 0.0)),
            ImagePointObservation(camera_id="camera-2", point=(-0.2, 0.0)),
        ]
    )

    assert point.x == pytest.approx(0.0, abs=1e-8)
    assert point.y == pytest.approx(0.0, abs=1e-8)
    assert point.z == pytest.approx(5.0, abs=1e-8)


async def test_runtime_degrades_to_single_camera_without_resetting_track_id():
    timestamp = datetime.now(UTC)

    class Engine:
        async def process(self, observation: Observation) -> PerceptionResult:
            return PerceptionResult(
                objects=[WorldObject(id=observation.sensor_id, label="cup", confidence=0.8, observation_sources=[observation.sensor_id])]
            )

    runtime = MultiCameraFusionRuntime({"camera-1": Engine(), "camera-2": Engine()}, max_skew_ms=50)
    results = await runtime.process(
        [
            Observation(sensor_id="camera-1", timestamp=timestamp),
            Observation(sensor_id="camera-2", timestamp=timestamp + timedelta(milliseconds=20)),
            Observation(sensor_id="camera-1", timestamp=timestamp + timedelta(milliseconds=100)),
        ]
    )

    assert results[0].objects[0].id == "fused_001"
    assert results[1].objects[0].id == "fused_001"
    assert runtime.diagnostics.snapshot() == {
        "max_skew_ms": 50,
        "last_skew_ms": 0.0,
        "fused_groups": 1,
        "degraded_groups": 1,
        "rejected_observations": 0,
    }
