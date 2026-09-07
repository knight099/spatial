from datetime import UTC, datetime, timedelta
from typing import cast

import numpy as np
import pytest

from core.calibration.models import (
    CameraExtrinsics,
    CameraIntrinsics,
    PlanarCalibration,
    SensorExtrinsics,
)
from core.geometry.transforms import Transform
from core.projection.multi_projector import MultiProjectorOutputSafetyPlanner
from core.room.depth_projection import DepthFrame, DepthFrameProjector
from core.room.depth_runtime import CalibratedDepthObservationIngestor
from core.room.mesh import RoomMeshExporter, RoomSurfaceMeshBuilder
from core.room.models import RoomSceneBuilder
from core.room.occupancy import RoomOccupancyBuilder
from core.room.plane_detection import DominantPlaneCandidate, DominantPlaneEstimator
from core.room.plane_patch import (
    DominantPlanePatchExtractor,
    PlanePatchCandidate,
    PlanePatchPromoter,
)
from core.room.plane_segmentation import (
    IterativePlaneSegmenter,
    RoomPlaneSegmentationDiagnostics,
    SegmentedPlaneCandidate,
)
from core.room.plane_semantic_review import RoomPlaneSemanticReviewEvaluator
from core.room.plane_semantics import PlanePatchSemanticHintEvaluator
from core.room.point_cloud import RoomPointCloudFrame
from core.room.point_cloud_export import RoomPointCloudExporter
from core.room.point_cloud_fusion import RoomPointCloudFusion
from core.room.point_cloud_runtime import NativePointCloudObservationIngestor
from core.room.safety import RoomSafetyZoneBuilder
from core.room.scan_readiness import RoomScanReadinessEvaluator
from core.room.semantic_validation import RoomSurfaceSemanticValidator
from core.room.spatial import RoomSpatialValidator
from core.room.stereo_projection import StereoDisparityFrame, StereoDisparityProjector
from core.world.models import Surface, Vector3, WorldObject
from core.world.registries import ProjectorDescriptor
from core.world.world import SpatialWorld
from devices.sensors.base import Observation


def test_transform_applies_translation():
    matrix = np.eye(4)
    matrix[:3, 3] = [1, 2, 3]
    assert np.allclose(Transform(matrix, "camera", "world").apply(np.array([4, 5, 6])), [5, 7, 9])


def test_transform_rejects_non_4x4():
    with pytest.raises(ValueError):
        Transform(np.eye(3), "a", "b")


def test_room_scene_builder_classifies_semantic_surfaces_and_bounds():
    surfaces = [
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            polygon=[Vector3(x=0, y=0, z=0), Vector3(x=2, y=2, z=0)],
            confidence=1.0,
        ),
        Surface(
            id="wall",
            type="wall",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=1, y=0, z=0),
            polygon=[Vector3(x=0, y=0, z=0), Vector3(x=0, y=2, z=3)],
            confidence=1.0,
        ),
        Surface(
            id="ceiling",
            type="ceiling",
            origin=Vector3(x=0, y=0, z=3),
            normal=Vector3(x=0, y=0, z=-1),
            confidence=0.8,
        ),
        Surface(
            id="door",
            type="door",
            origin=Vector3(x=1, y=0, z=0),
            normal=Vector3(x=0, y=1, z=0),
            confidence=0.7,
        ),
        Surface(
            id="window",
            type="window",
            origin=Vector3(x=0, y=1, z=2),
            normal=Vector3(x=1, y=0, z=0),
            confidence=0.9,
        ),
        Surface(
            id="obstacle",
            type="obstacle",
            origin=Vector3(x=1, y=1, z=0),
            normal=Vector3(x=0, y=0, z=1),
            confidence=0.6,
        ),
    ]

    room = RoomSceneBuilder().build(
        "room-1",
        surfaces,
        source_sensor_ids=["camera-b", "camera-a"],
    )

    assert room.floor_id == "floor"
    assert room.ceiling_id == "ceiling"
    assert room.wall_ids == ["wall"]
    assert room.door_ids == ["door"]
    assert room.window_ids == ["window"]
    assert room.obstacle_ids == ["obstacle"]
    assert room.source_sensor_ids == ["camera-a", "camera-b"]
    assert room.bounds_max == Vector3(x=2, y=2, z=3)
    assert room.confidence == pytest.approx(0.833333)
    safety_zones = RoomSafetyZoneBuilder().build(room, surfaces)
    assert safety_zones.protected_surface_ids == ["obstacle", "door", "window"]
    assert [zone.type.value for zone in safety_zones.zones] == [
        "no_projection",
        "no_projection",
        "no_projection",
    ]
    assert safety_zones.zones[0].center == Vector3(x=1, y=1, z=0)


def test_room_diagnostics_distinguishes_semantic_and_metric_readiness():
    builder = RoomSceneBuilder()
    room = builder.build(
        "room-1",
        [
            Surface(
                id="floor",
                type="floor",
                origin=Vector3(x=0, y=0, z=0),
                normal=Vector3(x=0, y=0, z=1),
                confidence=1.0,
            ),
            Surface(
                id="wall",
                type="wall",
                origin=Vector3(x=0, y=0, z=0),
                normal=Vector3(x=1, y=0, z=0),
                confidence=1.0,
            ),
        ],
    )

    diagnostics = builder.diagnostics(room)

    assert diagnostics.ready_for_semantic_room is True
    assert diagnostics.ready_for_metric_reconstruction is False
    assert diagnostics.missing_elements == ["ceiling"]


def test_room_surface_semantic_validation_flags_geometry_label_conflicts():
    surfaces = [
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=2),
            normal=Vector3(x=1, y=0, z=0),
            confidence=1.0,
        ),
        Surface(
            id="ceiling",
            type="ceiling",
            origin=Vector3(x=0, y=0, z=1),
            normal=Vector3(x=0, y=0, z=1),
            confidence=1.0,
        ),
        Surface(
            id="wall",
            type="wall",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            confidence=1.0,
        ),
    ]
    room = RoomSceneBuilder().build("lab", surfaces)

    validation = RoomSurfaceSemanticValidator().validate(room, surfaces)

    assert validation.status == "ready"
    assert validation.requires_operator_review is True
    assert {issue.code for issue in validation.issues} == {
        "expected_horizontal",
        "expected_vertical",
        "floor_ceiling_order",
    }


def test_world_rebuild_room_persists_the_room_snapshot():
    world = SpatialWorld()
    world.surfaces.upsert(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            confidence=1.0,
        )
    )

    room = world.rebuild_room("lab")

    assert room.id == "lab"
    assert world.snapshot()["room"] == room.model_dump(mode="json")


def test_world_restores_a_saved_room_and_rebuilds_scene_membership():
    source_world = SpatialWorld()
    source_world.surfaces.upsert(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            confidence=1.0,
        )
    )
    saved_room = source_world.rebuild_room("saved-lab")
    restored_world = SpatialWorld()
    restored_world.surfaces.upsert(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            confidence=1.0,
        )
    )

    restored = restored_world.restore_room(saved_room)

    assert restored.id == "saved-lab"
    assert restored_world.scene_graph.parent_of("floor") == "saved-lab"


def test_surface_edit_rebuilds_room_and_clears_stale_object_surface_links():
    world = SpatialWorld()
    floor = Surface(
        id="floor",
        type="floor",
        origin=Vector3(x=0, y=0, z=0),
        normal=Vector3(x=0, y=0, z=1),
        confidence=1.0,
    )
    world.upsert_room_surface(floor)
    world.rebuild_room("lab")
    world.objects.upsert(
        WorldObject(
            id="cube",
            label="cube",
            confidence=1.0,
            surface_id="floor",
        )
    )
    world.rebuild_room("lab")

    removed = world.remove_room_surface("floor")

    assert removed == floor
    assert world.room is not None
    assert world.room.floor_id is None
    cube = world.objects.get("cube")
    assert cube is not None
    assert cube.surface_id is None
    assert world.scene_graph.parent_of("cube") is None


def test_room_spatial_validation_and_scene_graph_membership():
    world = SpatialWorld()
    world.surfaces.upsert(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            polygon=[Vector3(x=0, y=0, z=0), Vector3(x=2, y=2, z=2)],
            confidence=1.0,
        )
    )
    world.surfaces.upsert(
        Surface(
            id="wall",
            type="wall",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=1, y=0, z=0),
            confidence=1.0,
        )
    )
    world.objects.upsert(
        WorldObject(
            id="inside",
            label="cube",
            confidence=1.0,
            position_3d=Vector3(x=1, y=1, z=1),
            surface_id="floor",
        )
    )
    world.objects.upsert(
        WorldObject(
            id="outside",
            label="cube",
            confidence=1.0,
            position_3d=Vector3(x=3, y=1, z=1),
        )
    )
    world.objects.upsert(WorldObject(id="two-d", label="cube", confidence=1.0))

    room = world.rebuild_room("lab")
    diagnostics = world.room_object_diagnostics()

    assert RoomSpatialValidator().contains_point(room, Vector3(x=1, y=1, z=1)) is True
    assert diagnostics.inside_bounds_ids == ["inside"]
    assert diagnostics.outside_bounds_ids == ["outside"]
    assert diagnostics.unlocalized_ids == ["two-d"]
    assert world.scene_graph.parent_of("floor") == "lab"
    assert world.scene_graph.parent_of("inside") == "floor"


def test_room_occupancy_is_sparse_bounded_and_uses_only_localized_objects():
    room = RoomSceneBuilder().build(
        "lab",
        [
            Surface(
                id="floor",
                type="floor",
                origin=Vector3(x=0, y=0, z=0),
                normal=Vector3(x=0, y=0, z=1),
                polygon=[Vector3(x=0, y=0, z=0), Vector3(x=1, y=1, z=1)],
                confidence=1.0,
            )
        ],
    )

    grid = RoomOccupancyBuilder(voxel_size_m=0.5).build(
        room,
        [
            WorldObject(
                id="first",
                label="cube",
                confidence=1.0,
                position_3d=Vector3(x=0.1, y=0.1, z=0.1),
            ),
            WorldObject(
                id="second",
                label="cube",
                confidence=1.0,
                position_3d=Vector3(x=1, y=1, z=1),
            ),
            WorldObject(id="two-d", label="cube", confidence=1.0),
        ],
    )

    assert grid.status == "ready"
    assert grid.dimensions == (2, 2, 2)
    assert grid.localized_object_count == 2
    assert grid.occupied_cells[0].index == (0, 0, 0)
    assert grid.occupied_cells[1].index == (1, 1, 1)


def test_room_occupancy_rejects_unbounded_grid_sizes():
    room = RoomSceneBuilder().build(
        "large-room",
        [
            Surface(
                id="floor",
                type="floor",
                origin=Vector3(x=0, y=0, z=0),
                normal=Vector3(x=0, y=0, z=1),
                polygon=[Vector3(x=0, y=0, z=0), Vector3(x=100, y=100, z=100)],
                confidence=1.0,
            )
        ],
    )

    grid = RoomOccupancyBuilder(voxel_size_m=1.0, max_cells=1_000).build(room, [])

    assert grid.status == "too_large"
    assert grid.occupied_cells == []


def test_room_surface_mesh_uses_only_known_non_degenerate_surface_polygons():
    floor = Surface(
        id="floor",
        type="floor",
        origin=Vector3(x=0, y=0, z=0),
        normal=Vector3(x=0, y=0, z=1),
        polygon=[
            Vector3(x=0, y=0, z=0),
            Vector3(x=1, y=0, z=0),
            Vector3(x=1, y=1, z=0),
            Vector3(x=0, y=1, z=0),
        ],
        confidence=1.0,
    )
    degenerate_wall = Surface(
        id="wall",
        type="wall",
        origin=Vector3(x=0, y=0, z=0),
        normal=Vector3(x=1, y=0, z=0),
        polygon=[
            Vector3(x=0, y=0, z=0),
            Vector3(x=0, y=1, z=0),
            Vector3(x=0, y=2, z=0),
        ],
        confidence=1.0,
    )
    room = RoomSceneBuilder().build("lab", [floor, degenerate_wall])

    mesh = RoomSurfaceMeshBuilder().build(room, [floor, degenerate_wall])

    assert mesh.status == "ready"
    assert mesh.triangle_count == 2
    assert mesh.surface_meshes[0].surface_id == "floor"
    assert mesh.unmeshed_surface_ids == ["wall"]


def test_room_surface_mesh_limits_triangle_count():
    surface = Surface(
        id="floor",
        type="floor",
        origin=Vector3(x=0, y=0, z=0),
        normal=Vector3(x=0, y=0, z=1),
        polygon=[
            Vector3(x=0, y=0, z=0),
            Vector3(x=1, y=0, z=0),
            Vector3(x=1, y=1, z=0),
            Vector3(x=0, y=1, z=0),
        ],
        confidence=1.0,
    )
    room = RoomSceneBuilder().build("lab", [surface])

    mesh = RoomSurfaceMeshBuilder(max_triangles=1).build(room, [surface])

    assert mesh.status == "too_large"
    assert mesh.triangle_count == 0


def test_room_surface_mesh_exports_deterministic_obj():
    surface = Surface(
        id="floor one",
        type="floor",
        origin=Vector3(x=0, y=0, z=0),
        normal=Vector3(x=0, y=0, z=1),
        polygon=[
            Vector3(x=0, y=0, z=0),
            Vector3(x=1, y=0, z=0),
            Vector3(x=0, y=1, z=0),
        ],
        confidence=1.0,
    )
    room = RoomSceneBuilder().build("lab", [surface])
    mesh = RoomSurfaceMeshBuilder().build(room, [surface])

    exported = RoomMeshExporter().to_obj(mesh)

    assert "# room_id: lab" in exported
    assert "o floor_one" in exported
    assert "v 0 0 0" in exported
    assert "f 1 2 3" in exported


def test_room_point_cloud_diagnostics_classify_world_framed_points():
    world = SpatialWorld()
    world.upsert_room_surface(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            polygon=[Vector3(x=0, y=0, z=0), Vector3(x=1, y=1, z=1)],
            confidence=1.0,
        )
    )
    world.rebuild_room("lab")

    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[Vector3(x=0.5, y=0.5, z=0.5), Vector3(x=2, y=2, z=2)],
        )
    )

    diagnostics = world.room_point_cloud_diagnostics()

    assert diagnostics.source_count == 1
    assert diagnostics.inside_room_points == 1
    assert diagnostics.outside_room_points == 1
    registered = world.register_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-2",
            frame_id="camera-frame",
            coordinate_frame="CAMERA:depth-2",
            points=[Vector3(x=0, y=0, z=0)],
        ),
        Transform(
            np.array(
                [
                    [1, 0, 0, 0.5],
                    [0, 1, 0, 0.5],
                    [0, 0, 1, 0.5],
                    [0, 0, 0, 1],
                ]
            ),
            "CAMERA:depth-2",
            "WORLD",
        ),
    )
    assert registered.coordinate_frame == "WORLD"
    assert registered.source_coordinate_frame == "CAMERA:depth-2"
    assert registered.points == [Vector3(x=0.5, y=0.5, z=0.5)]
    assert world.room_point_cloud_diagnostics().registered_source_count == 1
    with pytest.raises(ValueError):
        world.ingest_room_point_cloud(
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="camera-frame",
                coordinate_frame="CAMERA",
                points=[Vector3(x=0, y=0, z=0)],
            )
        )


def test_room_point_cloud_fusion_deduplicates_registered_world_voxels():
    frames = [
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[Vector3(x=0.01, y=0.01, z=0.01), Vector3(x=0.21, y=0.01, z=0.01)],
        ),
        RoomPointCloudFrame(
            sensor_id="depth-2",
            frame_id="frame-2",
            points=[Vector3(x=0.03, y=0.01, z=0.01)],
        ),
    ]

    fused = RoomPointCloudFusion(voxel_size_m=0.1).fuse(frames, room_id="lab")

    assert fused.status == "ready"
    assert fused.input_source_count == 2
    assert fused.input_point_count == 3
    assert fused.fused_point_count == 2
    assert fused.points == [
        Vector3(x=0.02, y=0.01, z=0.01),
        Vector3(x=0.21, y=0.01, z=0.01),
    ]
    limited = RoomPointCloudFusion(voxel_size_m=0.1, max_points=1).fuse(frames)
    assert limited.status == "too_large"


def test_depth_frame_projector_generates_world_framed_points_from_calibration():
    projected = DepthFrameProjector().project_with_diagnostics(
        DepthFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            depth_m=[[1.0, 0.0], [0.0, 2.0]],
        ),
        CameraIntrinsics(
            camera_id="depth-1",
            image_size=(2, 2),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        ),
        Transform(np.eye(4), "CAMERA:depth-1", "WORLD"),
    )

    assert projected.point_cloud.coordinate_frame == "WORLD"
    assert projected.point_cloud.source_coordinate_frame == "CAMERA:depth-1"
    assert projected.point_cloud.points == [Vector3(x=0, y=0, z=1), Vector3(x=2, y=2, z=2)]
    assert projected.diagnostics.accepted_point_count == 2
    assert projected.diagnostics.below_min_depth_count == 2
    assert projected.diagnostics.rectified is False


def test_depth_frame_projector_requires_rectification_for_distorted_intrinsics():
    frame = DepthFrame(
        sensor_id="depth-1",
        frame_id="frame-1",
        depth_m=[[1.0]],
    )
    intrinsics = CameraIntrinsics(
        camera_id="depth-1",
        image_size=(1, 1),
        matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        distortion_coefficients=[0.1],
        reprojection_error_px=0.0,
    )

    with pytest.raises(ValueError, match="rectified"):
        DepthFrameProjector().project(frame, intrinsics, Transform(np.eye(4), "CAMERA:depth-1", "WORLD"))


def test_stereo_disparity_projector_generates_world_framed_points_from_rectified_calibration():
    left_extrinsics = np.eye(4)
    right_extrinsics = np.eye(4)
    right_extrinsics[0, 3] = 1.0
    projected = StereoDisparityProjector().project_with_diagnostics(
        StereoDisparityFrame(
            left_sensor_id="stereo-left",
            right_sensor_id="stereo-right",
            frame_id="stereo-frame-1",
            disparity_px=[[1.0, 0.0], [0.0, 2.0]],
            rectified=True,
        ),
        CameraIntrinsics(
            camera_id="stereo-left",
            image_size=(2, 2),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        ),
        CameraIntrinsics(
            camera_id="stereo-right",
            image_size=(2, 2),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        ),
        Transform(left_extrinsics, "CAMERA:stereo-left", "WORLD"),
        Transform(right_extrinsics, "CAMERA:stereo-right", "WORLD"),
    )

    assert projected.point_cloud.coordinate_frame == "WORLD"
    assert projected.point_cloud.source_coordinate_frame == "CAMERA:stereo-left"
    assert projected.point_cloud.points == [Vector3(x=0, y=0, z=1), Vector3(x=0.5, y=0.5, z=0.5)]
    assert projected.diagnostics.baseline_m == 1.0
    assert projected.diagnostics.non_positive_disparity_count == 2


def test_multi_projector_safety_planner_blocks_unvalidated_multi_output():
    calibration = PlanarCalibration(
        id="desk-projector-1",
        camera_id="camera-1",
        desk_id="desk-1",
        projector_id="projector-1",
        camera_to_desk_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )
    planner = MultiProjectorOutputSafetyPlanner()
    one_projector = planner.evaluate(
        [ProjectorDescriptor(id="projector-1", resolution=(1920, 1080), connected=True)],
        [calibration],
        output_enabled=True,
    )
    multiple_projectors = planner.evaluate(
        [
            ProjectorDescriptor(id="projector-1", resolution=(1920, 1080), connected=True),
            ProjectorDescriptor(id="projector-2", resolution=(1920, 1080), connected=True),
        ],
        [calibration],
        output_enabled=True,
    )
    selected_calibration = calibration.model_copy(update={"id": "desk-projector-1-revision"})
    selected_projector = planner.evaluate(
        [ProjectorDescriptor(id="projector-1", resolution=(1920, 1080), connected=True)],
        [calibration, selected_calibration],
        output_enabled=True,
        active_calibration_ids={"projector-1": selected_calibration.id},
    )

    assert one_projector.ready_projector_count == 1
    assert one_projector.fail_safe_active is False
    assert multiple_projectors.ready_projector_count == 0
    assert multiple_projectors.fail_safe_active is True
    assert "overlap blending" in " ".join(multiple_projectors.blockers)
    assert selected_projector.ready_projector_count == 1
    assert selected_projector.projectors[0].calibration_id == selected_calibration.id
def test_calibrated_depth_observation_ingestor_requires_metric_calibrated_throttled_input():
    captured_at = datetime.now(UTC)
    intrinsics = CameraIntrinsics(
        camera_id="depth-1",
        image_size=(2, 2),
        matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        reprojection_error_px=0.0,
    )
    extrinsics = CameraExtrinsics(
        camera_id="depth-1",
        world_frame="WORLD",
        camera_to_world_matrix=cast(list[list[float]], np.eye(4).tolist()),
    )
    observation = Observation(
        sensor_id="depth-1",
        timestamp=captured_at,
        capture_timestamp=captured_at,
        depth=np.array([[1.0, 0.0], [0.0, 2.0]]),
        metadata={"depth_unit": "m"},
    )
    ingestor = CalibratedDepthObservationIngestor(
        enabled=True,
        interval_ms=1_000,
        sample_stride_px=1,
    )

    result = ingestor.ingest(observation, intrinsics, extrinsics)
    throttled = ingestor.ingest(
        observation.model_copy(update={"timestamp": captured_at + timedelta(milliseconds=500)}),
        intrinsics,
        extrinsics,
    )

    assert result is not None
    assert result.diagnostics.accepted_point_count == 2
    assert throttled is None
    assert ingestor.diagnostics().registered_frame_count == 1
    assert ingestor.diagnostics().skipped_throttled_count == 1


def test_native_point_cloud_observation_ingestor_requires_metric_calibrated_throttled_input():
    captured_at = datetime.now(UTC)
    extrinsics = SensorExtrinsics(
        sensor_id="lidar-1",
        coordinate_frame="LIDAR:lidar-1",
        world_frame="WORLD",
        sensor_to_world_matrix=[
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    observation = Observation(
        sensor_id="lidar-1",
        timestamp=captured_at,
        capture_timestamp=captured_at,
        point_cloud=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]),
        metadata={
            "point_cloud_unit": "m",
            "point_cloud_coordinate_frame": "LIDAR:lidar-1",
        },
    )
    ingestor = NativePointCloudObservationIngestor(enabled=True, interval_ms=1_000)

    registered = ingestor.ingest(observation, extrinsics)
    throttled = ingestor.ingest(
        observation.model_copy(update={"timestamp": captured_at + timedelta(milliseconds=500)}),
        extrinsics,
    )

    assert registered is not None
    assert registered.coordinate_frame == "WORLD"
    assert registered.source_coordinate_frame == "LIDAR:lidar-1"
    assert registered.points == [Vector3(x=1, y=0, z=1), Vector3(x=2, y=0, z=1)]
    assert throttled is None
    assert ingestor.diagnostics().registered_frame_count == 1
    assert ingestor.diagnostics().skipped_throttled_count == 1


def test_room_point_cloud_exporter_writes_deterministic_ascii_ply():
    fused = RoomPointCloudFusion(voxel_size_m=0.1).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[Vector3(x=1, y=2, z=3)],
            )
        ],
        room_id="lab",
    )

    exported = RoomPointCloudExporter().to_ply(fused)

    assert "format ascii 1.0" in exported
    assert "comment room_id lab" in exported
    assert "element vertex 1" in exported
    assert exported.endswith("1 2 3\n")


def test_dominant_plane_estimator_reports_a_planar_fused_cloud():
    fused = RoomPointCloudFusion(voxel_size_m=0.01).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=1, y=0, z=0),
                    Vector3(x=0, y=1, z=0),
                    Vector3(x=1, y=1, z=0),
                ],
            )
        ],
        room_id="lab",
    )

    diagnostics = DominantPlaneEstimator(distance_tolerance_m=0.001).estimate(fused)

    assert diagnostics.status == "ready"
    assert diagnostics.candidate is not None
    assert diagnostics.candidate.inlier_count == 4
    assert diagnostics.candidate.normal.z == pytest.approx(1.0)
    assert diagnostics.candidate.rms_error_m == pytest.approx(0.0)


def test_dominant_plane_patch_extractor_returns_a_known_planar_footprint():
    fused = RoomPointCloudFusion(voxel_size_m=0.01).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=1, y=0, z=0),
                    Vector3(x=0, y=1, z=0),
                    Vector3(x=1, y=1, z=0),
                ],
            )
        ],
        room_id="lab",
    )

    diagnostics = DominantPlanePatchExtractor(distance_tolerance_m=0.001).extract(fused)

    assert diagnostics.status == "ready"
    assert diagnostics.patch is not None
    assert len(diagnostics.patch.polygon) == 4
    assert diagnostics.patch.area_m2 == pytest.approx(1.0)
    assert diagnostics.patch.inlier_count == 4


def test_plane_patch_semantic_hint_is_advisory_for_a_horizontal_patch():
    fused = RoomPointCloudFusion(voxel_size_m=0.01).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=1, y=0, z=0),
                    Vector3(x=0, y=1, z=0),
                    Vector3(x=1, y=1, z=0),
                ],
            )
        ],
        room_id="lab",
    )
    plane = DominantPlaneEstimator(distance_tolerance_m=0.001).estimate(fused)
    patch = DominantPlanePatchExtractor(distance_tolerance_m=0.001).extract(fused)

    hint = PlanePatchSemanticHintEvaluator().evaluate(plane.candidate, patch.patch, None)

    assert hint.status == "ready"
    assert hint.orientation == "horizontal"
    assert hint.suggested_surface_types == ["floor", "ceiling", "desk", "table"]
    assert hint.requires_operator_review is True


def test_plane_semantic_review_ranks_floor_ceiling_and_wall_candidates():
    patch = PlanePatchCandidate(
        polygon=[Vector3(x=0, y=0, z=0), Vector3(x=1, y=0, z=0), Vector3(x=0, y=1, z=0)],
        area_m2=0.5,
        inlier_count=3,
    )
    segments = RoomPlaneSegmentationDiagnostics(
        room_id="lab",
        status="ready",
        candidates=[
            SegmentedPlaneCandidate(
                index=1,
                plane=DominantPlaneCandidate(
                    origin=Vector3(x=0, y=0, z=0),
                    normal=Vector3(x=0, y=0, z=1),
                    inlier_count=10,
                    inlier_ratio=0.5,
                    rms_error_m=0.0,
                ),
                patch=patch,
            ),
            SegmentedPlaneCandidate(
                index=2,
                plane=DominantPlaneCandidate(
                    origin=Vector3(x=0, y=0, z=3),
                    normal=Vector3(x=0, y=0, z=1),
                    inlier_count=10,
                    inlier_ratio=0.5,
                    rms_error_m=0.0,
                ),
                patch=patch,
            ),
            SegmentedPlaneCandidate(
                index=3,
                plane=DominantPlaneCandidate(
                    origin=Vector3(x=1, y=0, z=1),
                    normal=Vector3(x=1, y=0, z=0),
                    inlier_count=10,
                    inlier_ratio=0.5,
                    rms_error_m=0.0,
                ),
                patch=patch,
            ),
        ],
    )

    review = RoomPlaneSemanticReviewEvaluator().evaluate(segments)

    assert review.status == "ready"
    assert [proposal.suggested_surface_types[0] for proposal in review.proposals] == ["floor", "ceiling", "wall"]
    assert review.requires_operator_review is True


def test_iterative_plane_segmenter_reports_high_quality_plane_candidates():
    fused = RoomPointCloudFusion(voxel_size_m=0.01).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=1, y=0, z=0),
                    Vector3(x=0, y=1, z=0),
                    Vector3(x=1, y=1, z=0),
                ],
            )
        ],
        room_id="lab",
    )

    diagnostics = IterativePlaneSegmenter(distance_tolerance_m=0.001).segment(fused)

    assert diagnostics.status == "ready"
    assert diagnostics.remaining_point_count == 0
    assert len(diagnostics.candidates) == 1
    assert diagnostics.candidates[0].patch.area_m2 == pytest.approx(1.0)


def test_iterative_plane_segmenter_separates_two_perpendicular_planes():
    fused = RoomPointCloudFusion(voxel_size_m=0.01).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=1, y=0, z=0),
                    Vector3(x=0, y=1, z=0),
                    Vector3(x=1, y=1, z=0),
                    Vector3(x=3, y=0, z=2),
                    Vector3(x=3, y=1, z=2),
                    Vector3(x=3, y=0, z=3),
                    Vector3(x=3, y=1, z=3),
                ],
            )
        ],
        room_id="lab",
    )

    diagnostics = IterativePlaneSegmenter(distance_tolerance_m=0.001).segment(fused)

    assert diagnostics.status == "ready"
    assert diagnostics.remaining_point_count == 0
    assert [candidate.plane.inlier_count for candidate in diagnostics.candidates] == [4, 4]


def test_room_scan_readiness_requires_sufficient_fused_evidence():
    world = SpatialWorld()
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[
                Vector3(x=0, y=0, z=0),
                Vector3(x=1, y=0, z=0),
                Vector3(x=2, y=0, z=0),
            ],
        )
    )

    readiness = RoomScanReadinessEvaluator(min_fused_points=3, min_plane_candidates=1).evaluate(
        world.room_point_cloud_diagnostics(),
        world.fused_room_point_cloud(),
        world.room_plane_segments(),
    )

    assert readiness.status == "unavailable"
    assert readiness.ready_for_metric_reconstruction is False
    assert "plane candidates" in " ".join(readiness.blockers).lower()


def test_room_scan_session_captures_unique_latest_frames_without_replacing_live_input():
    world = SpatialWorld()

    with pytest.raises(ValueError):
        world.capture_room_scan()
    assert world.start_room_scan("lab-scan").status == "active"
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[Vector3(x=0, y=0, z=0)],
        )
    )
    first_capture = world.capture_room_scan()
    duplicate_capture = world.capture_room_scan()
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-2",
            points=[Vector3(x=1, y=0, z=0)],
        )
    )
    second_capture = world.capture_room_scan()

    assert first_capture.captured_frame_count == 1
    assert duplicate_capture.skipped_duplicate_frame_count == 1
    assert second_capture.captured_frame_count == 2
    assert world.room_point_cloud_diagnostics().sources[0].frame_id == "frame-2"
    fused = world.fused_room_scan()
    assert fused.input_source_count == 1
    assert fused.input_point_count == 2
    restored_world = SpatialWorld()
    restored = restored_world.restore_room_scan(world.save_room_scan())
    assert restored.scan_id == "lab-scan"
    assert restored_world.fused_room_scan().input_point_count == 2


def test_room_scan_diagnostics_analyze_captured_point_cloud_history():
    world = SpatialWorld()
    world.start_room_scan("lab-scan")
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[
                Vector3(x=0, y=0, z=0),
                Vector3(x=1, y=0, z=0),
                Vector3(x=0, y=1, z=0),
                Vector3(x=1, y=1, z=0),
            ],
        )
    )
    world.capture_room_scan()

    plane = world.room_scan_dominant_plane()
    patch = world.room_scan_dominant_plane_patch()
    segments = world.room_scan_plane_segments()

    assert plane.status == "ready"
    assert patch.patch is not None
    assert segments.status == "ready"
    assert len(segments.candidates) == 1


def test_room_scan_coverage_classifies_captured_points_against_room_bounds():
    world = SpatialWorld()
    world.upsert_room_surface(
        Surface(
            id="floor",
            type="floor",
            origin=Vector3(x=0, y=0, z=0),
            normal=Vector3(x=0, y=0, z=1),
            polygon=[Vector3(x=0, y=0, z=0), Vector3(x=1, y=1, z=1)],
            confidence=1.0,
        )
    )
    world.start_room_scan("lab-scan")
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[Vector3(x=0.5, y=0.5, z=0.5), Vector3(x=2, y=2, z=2)],
        )
    )
    world.capture_room_scan()

    coverage = world.room_scan_coverage()

    assert coverage.status == "ready"
    assert coverage.inside_room_points == 1
    assert coverage.outside_room_points == 1
    assert coverage.unclassified_points == 0


def test_room_scan_reconstruction_evidence_requires_registered_source_provenance():
    world = SpatialWorld()
    world.start_room_scan("lab-scan")
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="lidar-1",
            frame_id="frame-1",
            source_coordinate_frame="LIDAR:lidar-1",
            points=[Vector3(x=0, y=0, z=0), Vector3(x=1, y=0, z=0)],
        )
    )
    world.capture_room_scan()

    evidence = world.room_scan_reconstruction_evidence()

    assert evidence.status == "ready"
    assert evidence.ready_for_operator_validation is True
    assert evidence.ready_for_metric_reconstruction is False
    assert evidence.registered_frame_count == 1
    assert evidence.source_coordinate_frames == ["LIDAR:lidar-1"]


def test_reviewed_captured_scan_patch_promotion_creates_a_semantic_surface():
    world = SpatialWorld()
    world.start_room_scan("lab-scan")
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[
                Vector3(x=0, y=0, z=0),
                Vector3(x=1, y=0, z=0),
                Vector3(x=0, y=1, z=0),
                Vector3(x=1, y=1, z=0),
            ],
        )
    )
    world.capture_room_scan()

    surface = world.promote_room_scan_plane_patch("captured-scan-floor", "floor")

    assert surface.type == "floor"
    assert surface.area_m2 == pytest.approx(1.0)
    assert world.room is not None
    assert world.room.floor_id == "captured-scan-floor"


def test_reviewed_plane_patch_promotion_creates_a_semantic_surface():
    world = SpatialWorld()
    world.rebuild_room("lab")
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="depth-1",
            frame_id="frame-1",
            points=[
                Vector3(x=0, y=0, z=0),
                Vector3(x=1, y=0, z=0),
                Vector3(x=0, y=1, z=0),
                Vector3(x=1, y=1, z=0),
            ],
        )
    )

    surface = world.promote_room_plane_patch("reconstructed-floor", "floor")

    assert surface.type == "floor"
    assert surface.area_m2 == pytest.approx(1.0)
    assert world.room is not None
    assert world.room.floor_id == "reconstructed-floor"


def test_reviewed_segmented_plane_promotion_uses_selected_candidate():
    world = SpatialWorld()
    world.ingest_room_point_cloud(
        RoomPointCloudFrame(
            sensor_id="lidar-1",
            frame_id="frame-1",
            points=[
                *[
                    Vector3(x=float(x), y=float(y), z=0.0)
                    for x in range(4)
                    for y in range(4)
                ],
                *[
                    Vector3(x=2.0, y=float(y), z=float(z))
                    for y in range(4)
                    for z in range(4)
                ],
            ],
        )
    )

    segments = world.room_plane_segments()
    vertical = next(
        candidate
        for candidate in segments.candidates
        if abs(candidate.plane.normal.z) < 0.2
    )
    surface = world.promote_room_plane_segment(vertical.index, "reconstructed-wall", "wall")

    assert surface.type == "wall"
    assert abs(surface.normal.z) < 0.2
    assert surface.area_m2 == pytest.approx(9.0)
    assert world.room is not None
    assert "reconstructed-wall" in world.room.wall_ids


def test_plane_patch_promotion_rejects_tiny_footprints():
    fused = RoomPointCloudFusion(voxel_size_m=0.0001).fuse(
        [
            RoomPointCloudFrame(
                sensor_id="depth-1",
                frame_id="frame-1",
                points=[
                    Vector3(x=0, y=0, z=0),
                    Vector3(x=0.001, y=0, z=0),
                    Vector3(x=0, y=0.001, z=0),
                    Vector3(x=0.001, y=0.001, z=0),
                ],
            )
        ]
    )

    promoter = PlanePatchPromoter()

    assert promoter.readiness(fused).ready is False
    assert "area" in " ".join(promoter.readiness(fused).reasons).lower()
    with pytest.raises(ValueError):
        promoter.promote(fused, "tiny-floor", "floor")
