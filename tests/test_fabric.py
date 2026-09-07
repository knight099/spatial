from datetime import UTC, datetime

from core.projection.models import ProjectionCommand, ProjectionTarget
from core.projection.scheduler import FirstVisibleProjectorScheduler
from core.world.registries import ProjectorDescriptor, SensorDescriptor, SensorRegistry
from devices.sensors.base import Observation, SensorCapabilities


def test_sensor_registry_is_count_and_vendor_agnostic():
    registry = SensorRegistry()
    registry.register(SensorDescriptor(id="camera_01", type="rgb_camera", capabilities=SensorCapabilities(rgb=True)))
    registry.register(SensorDescriptor(id="camera_02", type="stereo", capabilities=SensorCapabilities(depth=True, point_cloud=True)))
    assert [item.id for item in registry.all()] == ["camera_01", "camera_02"]
    sensor = registry.get("camera_02")
    assert sensor is not None
    assert sensor.capabilities.point_cloud


def test_scheduler_selects_connected_visible_projectors_for_semantic_target():
    command = ProjectionCommand(overlay="border", target=ProjectionTarget(object_id="cup_001"))
    projectors = [
        ProjectorDescriptor(id="p1", resolution=(1920, 1080), connected=True, visibility=1),
        ProjectorDescriptor(id="p2", resolution=(1920, 1080), connected=False, visibility=1),
    ]
    assert FirstVisibleProjectorScheduler().select(command, projectors) == ["p1"]


def test_observation_preserves_sensor_capture_and_processing_times():
    now = datetime.now(UTC)
    observation = Observation(sensor_id="camera_01", timestamp=now, sensor_timestamp=now, capture_timestamp=now, processing_timestamp=now)
    assert observation.sensor_timestamp == now
    assert observation.processing_timestamp == now
