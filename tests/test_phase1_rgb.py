from datetime import UTC, datetime

import numpy as np

from core.events.bus import EventBus
from core.perception.rgb import BasicRGBPerception, Detection2D
from core.world.world import SpatialWorld
from devices.cameras.discovery import OpenCVCameraDiscovery
from devices.cameras.opencv import OpenCVCamera
from devices.sensors.base import Observation
from devices.sensors.replay import RecordedObservationSource
from providers.vision.contours import ContourObjectDetector


class FakeCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        return True, self.frame

    def set(self, property_id: int, value: int) -> bool:
        return True

    def release(self) -> None:
        self.released = True


def test_opencv_discovery_reports_opened_devices_and_releases_rejected_ones():
    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    captures: dict[int, FakeCapture] = {}

    class ClosedCapture(FakeCapture):
        def isOpened(self) -> bool:
            return False

    def capture_factory(index: int) -> FakeCapture:
        capture = FakeCapture(frame) if index == 1 else ClosedCapture(frame)
        captures[index] = capture
        return capture

    cameras = OpenCVCameraDiscovery(capture_factory).discover(
        2,
        active_cameras={0: ("opencv-camera-0", (1280, 720))},
    )

    assert [(item.device_index, item.active, item.resolution) for item in cameras] == [
        (0, True, (1280, 720)),
        (1, False, (8, 4)),
    ]
    assert captures[1].released is True
    assert captures[2].released is True


def test_opencv_discovery_stops_after_bounded_unavailable_devices():
    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    probed_indices: list[int] = []

    class ClosedCapture(FakeCapture):
        def isOpened(self) -> bool:
            return False

    def capture_factory(index: int) -> FakeCapture:
        probed_indices.append(index)
        return ClosedCapture(frame)

    cameras = OpenCVCameraDiscovery(capture_factory).discover(
        8,
        active_cameras={0: ("opencv-camera-0", (1280, 720))},
        max_consecutive_unavailable=2,
    )

    assert [camera.device_index for camera in cameras] == [0]
    assert probed_indices == [1, 2]


async def test_opencv_camera_reconnects_after_a_bounded_read_failure():
    frame = np.zeros((4, 8, 3), dtype=np.uint8)

    class FailedReadCapture(FakeCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            return False, None

    captures = iter([FailedReadCapture(frame), FakeCapture(frame)])
    camera = OpenCVCamera(
        capture_factory=lambda _: next(captures),
        reconnect_after_failures=1,
        reconnect_cooldown_s=0,
    )
    await camera.start()

    assert camera.get_observation() is None
    observation = camera.get_observation()

    assert observation is not None
    diagnostics = camera.diagnostics()
    assert diagnostics.dropped_frames == 1
    assert diagnostics.reconnect_count == 1
    assert diagnostics.consecutive_failures == 0
    assert diagnostics.last_error is None


async def test_opencv_adapter_normalizes_rgb_frame_and_timestamps():
    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    captures: list[FakeCapture] = []

    def capture_factory(_: int) -> FakeCapture:
        capture = FakeCapture(frame)
        captures.append(capture)
        return capture

    camera = OpenCVCamera(
        capture_factory=capture_factory,
        resolution=(8, 4),
    )
    await camera.start()
    await camera.start()
    observation = camera.get_observation()
    await camera.stop()
    assert observation is not None
    assert observation.rgb is frame
    assert observation.depth is None
    assert observation.sensor_timestamp == observation.capture_timestamp
    assert observation.processing_timestamp is not None
    assert camera.get_resolution() == (8, 4)
    assert len(captures) == 1


async def test_basic_rgb_perception_assigns_stable_id_across_frames():
    first = np.zeros((100, 100, 3), dtype=np.uint8)
    first[20:50, 20:50] = 255
    second = np.zeros((100, 100, 3), dtype=np.uint8)
    second[22:52, 22:52] = 255
    detector = ContourObjectDetector(min_area=10)
    perception = BasicRGBPerception(detector)
    timestamp = datetime.now(UTC)
    result_one = await perception.process(Observation(sensor_id="camera_01", timestamp=timestamp, rgb=first))
    result_two = await perception.process(Observation(sensor_id="camera_01", timestamp=timestamp, rgb=second))
    assert result_one.objects[0].id == result_two.objects[0].id
    assert result_two.objects[0].observation_sources == ["camera_01"]


async def test_basic_rgb_perception_does_not_duplicate_on_missed_frame():
    frames = iter([
        [Detection2D("bottle", 0.9, (0.5, 0.5), (0.4, 0.4, 0.2, 0.2))],
        [],
        [Detection2D("bottle", 0.9, (0.51, 0.5), (0.41, 0.4, 0.2, 0.2))],
    ])

    class Detector:
        async def detect(self, observation: Observation) -> list[Detection2D]:
            return next(frames)

    perception = BasicRGBPerception(Detector())
    observation = Observation(sensor_id="camera_01", timestamp=datetime.now(UTC), rgb=np.zeros((10, 10, 3), dtype=np.uint8))
    first = await perception.process(observation)
    await perception.process(observation)
    third = await perception.process(observation)
    assert first.objects[0].id == third.objects[0].id


async def test_basic_rgb_perception_suppresses_duplicate_detections():
    class Detector:
        async def detect(self, observation: Observation) -> list[Detection2D]:
            return [
                Detection2D("person", 0.9, (0.5, 0.5), (0.4, 0.3, 0.2, 0.4)),
                Detection2D("person", 0.6, (0.51, 0.5), (0.41, 0.31, 0.2, 0.4)),
            ]

    perception = BasicRGBPerception(Detector())
    observation = Observation(sensor_id="camera_01", timestamp=datetime.now(UTC), rgb=np.zeros((10, 10, 3), dtype=np.uint8))
    result = await perception.process(observation)
    assert len(result.objects) == 1


async def test_basic_rgb_perception_suppresses_separated_person_duplicates():
    class Detector:
        async def detect(self, observation: Observation) -> list[Detection2D]:
            return [
                Detection2D("person", 0.9, (0.40, 0.5), (0.30, 0.25, 0.2, 0.5)),
                Detection2D("person", 0.6, (0.52, 0.5), (0.42, 0.25, 0.2, 0.5)),
            ]

    perception = BasicRGBPerception(Detector())
    observation = Observation(sensor_id="camera_01", timestamp=datetime.now(UTC), rgb=np.zeros((10, 10, 3), dtype=np.uint8))
    result = await perception.process(observation)
    assert len(result.objects) == 1


async def test_recorded_rgb_replay_reproduces_detections_ids_and_events():
    frames = [
        Observation(
            sensor_id="recorded-camera",
            timestamp=datetime(2026, 8, 31, 12, index, tzinfo=UTC),
            metadata={"frame": index},
        )
        for index in range(3)
    ]
    detections = [
        [Detection2D("cup", 0.92, (0.40, 0.50), (0.30, 0.35, 0.20, 0.30))],
        [Detection2D("cup", 0.93, (0.46, 0.50), (0.36, 0.35, 0.20, 0.30))],
        [Detection2D("cup", 0.94, (0.52, 0.50), (0.42, 0.35, 0.20, 0.30))],
    ]

    class ScriptedDetector:
        async def detect(self, observation: Observation) -> list[Detection2D]:
            return detections[int(observation.metadata["frame"])]

    async def replay_once() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        replay = RecordedObservationSource("recorded-camera", frames)
        perception = BasicRGBPerception(ScriptedDetector())
        world = SpatialWorld(EventBus())
        detection_log: list[dict[str, object]] = []
        await replay.start()
        while (observation := replay.get_observation()) is not None:
            result = await perception.process(observation)
            detection_log.extend(item.model_dump(mode="json") for item in result.objects)
            world.apply_perception(result)
        # The bounded timeline replaced `core/history`'s unbounded event store. Its
        # `at_s` values come from a monotonic clock and so differ between runs; the
        # kinds and object ids are the part replay determinism is about.
        events: list[dict[str, object]] = [
            {"kind": str(event.kind), "object_id": event.object_id}
            for event in world.timeline.since(0.0)
        ]
        return detection_log, events

    first_detections, first_events = await replay_once()
    second_detections, second_events = await replay_once()

    assert first_detections == second_detections
    assert first_events == second_events
    assert [detection["id"] for detection in first_detections] == ["object_001"] * 3
    assert [event["kind"] for event in first_events] == [
        "object_appeared",
        "object_moved",
        "object_moved",
    ]
