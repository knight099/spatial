"""Stage 5.7 Task 6: a camera the desk reaches over the network.

Nothing here opens a socket. `FakeStream` stands in for `cv2.VideoCapture`, which is the
seam both `OpenCVCamera` and `NetworkCamera` already take as a constructor argument.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from apps.spatial_server.context import ServerContext
from apps.spatial_server.perception import perception_cycle
from apps.spatial_server.settings_parsing import parse_camera_network_urls
from core.config import settings
from core.telemetry import STAGE0_BUDGETS
from devices.cameras.discovery import OpenCVCameraDiscovery
from devices.cameras.network import (
    CAPTURE_STAGE,
    FRAME_LATENCY_LIMITS,
    NetworkCamera,
    disqualified_features,
    redact_url,
    stream_transport,
)
from devices.cameras.protocol import RGBDCamera
from devices.sensors.base import Observation, Sensor
from providers.vision.contours import ContourObjectDetector

SECRET_URL = "rtsp://operator:hunter2@192.168.1.90:554/stream1"
PASSWORD = "hunter2"
REDACTED_URL = "rtsp://operator:***@192.168.1.90:554/stream1"


def _frame() -> NDArray[np.uint8]:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[80:160, 100:200] = 255
    return frame


class FakeStream:
    """A `cv2.VideoCapture` stand-in with a bounded number of frames."""

    def __init__(self, frames: int = 1000, opened: bool = True, read_delay_s: float = 0.0) -> None:
        self._remaining = frames
        self._opened = opened
        self._read_delay_s = read_delay_s
        self.released = False

    def isOpened(self) -> bool:  # `cv2`'s own spelling of the method name.
        return self._opened

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        if self._read_delay_s:
            time.sleep(self._read_delay_s)
        if self._remaining <= 0:
            return False, None
        self._remaining -= 1
        return True, _frame()

    def release(self) -> None:
        self.released = True


class StreamFactory:
    """Hands out the given streams in order, then an unopenable one."""

    def __init__(self, *streams: FakeStream) -> None:
        self._streams = list(streams)
        self.urls: list[str] = []

    def __call__(self, url: str) -> Any:
        self.urls.append(url)
        if self._streams:
            return self._streams.pop(0)
        return FakeStream(frames=0, opened=False)


def _protocol_members(protocol: type) -> set[str]:
    return set(getattr(protocol, "__annotations__", {})) | {
        name
        for name, value in vars(protocol).items()
        if callable(value) and not name.startswith("_")
    }


def _context_with(camera: NetworkCamera) -> ServerContext:
    context = ServerContext.create()
    context.__dict__["camera"] = camera
    context.__dict__["cameras"] = [camera]
    context.__dict__["detector"] = ContourObjectDetector()
    context.__dict__["hand_detectors"] = {}
    return context


def test_a_network_camera_satisfies_the_port() -> None:
    """The port the perception loop actually consumes is `Sensor`, so check that one."""
    members = _protocol_members(Sensor)
    # Paired positive: the walk found the whole port, so the loop below is not vacuous.
    assert members == {"id", "capabilities", "start", "stop", "get_observation"}
    camera = NetworkCamera(SECRET_URL, capture_factory=StreamFactory(FakeStream()))
    for name in members:
        assert hasattr(camera, name), name
    assert camera.capabilities.rgb is True
    assert camera.capabilities.depth is False
    # And it deliberately does *not* claim `RGBDCamera`: an RGB stream has no depth, and a
    # `get_point_cloud` returning zeros is invented geometry the world model would ingest.
    rgbd_only = _protocol_members(RGBDCamera) - members
    assert "get_point_cloud" in rgbd_only
    assert sorted(name for name in rgbd_only if hasattr(camera, name)) == [
        "get_intrinsics",
        "get_rgb_frame",
    ]
    assert camera.get_intrinsics() is None


async def test_a_dropped_stream_degrades_rather_than_raises() -> None:
    """Frames stop, the camera reports unavailable, and the desk keeps running."""
    factory = StreamFactory(FakeStream(frames=1))
    camera = NetworkCamera(SECRET_URL, camera_id="network-camera-0", capture_factory=factory)
    await camera.start()
    context = _context_with(camera)
    await perception_cycle(context)
    # Paired positive: the loop really pulled a frame through, so what follows is a stream
    # that stopped rather than a camera nothing ever read.
    assert len(list(context.world.objects.all())) == 1
    assert camera.diagnostics().dropped_frames == 0
    for _ in range(3):
        await perception_cycle(context)
    diagnostics = camera.diagnostics()
    assert diagnostics.dropped_frames == 3
    # Three failures hit `reconnect_after_failures`, and the replacement stream will not
    # open, so the camera says so instead of pretending to be connected.
    assert diagnostics.connected is False
    assert diagnostics.reconnect_count == 0
    assert diagnostics.last_error is not None
    # A stream that stopped is not an exception: the swallow counter must stay still, or
    # every network hiccup would read as a broken desk.
    assert context.perception_failures == 0
    assert len(list(context.world.objects.all())) == 1


async def test_latency_is_measured_and_published() -> None:
    camera = NetworkCamera(
        SECRET_URL, capture_factory=StreamFactory(FakeStream(read_delay_s=0.003))
    )
    unmeasured = camera.latency_report()
    # An unmeasured budget fails, and disqualifies everything: nothing has been observed.
    assert unmeasured.budget.samples == 0
    assert unmeasured.budget.ok is False
    assert len(unmeasured.disqualified_features) == len(FRAME_LATENCY_LIMITS)
    await camera.start()
    for _ in range(5):
        assert camera.get_observation() is not None
    report = camera.latency_report()
    assert report.budget.samples == 5
    # Both sides: a 3 ms read cannot measure below 1 ms, and must not be reported as the
    # initialiser 0.0 either.
    assert 1.0 < report.budget.measured_ms < 100.0
    assert report.budget.ok is True
    assert report.disqualified_features == ()
    assert report.source == REDACTED_URL
    assert report.transport == "rtsp"


def test_a_slow_stream_disqualifies_features_and_moves_no_budget() -> None:
    assert disqualified_features(33.9) == ()
    assert disqualified_features(34.0) == ("touch",)
    assert disqualified_features(120.0) == ("touch", "hand_tracking")
    assert disqualified_features(600.0) == ("touch", "hand_tracking", "verification")
    # The Stage 0 table is untouched: a slower camera does not make a slower desk
    # acceptable, so this stage publishes a figure rather than widening a limit.
    assert len(STAGE0_BUDGETS) == 7
    assert CAPTURE_STAGE not in {budget.name for budget in STAGE0_BUDGETS}
    assert {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS} == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }


async def test_credentials_never_appear_in_a_log_or_a_diagnostic(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert redact_url(SECRET_URL) == REDACTED_URL
    # Paired positive: a URL with no password is returned untouched, so the function is
    # redacting a credential rather than mangling every URL it sees.
    assert redact_url("rtsp://192.168.1.90:554/stream1") == "rtsp://192.168.1.90:554/stream1"
    camera = NetworkCamera(SECRET_URL, capture_factory=StreamFactory(FakeStream(frames=1)))
    assert PASSWORD not in repr(camera)
    assert REDACTED_URL in repr(camera)
    diagnostics = camera.diagnostics()
    assert diagnostics.source == REDACTED_URL
    assert PASSWORD not in diagnostics.model_dump_json()
    await camera.start()
    observation = camera.get_observation()
    assert observation is not None
    assert observation.metadata["url"] == REDACTED_URL
    with caplog.at_level(logging.DEBUG):
        # The stream is dry now, so this is the failure path: an error message, a failed
        # reconnect, and nothing in either that a journal must not hold.
        assert camera.get_observation() is None
    last_error = camera.diagnostics().last_error
    assert last_error is not None
    assert PASSWORD not in last_error
    assert REDACTED_URL in last_error
    assert PASSWORD not in caplog.text
    # An unopenable stream raises on `start`, and that message reaches a log too.
    with pytest.raises(RuntimeError) as raised:
        await NetworkCamera(SECRET_URL, capture_factory=StreamFactory()).start()
    assert PASSWORD not in str(raised.value)
    assert REDACTED_URL in str(raised.value)


def test_discovery_reports_a_stream_beside_a_local_device() -> None:
    """One discoverer, because `cv2.VideoCapture` takes an index or a URL."""
    discovery = OpenCVCameraDiscovery(
        capture_factory=lambda index: FakeStream() if index == 0 else FakeStream(0, opened=False),
        network_capture_factory=StreamFactory(FakeStream()),
    )
    cameras = discovery.discover(2, network_urls=[SECRET_URL])
    assert len(cameras) == 2
    local, stream = cameras
    assert local.device_index == 0
    assert local.driver == "opencv"
    assert local.transport == "usb"
    assert local.source is None
    assert stream.device_index is None
    assert stream.driver == "network"
    assert stream.transport == "rtsp"
    assert stream.source == REDACTED_URL
    assert stream.available is True
    assert stream.resolution == (320, 240)
    assert stream.limitation is not None
    assert PASSWORD not in stream.model_dump_json()


def test_a_stream_that_does_not_answer_is_reported_unavailable() -> None:
    discovery = OpenCVCameraDiscovery(
        capture_factory=lambda index: FakeStream(0, opened=False),
        network_capture_factory=StreamFactory(FakeStream(frames=0)),
    )
    cameras = discovery.discover(0, network_urls=[SECRET_URL])
    assert len(cameras) == 1
    assert cameras[0].available is False
    assert cameras[0].resolution is None
    # And it is still listed: "we cannot reach the camera you configured" is an answer an
    # operator needs, and dropping the row would look like a station with no camera set.
    assert cameras[0].source == REDACTED_URL


def test_a_bad_stream_url_is_refused_at_startup_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "camera_network_urls", f"{SECRET_URL}, http://desk.local/mjpeg")
    assert parse_camera_network_urls() == [SECRET_URL, "http://desk.local/mjpeg"]
    monkeypatch.setattr(settings, "camera_network_urls", "ftp://192.168.1.90/stream")
    with pytest.raises(ValueError, match="SPATIAL_CAMERA_NETWORK_URLS"):
        parse_camera_network_urls()
    # A scheme with no host is refused too: `cv2` would block on it rather than fail.
    monkeypatch.setattr(settings, "camera_network_urls", "rtsp:///stream")
    with pytest.raises(ValueError, match="must name a host"):
        parse_camera_network_urls()
    monkeypatch.setattr(settings, "camera_network_urls", "")
    assert parse_camera_network_urls() == []


def test_bluetooth_is_answered_in_the_module_rather_than_left_as_a_gap() -> None:
    """The next reader must not go looking for a Bluetooth adapter that will never exist."""
    from devices.cameras import network

    docstring = network.__doc__
    assert docstring is not None
    assert "Bluetooth is deliberately not implemented" in docstring
    with pytest.raises(ValueError, match="must use one of"):
        stream_transport("bluetooth://00:11:22:33:44:55/video")


async def test_an_observation_from_a_stream_is_indistinguishable_downstream() -> None:
    """The world model must not learn how the frame arrived, only that it did."""
    camera = NetworkCamera(SECRET_URL, capture_factory=StreamFactory(FakeStream()))
    await camera.start()
    observation = camera.get_observation()
    assert isinstance(observation, Observation)
    assert observation.rgb is not None
    assert observation.rgb.shape == (240, 320, 3)
    assert observation.depth is None
    assert observation.capture_timestamp is not None
    assert observation.capture_timestamp <= datetime.now(UTC)
    assert observation.metadata["source"] == "network"
    assert observation.metadata["transport"] == "rtsp"
