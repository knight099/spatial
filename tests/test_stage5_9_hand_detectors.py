"""Stage 5.9 Task 1: one hand detector per camera, and all of them at once.

Two defects, both read from the tree and one reproduced on the Tasks API before this file
existed. `context.hand_detector` was a single `cached_property` handed every camera's frames
in turn, and MediaPipe's `VIDEO` mode is stateful: it carries a tracking ROI between calls
and requires the timestamp of each frame to be greater than the last one *that instance*
was given. Interleaving two cameras through one instance therefore either raises —
`ValueError: Input timestamp must be monotonically increasing` — or, on the legacy
`mp.solutions` graph, silently pollutes each camera's tracking state with the other's,
which is worse because nothing says so.

The second defect is in the same three lines: detection was awaited inside a `for` loop, so
N cameras cost N × ~20 ms against a 33.3 ms perception period. These are `to_thread` calls
into native code that releases the GIL, so they genuinely overlap when gathered.

No MediaPipe here, and no model bundle. `VideoModeDetector` is a stand-in that enforces the
one rule of the real thing, and `Barrier` is what makes "concurrently" a measurement rather
than a hope: it can only be satisfied if two detections are in flight at the same moment.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from apps.spatial_server.context import ServerContext
from apps.spatial_server.perception import perception_cycle
from core.config import settings
from core.interaction.models import REQUIRED_HAND_JOINTS, Handedness, HandState
from devices.sensors.base import Observation
from providers.vision.contours import ContourObjectDetector
from providers.vision.hands import MediaPipeHandDetector
from tests.test_stage0_pipeline import FakeCamera

# A fixed instant, so a frame's capture time is a test input rather than the clock's mood.
EPOCH = datetime(2026, 9, 4, 9, 0, tzinfo=UTC)


class StampedCamera(FakeCamera):
    """`FakeCamera`, but its frames carry a stated capture time.

    Two cameras on one desk are not synchronised — `camera_time_offsets_ms` exists because
    they are not — so which of them captured earlier is a property of the desk, not of the
    order the loop happens to read them in.
    """

    def __init__(self, camera_id: str, *, capture_offset_ms: float) -> None:
        super().__init__(camera_id)
        self._offset_ms = capture_offset_ms

    def get_observation(self) -> Observation | None:
        observation = super().get_observation()
        assert observation is not None
        stamp = EPOCH + timedelta(milliseconds=self._offset_ms)
        return observation.model_copy(
            update={
                "timestamp": stamp,
                "sensor_timestamp": stamp,
                "capture_timestamp": stamp,
                "processing_timestamp": stamp,
            }
        )


class Barrier:
    """Satisfied only if `count` detections are in flight *simultaneously*.

    Counting arrivals is not enough, and the first version of this class made exactly that
    mistake: a serialized pipeline arrives `count` times too, just one at a time, so the
    last arrival found the tally full and reported an overlap that never happened. So the
    last arrival asks how many callers are *still waiting* — under a serialized pipeline the
    earlier ones have already timed out and left, and `overlapped` stays False.
    """

    def __init__(self, count: int, *, timeout_s: float = 0.25) -> None:
        self._count = count
        self._timeout_s = timeout_s
        self._waiting = 0
        self._all_here = asyncio.Event()
        self.overlapped = False

    async def arrive(self) -> None:
        if self._waiting >= self._count - 1:
            self.overlapped = self._waiting == self._count - 1
            self._all_here.set()
            return
        self._waiting += 1
        try:
            await asyncio.wait_for(self._all_here.wait(), self._timeout_s)
        except TimeoutError:
            self._waiting -= 1


def one_hand() -> HandState:
    return HandState(
        id="hand_001",
        landmarks_2d={joint: (0.5, 0.5) for joint in REQUIRED_HAND_JOINTS},
        palm_position_2d=(0.5, 0.5),
        handedness=Handedness.right,
        confidence=0.9,
    )


class VideoModeDetector:
    """A MediaPipe `VIDEO`-mode detector's one stateful rule, and nothing else.

    Records which cameras' frames it was handed, so "this instance saw two cameras" is
    directly assertable rather than inferred from a raise.
    """

    MESSAGE = "Input timestamp must be monotonically increasing"

    def __init__(self, *, barrier: Barrier | None = None) -> None:
        self._last_ms: float | None = None
        self._barrier = barrier
        # Two lists, because a refusal is not a sighting: `offered` is every frame this
        # instance was handed, `sensor_ids` only the ones it accepted.
        self.offered: list[str] = []
        self.sensor_ids: list[str] = []

    async def detect(self, observation: Observation) -> list[HandState]:
        assert observation.capture_timestamp is not None
        self.offered.append(observation.sensor_id)
        stamp_ms = observation.capture_timestamp.timestamp() * 1000.0
        if self._last_ms is not None and stamp_ms <= self._last_ms:
            raise ValueError(self.MESSAGE)
        self._last_ms = stamp_ms
        self.sensor_ids.append(observation.sensor_id)
        if self._barrier is not None:
            await self._barrier.arrive()
        return [one_hand()]


def two_camera_context(
    detectors: dict[str, VideoModeDetector],
) -> tuple[ServerContext, StampedCamera, StampedCamera]:
    """A desk with two cameras, the later-capturing one primary.

    The primary captured *after* the secondary, which is the ordering a shared instance
    cannot survive: the loop reads the primary first, so the secondary's frame arrives with
    an older timestamp. A real desk has no say in which camera's shutter fires first.
    """
    primary = StampedCamera("fake-camera-primary", capture_offset_ms=10.0)
    secondary = StampedCamera("fake-camera-secondary", capture_offset_ms=0.0)
    context = ServerContext.create()
    context.__dict__["camera"] = primary
    context.__dict__["cameras"] = [primary, secondary]
    context.__dict__["detector"] = ContourObjectDetector()
    context.__dict__["hand_detectors"] = detectors
    return context, primary, secondary


async def test_two_cameras_cannot_share_one_detector_instance() -> None:
    """The reproduction: one instance, two cameras, and MediaPipe's own refusal."""
    shared = VideoModeDetector()
    context, primary, secondary = two_camera_context(
        {primary_id: shared for primary_id in ("fake-camera-primary", "fake-camera-secondary")}
    )
    await perception_cycle(context)
    # Paired positive: the cycle really reached hand detection with *both* frames, so the
    # failure below is the shared instance and not an empty pipeline. Only the first was
    # accepted — the second camera's frame is older, and one instance has one clock.
    assert shared.offered == [primary.id, secondary.id]
    assert shared.sensor_ids == [primary.id]
    assert context.perception_failures == 1
    # And the desk got no hands at all out of a cycle in which two were visible.
    assert list(context.world.hands) == []

    with pytest.raises(ValueError, match=VideoModeDetector.MESSAGE):
        await shared.detect(secondary.get_observation() or Observation(sensor_id="x", timestamp=EPOCH))


async def test_a_detector_per_camera_survives_the_same_frames() -> None:
    """The fix: same two cameras, same timestamps, one instance each."""
    detectors = {
        "fake-camera-primary": VideoModeDetector(),
        "fake-camera-secondary": VideoModeDetector(),
    }
    context, primary, secondary = two_camera_context(detectors)
    await perception_cycle(context)
    assert context.perception_failures == 0
    # Each instance saw exactly its own camera, which is the whole claim.
    assert detectors[primary.id].sensor_ids == [primary.id]
    assert detectors[secondary.id].sensor_ids == [secondary.id]
    # Both cameras' hands reached the world, the secondary's under its own namespaced id.
    assert sorted(context.world.hands) == [
        "fake-camera-secondary:hand_001",
        "hand_001",
    ]


async def test_per_camera_detection_runs_concurrently() -> None:
    """Three cameras, one barrier: the third arrival is what releases the first."""
    barrier = Barrier(3)
    ids = ["fake-camera-primary", "fake-camera-secondary", "fake-camera-third"]
    detectors = {camera_id: VideoModeDetector(barrier=barrier) for camera_id in ids}
    context, _, _ = two_camera_context(detectors)
    third = StampedCamera("fake-camera-third", capture_offset_ms=5.0)
    context.__dict__["cameras"].append(third)
    await perception_cycle(context)
    assert context.perception_failures == 0
    assert barrier.overlapped is True
    assert len(context.world.hands) == 3


def test_the_detector_collection_holds_one_instance_per_camera() -> None:
    """Built the way `perceptions` is, and distinct — not one object under three keys."""
    settings.hand_tracking = True
    try:
        context = ServerContext.create()
        context.__dict__["cameras"] = [FakeCamera("a"), FakeCamera("b")]
        detectors = context.hand_detectors
        assert sorted(detectors) == ["a", "b"]
        assert all(isinstance(item, MediaPipeHandDetector) for item in detectors.values())
        assert detectors["a"] is not detectors["b"]
    finally:
        settings.hand_tracking = False


def test_no_detectors_at_all_when_hand_tracking_is_off() -> None:
    """The default on every desk in this repository: an empty mapping, not a `None` entry."""
    assert settings.hand_tracking is False
    context = ServerContext.create()
    context.__dict__["cameras"] = [FakeCamera("a")]
    assert context.hand_detectors == {}
