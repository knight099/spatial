from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Any

import cv2
import numpy as np

from core.health.metrics import MetricsRecorder
from devices.cameras.diagnostics import CameraDiagnostics
from devices.sensors.base import Observation, SensorCapabilities


class OpenCVCamera:
    """RGB USB camera adapter. OpenCV types stop at this device boundary."""

    capabilities = SensorCapabilities(rgb=True)

    def __init__(
        self,
        camera_id: str = "opencv-camera-0",
        device_index: int = 0,
        resolution: tuple[int, int] | None = None,
        mirrored: bool = False,
        reconnect_after_failures: int = 3,
        reconnect_cooldown_s: float = 1.0,
        capture_factory: Callable[[int], Any] = cv2.VideoCapture,
    ) -> None:
        if reconnect_after_failures <= 0 or reconnect_cooldown_s < 0:
            raise ValueError("OpenCV reconnect settings must be non-negative and require at least one failure")
        self.id = camera_id
        self.device_index = device_index
        self.requested_resolution = resolution
        self.mirrored = mirrored
        self._capture_factory = capture_factory
        self._capture: Any | None = None
        self._running = False
        self._latest: Observation | None = None
        self._last_capture_monotonic: float | None = None
        self._last_reconnect_monotonic: float | None = None
        self._fps = 0.0
        self._dropped_frames = 0
        self._consecutive_failures = 0
        self._reconnect_count = 0
        self._last_error: str | None = None
        self._reconnect_after_failures = reconnect_after_failures
        self._reconnect_cooldown_s = reconnect_cooldown_s
        self.metrics = MetricsRecorder()

    async def start(self) -> None:
        if self._running:
            return
        capture = self._capture_factory(self.device_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open RGB camera at index {self.device_index}")
        if self.requested_resolution is not None:
            width, height = self.requested_resolution
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture = capture
        self._running = True
        self._consecutive_failures = 0
        self._last_error = None

    async def stop(self) -> None:
        self._running = False
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def get_observation(self) -> Observation | None:
        if not self._running:
            return None
        if self._capture is None:
            self._attempt_reconnect()
            if self._capture is None:
                return None
        started = monotonic()
        ok, frame = self._capture.read()
        capture_timestamp = datetime.now(UTC)
        if not ok or frame is None:
            self._dropped_frames += 1
            self._consecutive_failures += 1
            self._last_error = "OpenCV capture read failed"
            if self._consecutive_failures >= self._reconnect_after_failures:
                self._attempt_reconnect()
            return None
        if self.mirrored:
            frame = cv2.flip(frame, 1)
        now = monotonic()
        if self._last_capture_monotonic is not None:
            interval = now - self._last_capture_monotonic
            if interval > 0:
                instantaneous_fps = 1 / interval
                self._fps = instantaneous_fps if self._fps == 0 else self._fps * 0.9 + instantaneous_fps * 0.1
        self._last_capture_monotonic = now
        self._consecutive_failures = 0
        self._last_error = None
        observation = Observation(
            sensor_id=self.id,
            timestamp=capture_timestamp,
            sensor_timestamp=capture_timestamp,
            capture_timestamp=capture_timestamp,
            processing_timestamp=datetime.now(UTC),
            rgb=frame,
            metadata={"width": int(frame.shape[1]), "height": int(frame.shape[0]), "source": "opencv", "mirrored": self.mirrored},
        )
        self._latest = observation
        self.metrics.record("capture", (monotonic() - started) * 1000)
        return observation

    def get_rgb_frame(self) -> np.ndarray | None:
        return None if self._latest is None else self._latest.rgb

    def get_resolution(self) -> tuple[int, int]:
        if self._latest is not None and self._latest.rgb is not None:
            return int(self._latest.rgb.shape[1]), int(self._latest.rgb.shape[0])
        if self.requested_resolution is not None:
            return self.requested_resolution
        return 0, 0

    def get_fps(self) -> float:
        return self._fps

    def get_intrinsics(self) -> dict[str, float | int] | None:
        return None

    def diagnostics(self) -> CameraDiagnostics:
        last_capture = self.metrics.metrics[-1].duration_ms if self.metrics.metrics else 0.0
        return CameraDiagnostics(
            camera_id=self.id,
            connected=self._running and self._capture is not None,
            resolution=self.get_resolution(),
            fps=self.get_fps(),
            dropped_frames=self._dropped_frames,
            capture_latency_ms=last_capture,
            consecutive_failures=self._consecutive_failures,
            reconnect_count=self._reconnect_count,
            last_error=self._last_error,
        )

    def _attempt_reconnect(self) -> None:
        if not self._running:
            return
        now = monotonic()
        if (
            self._last_reconnect_monotonic is not None
            and now - self._last_reconnect_monotonic < self._reconnect_cooldown_s
        ):
            return
        self._last_reconnect_monotonic = now
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        capture = self._capture_factory(self.device_index)
        if not capture.isOpened():
            capture.release()
            self._last_error = "OpenCV camera reconnect failed"
            return
        if self.requested_resolution is not None:
            width, height = self.requested_resolution
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture = capture
        self._reconnect_count += 1
        self._consecutive_failures = 0
        self._last_error = None
