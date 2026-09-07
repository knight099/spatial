"""An RGB camera reached over the network: RTSP, HTTP or MJPEG.

This is the same port `OpenCVCamera` implements — `devices.sensors.base.Sensor`, which is
what `perception_cycle` actually consumes — over a URL instead of a device index. A desk
whose camera cannot be reached by a USB cable (a ceiling mount, a second bench, a phone on
its own tripod) gets an eye through here and nothing else changes: the perception loop, the
world model and every verifier see an `Observation` and do not know where it came from.

**Bluetooth is deliberately not implemented.** There is no standard Bluetooth video
transport worth an adapter — the profiles that exist carry audio, files and serial data —
and a phone streaming over the local network arrives here through exactly this class. If you
came looking for Bluetooth, this paragraph is the answer rather than a gap.

**A network frame is older than a local one, and that does not move a budget.** What this
class can honestly measure is how long a frame took to arrive once asked for, and it records
that through the existing `LatencyRecorder` under `network_camera_capture`. The *absolute*
age of a frame is not observable from this end: an RTSP presentation timestamp is a position
in the stream, not a wall clock, and trusting it would be inventing a number. So the
measured figure is published and `disqualified_features` names what a stream that slow
cannot be used for — the Stage 0 budgets in `core.telemetry` are untouched, because a slower
camera does not make a slower desk acceptable.

**A stream URL carries a password.** The URL is held privately and never rendered: the
diagnostics payload, the log lines and `repr` all carry `redact_url`'s output.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic, perf_counter
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from core.health.metrics import MetricsRecorder
from core.telemetry import BudgetResult, LatencyBudget, LatencyRecorder
from devices.cameras.diagnostics import CameraDiagnostics
from devices.sensors.base import Observation, SensorCapabilities

# The schemes OpenCV can actually open. An MJPEG camera is an `http` URL; there is no
# separate scheme for it, which is why "mjpeg" is not in this tuple.
NETWORK_SCHEMES: tuple[str, ...] = ("rtsp", "rtsps", "http", "https")
REDACTED = "***"

CAPTURE_STAGE = "network_camera_capture"
# A stated ceiling for this transport, deliberately *not* a member of `STAGE0_BUDGETS`: a
# camera that cannot hold it disqualifies features, and does not widen the desk's budgets.
NETWORK_CAPTURE_BUDGET = LatencyBudget(CAPTURE_STAGE, 100.0)
# What a stream stops being usable for as frames get slower, in the order it loses them.
# 34 ms is one period of a 30 Hz camera: a fingertip that arrived later than the frame after
# it cannot drive dwell selection. 100 ms is the `end_to_end` budget. 500 ms is a settled
# desk — beyond it, what a verifier judges is not what the operator is looking at.
FRAME_LATENCY_LIMITS: tuple[tuple[str, float], ...] = (
    ("touch", 34.0),
    ("hand_tracking", 100.0),
    ("verification", 500.0),
)


def redact_url(url: str) -> str:
    """The URL with any password replaced. The user survives; the secret does not.

    Keeping the username is deliberate: an operator reading diagnostics needs to know which
    account is configured, and a username is not a credential on its own.
    """
    parts = urlsplit(url)
    if parts.password is None:
        return url
    user = parts.username or ""
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port is not None else ""
    return urlunsplit(
        (parts.scheme, f"{user}:{REDACTED}@{host}{port}", parts.path, parts.query, parts.fragment)
    )


def stream_transport(url: str) -> str:
    """The scheme, if it is one OpenCV can open. Raises otherwise."""
    scheme = urlsplit(url).scheme.lower()
    if scheme not in NETWORK_SCHEMES:
        raise ValueError(
            f"A network camera URL must use one of {', '.join(NETWORK_SCHEMES)}, not {scheme!r}"
        )
    if not urlsplit(url).hostname:
        raise ValueError("A network camera URL must name a host")
    return scheme


def disqualified_features(measured_ms: float) -> tuple[str, ...]:
    """What a stream this slow may not be used for. Empty is the healthy answer."""
    return tuple(name for name, limit_ms in FRAME_LATENCY_LIMITS if measured_ms >= limit_ms)


class NetworkLatencyReport(BaseModel):
    """The measured figure, published rather than compared away."""

    model_config = ConfigDict(frozen=True)
    source: str
    transport: str
    budget: BudgetResult
    disqualified_features: tuple[str, ...] = Field(default=())


class NetworkCamera:
    """RGB camera adapter over a stream URL. OpenCV types stop at this device boundary."""

    capabilities = SensorCapabilities(rgb=True)

    def __init__(
        self,
        url: str,
        camera_id: str = "network-camera",
        mirrored: bool = False,
        reconnect_after_failures: int = 3,
        reconnect_cooldown_s: float = 1.0,
        capture_factory: Callable[[str], Any] = cv2.VideoCapture,
        latency: LatencyRecorder | None = None,
    ) -> None:
        if reconnect_after_failures <= 0 or reconnect_cooldown_s < 0:
            raise ValueError(
                "Network reconnect settings must be non-negative and require at least one failure"
            )
        self.transport = stream_transport(url)
        self.id = camera_id
        self.mirrored = mirrored
        # Private, and never rendered. `redacted_url` is the only readable form.
        self._url = url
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
        self.latency = LatencyRecorder() if latency is None else latency

    @property
    def redacted_url(self) -> str:
        return redact_url(self._url)

    def __repr__(self) -> str:
        # A `repr` is one `logger.info("%s", camera)` away from the journal.
        return f"NetworkCamera(id={self.id!r}, url={self.redacted_url!r})"

    async def start(self) -> None:
        if self._running:
            return
        capture = self._capture_factory(self._url)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open network camera at {self.redacted_url}")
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
        """The latest frame, or `None`. A dropped stream is counted, never raised."""
        if not self._running:
            return None
        if self._capture is None:
            self._attempt_reconnect()
            if self._capture is None:
                return None
        started = perf_counter()
        ok, frame = self._capture.read()
        capture_ms = (perf_counter() - started) * 1000.0
        capture_timestamp = datetime.now(UTC)
        if not ok or frame is None:
            self._dropped_frames += 1
            self._consecutive_failures += 1
            self._last_error = f"Network stream read failed at {self.redacted_url}"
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
                self._fps = (
                    instantaneous_fps
                    if self._fps == 0
                    else self._fps * 0.9 + instantaneous_fps * 0.1
                )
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
            metadata={
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "source": "network",
                "transport": self.transport,
                # The redacted URL, because metadata reaches diagnostics and logs.
                "url": self.redacted_url,
                "mirrored": self.mirrored,
            },
        )
        self._latest = observation
        self.metrics.record("capture", capture_ms)
        # How long the frame took to arrive once asked for. The only latency this end can
        # observe without trusting the sender's clock.
        self.latency.record(CAPTURE_STAGE, capture_ms)
        return observation

    def get_rgb_frame(self) -> np.ndarray | None:
        return None if self._latest is None else self._latest.rgb

    def get_resolution(self) -> tuple[int, int]:
        if self._latest is not None and self._latest.rgb is not None:
            return int(self._latest.rgb.shape[1]), int(self._latest.rgb.shape[0])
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
            source=self.redacted_url,
        )

    def latency_report(self) -> NetworkLatencyReport:
        """The measured arrival latency, and what it disqualifies. Unmeasured fails."""
        budget = NETWORK_CAPTURE_BUDGET.check(self.latency)
        return NetworkLatencyReport(
            source=self.redacted_url,
            transport=self.transport,
            budget=budget,
            disqualified_features=disqualified_features(budget.measured_ms),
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
        capture = self._capture_factory(self._url)
        if not capture.isOpened():
            capture.release()
            self._last_error = f"Network camera reconnect failed at {self.redacted_url}"
            return
        self._capture = capture
        self._reconnect_count += 1
        self._consecutive_failures = 0
        self._last_error = None
