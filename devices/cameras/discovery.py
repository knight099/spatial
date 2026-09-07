from collections.abc import Callable, Sequence
from typing import Any

import cv2
from pydantic import BaseModel, Field

from devices.cameras.network import redact_url, stream_transport


class DiscoveredCamera(BaseModel):
    """One camera this machine can reach: a local OpenCV/UVC device, or a stream URL."""

    # `None` for a camera that is not addressed by a device index. A network stream is
    # opened by URL, so giving it an index would be inventing an address that,
    # posted to `/api/devices/cameras/{index}/connect`, would open something else.
    device_index: int | None = Field(default=None, ge=0)
    camera_id: str
    available: bool
    active: bool = False
    resolution: tuple[int, int] | None = None
    driver: str = "opencv"
    # How the frames arrive: a local bus, or the stream's scheme.
    transport: str = "usb"
    # The stream URL with any password removed, or `None` for a local device. This is
    # rendered into an HTTP payload, so the unredacted form must never reach it.
    source: str | None = None
    limitation: str | None = None


class OpenCVCameraDiscovery:
    """Bounded best-effort discovery for cameras exposed through OpenCV.

    Both kinds go through OpenCV, so both are discovered here rather than by a second
    discoverer: `cv2.VideoCapture` takes an index or a URL, and the difference between a
    webcam and an RTSP stream stops at which one is passed.
    """

    def __init__(
        self,
        capture_factory: Callable[[int], Any] = cv2.VideoCapture,
        network_capture_factory: Callable[[str], Any] = cv2.VideoCapture,
    ) -> None:
        self._capture_factory = capture_factory
        self._network_capture_factory = network_capture_factory

    def discover(
        self,
        max_device_index: int,
        active_cameras: dict[int, tuple[str, tuple[int, int]]] | None = None,
        max_consecutive_unavailable: int = 2,
        network_urls: Sequence[str] = (),
    ) -> list[DiscoveredCamera]:
        if max_device_index < 0:
            raise ValueError("Maximum camera device index must be non-negative")
        if max_consecutive_unavailable < 1:
            raise ValueError("Maximum consecutive unavailable cameras must be positive")
        active = active_cameras or {}
        cameras = [
            DiscoveredCamera(
                device_index=index,
                camera_id=camera_id,
                available=True,
                active=True,
                resolution=resolution if resolution != (0, 0) else None,
            )
            for index, (camera_id, resolution) in active.items()
        ]
        consecutive_unavailable = 0
        for index in range(max_device_index + 1):
            if index in active:
                consecutive_unavailable = 0
                continue
            capture = self._capture_factory(index)
            discovered = False
            try:
                if capture.isOpened():
                    ok, frame = capture.read()
                    if ok and frame is not None and len(frame.shape) >= 2:
                        resolution = (int(frame.shape[1]), int(frame.shape[0]))
                        cameras.append(
                            DiscoveredCamera(
                                device_index=index,
                                camera_id=f"opencv-camera-{index}",
                                available=True,
                                resolution=resolution,
                            )
                        )
                        discovered = True
            finally:
                capture.release()
            consecutive_unavailable = 0 if discovered else consecutive_unavailable + 1
            if consecutive_unavailable >= max_consecutive_unavailable:
                break
        # Local devices first, in index order; configured streams after them, in the order
        # the station stated them.
        return sorted(cameras, key=lambda item: item.device_index or 0) + [
            self._probe_network(url, position) for position, url in enumerate(network_urls)
        ]

    def _probe_network(self, url: str, position: int) -> DiscoveredCamera:
        """Whether a configured stream answers. Never raises, and never renders the URL."""
        transport = stream_transport(url)
        redacted = redact_url(url)
        capture = self._network_capture_factory(url)
        resolution: tuple[int, int] | None = None
        available = False
        try:
            if capture.isOpened():
                ok, frame = capture.read()
                if ok and frame is not None and len(frame.shape) >= 2:
                    resolution = (int(frame.shape[1]), int(frame.shape[0]))
                    available = True
        finally:
            capture.release()
        return DiscoveredCamera(
            device_index=None,
            camera_id=f"network-camera-{position}",
            available=available,
            resolution=resolution,
            driver="network",
            transport=transport,
            source=redacted,
            limitation=(
                "A network camera is opened by URL, so it cannot be selected through the "
                "device-index route; state it in SPATIAL_CAMERA_NETWORK_URLS"
            ),
        )
