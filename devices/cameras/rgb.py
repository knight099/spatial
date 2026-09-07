from datetime import UTC, datetime

import numpy as np

from devices.cameras.base import RGBCamera
from devices.cameras.diagnostics import CameraDiagnostics
from devices.sensors.base import Observation, SensorCapabilities


class SimulatedRGBCamera:
    """Hardware-independent RGB-only sensor used for architecture and CV tests."""

    capabilities = SensorCapabilities(rgb=True)

    def __init__(self, camera_id: str = "sim-rgb-camera", width: int = 640, height: int = 480) -> None:
        self.id, self.width, self.height = camera_id, width, height
        self._running = False
        self._frame: np.ndarray | None = None
        self._observation: Observation | None = None

    async def start(self) -> None:
        self._running = True
        self._frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        timestamp = datetime.now(UTC)
        self._observation = Observation(sensor_id=self.id, timestamp=timestamp, sensor_timestamp=timestamp, capture_timestamp=timestamp, processing_timestamp=datetime.now(UTC), rgb=self._frame)

    async def stop(self) -> None:
        self._running = False

    def get_observation(self) -> Observation | None:
        return self._observation

    def get_rgb_frame(self) -> np.ndarray | None:
        return self._frame

    def get_resolution(self) -> tuple[int, int]:
        return self.width, self.height

    def get_fps(self) -> float:
        return 30.0 if self._running else 0.0

    def get_intrinsics(self) -> dict[str, float | int] | None:
        return None

    def diagnostics(self) -> CameraDiagnostics:
        return CameraDiagnostics(camera_id=self.id, connected=self._running, resolution=self.get_resolution(), fps=self.get_fps())


def is_rgb_camera(value: object) -> bool:
    return isinstance(value, RGBCamera)
