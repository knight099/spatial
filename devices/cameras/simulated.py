import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np


@dataclass(frozen=True)
class SimulatedFrame:
    timestamp: datetime
    rgb: np.ndarray
    depth: np.ndarray


class SimulatedCamera:
    def __init__(self, camera_id: str = "sim-camera", width: int = 640, height: int = 480) -> None:
        self.id, self.width, self.height = camera_id, width, height
        self._running = False
        self._latest: SimulatedFrame | None = None

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    def _make_frame(self) -> SimulatedFrame:
        return SimulatedFrame(datetime.now(UTC), np.zeros((self.height, self.width, 3), dtype=np.uint8), np.ones((self.height, self.width), dtype=np.float32))

    def get_rgb_frame(self) -> np.ndarray | None:
        return None if self._latest is None else self._latest.rgb

    def get_depth_frame(self) -> np.ndarray | None:
        return None if self._latest is None else self._latest.depth

    async def frames(self):
        while self._running:
            self._latest = self._make_frame()
            yield self._latest
            await asyncio.sleep(1 / 30)

    def get_intrinsics(self) -> dict[str, float | int]:
        return {"width": self.width, "height": self.height, "fx": 500.0, "fy": 500.0, "cx": self.width / 2, "cy": self.height / 2}

    def get_point_cloud(self) -> np.ndarray:
        return np.zeros((self.height * self.width, 3), dtype=np.float32)
