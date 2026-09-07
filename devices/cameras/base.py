from typing import Protocol, runtime_checkable

import numpy as np

from devices.sensors.base import Sensor


@runtime_checkable
class RGBCamera(Sensor, Protocol):
    """A first-class RGB camera contract; depth is not part of this interface."""

    def get_rgb_frame(self) -> np.ndarray | None: ...
    def get_resolution(self) -> tuple[int, int]: ...
    def get_fps(self) -> float: ...
    def get_intrinsics(self) -> dict[str, float | int] | None: ...
