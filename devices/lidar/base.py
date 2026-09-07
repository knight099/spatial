from typing import Protocol

from devices.sensors.base import Sensor


class LidarSensor(Sensor, Protocol):
    """Optional LiDAR boundary with no manufacturer dependency."""

