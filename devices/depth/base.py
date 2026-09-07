from typing import Protocol

from devices.sensors.base import Sensor


class DepthSensor(Sensor, Protocol):
    """Optional depth capability; downstream code must also support absent depth."""

