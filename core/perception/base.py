from typing import Protocol

from core.world.models import Surface, WorldObject
from devices.sensors.base import Observation


class PerceptionResult:
    """Semantic output from perception; raw sensor arrays stop at this boundary."""

    def __init__(self, objects: list[WorldObject] | None = None, surfaces: list[Surface] | None = None, sensor_id: str | None = None) -> None:
        self.objects = objects or []
        self.surfaces = surfaces or []
        self.sensor_id = sensor_id


class PerceptionEngine(Protocol):
    async def process(self, observation: Observation) -> PerceptionResult: ...
