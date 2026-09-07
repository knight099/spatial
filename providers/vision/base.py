from typing import Protocol

from devices.sensors.base import Observation


class VisionProvider(Protocol):
    name: str

    async def analyze(self, observation: Observation) -> object: ...


class ObjectDetector(VisionProvider, Protocol):
    async def detect(self, observation: Observation) -> object: ...

