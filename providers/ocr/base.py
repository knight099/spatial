from typing import Protocol

from devices.sensors.base import Observation


class OCRProvider(Protocol):
    name: str

    async def read(self, observation: Observation) -> object: ...

