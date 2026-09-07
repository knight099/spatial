from typing import Protocol

from devices.sensors.base import Observation


class ObservationTransport(Protocol):
    async def send(self, observation: Observation) -> None: ...

    async def receive(self) -> Observation: ...
