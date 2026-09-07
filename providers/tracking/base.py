from typing import Protocol

from core.interaction.models import HandState
from devices.sensors.base import Observation


class Tracker(Protocol):
    name: str

    async def track(self, observation: Observation) -> object: ...


class HandTracker(Tracker, Protocol):
    async def track_hands(self, observation: Observation) -> list[HandState]: ...

