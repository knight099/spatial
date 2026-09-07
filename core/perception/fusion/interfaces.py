from typing import Protocol

from core.interaction.models import HandState
from core.world.models import WorldObject
from devices.sensors.base import Observation


class ObservationFusion(Protocol):
    def fuse(self, observations: list[Observation]) -> Observation: ...


class ObjectAssociation(Protocol):
    def associate(self, candidates: list[WorldObject]) -> list[WorldObject]: ...


class HandFusion(Protocol):
    def fuse(self, candidates: list[HandState]) -> list[HandState]: ...
