from typing import Protocol

from core.actions.models import SpatialAction


class SpatialSkill(Protocol):
    name: str

    async def execute(self, action: SpatialAction) -> object: ...
