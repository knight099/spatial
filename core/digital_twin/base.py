from typing import Protocol

from core.session.models import WorldSnapshot


class DigitalTwin(Protocol):
    def snapshot(self) -> WorldSnapshot: ...

    async def step(self, delta_seconds: float) -> WorldSnapshot: ...
