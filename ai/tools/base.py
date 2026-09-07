"""The only interface AI providers get to the world — and it reads.

`project()` used to live here. It awaited an injected projection callable directly, which meant an
AI could put light on the desk without a capability check, without an audit line, without a
`SceneStore` version and without a diff. It predated Stage 3's `DoGateway` by four stages and was
the single documented hole in "nothing acts on the host except through `DoGateway`". It is gone,
not deprecated — a deprecated bypass is a bypass — and it had no production caller: nothing under
`apps/` ever passed the `project` argument, so nothing has lost a capability it was using.

An AI that needs to draw now emits a `SkillRequest` naming a registered `surface.*` skill and the
gateway decides. `tests/test_stage5_8_agent_path.py` asserts that this class cannot reach a scene,
a store, a hub or a projector.
"""

from collections.abc import Callable
from typing import Any, Protocol

from core.world.world import SpatialWorld


class SpatialTool(Protocol):
    name: str

    async def invoke(self, arguments: dict[str, Any]) -> Any: ...


class SpatialToolRegistry:
    """Semantic reads over the world model. Nothing here actuates."""

    def __init__(
        self,
        world: SpatialWorld,
        measure: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.world = world
        self._measure = measure

    def find_object(self, label: str) -> list[dict[str, Any]]:
        normalized = label.casefold().strip()
        if not normalized:
            return []
        return [
            item.model_dump(mode="json")
            for item in self.world.objects.all()
            if item.visibility != "lost" and normalized in item.label.casefold()
        ]

    def list_objects(self) -> list[dict[str, Any]]:
        return [
            item.model_dump(mode="json")
            for item in self.world.objects.all()
            if item.visibility != "lost"
        ]

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        item = self.world.objects.get(object_id)
        return None if item is None else item.model_dump(mode="json")

    def measure_object(self, object_id: str) -> dict[str, Any]:
        if self._measure is None:
            raise RuntimeError("No planar measurement service is configured")
        return self._measure(object_id)
