from collections.abc import Sequence
from typing import cast

from core.events.bus import EventBus
from core.perception.base import PerceptionResult
from core.world.models import Surface, Vector3, WorldObject
from core.world.world import SpatialWorld


def test_world_registry_and_snapshot():
    world = SpatialWorld(EventBus())
    world.objects.upsert(WorldObject(id="phone-1", label="phone", confidence=.9, position_2d=(1, 2)))
    world.surfaces.upsert(Surface(id="desk-1", type="desk", origin=Vector3(x=0,y=0,z=0), normal=Vector3(x=0,y=0,z=1), confidence=.99))
    found_objects: Sequence[WorldObject] = world.objects.find("PHONE")
    assert len(found_objects) == 1
    snapshot = world.snapshot()
    surfaces = cast(Sequence[Surface], snapshot["surfaces"])
    assert len(surfaces) == 1


async def test_perception_updates_world_and_emits_move_event():
    world = SpatialWorld(EventBus())
    first = WorldObject(id="phone-1", label="phone", confidence=.9, position_2d=(1, 2))
    second = first.model_copy(update={"position_2d": (2, 3)})
    world.apply_perception(PerceptionResult(objects=[first]))
    events = world.apply_perception(PerceptionResult(objects=[second]))
    assert events[0].type == "object.moved"
    phone = world.objects.get("phone-1")
    assert phone is not None
    assert phone.position_2d == (2, 3)
