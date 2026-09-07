from ai.applications.scene import LocalScenePlanner, SceneIntentStore
from ai.tools.base import SpatialToolRegistry
from core.world.models import WorldObject
from core.world.world import SpatialWorld


def test_scene_intent_store_and_local_planner_use_semantic_world_state():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))
    planner = LocalScenePlanner(SpatialToolRegistry(world))
    intents = SceneIntentStore()

    assert intents.goal is None
    assert intents.set("Measure the desk items") == "Measure the desk items"
    response = planner.understand(intents.goal)

    assert response.source == "local-semantic-world"
    assert "cup (cup-1)" in response.summary
    assert response.goal == "Measure the desk items"
    assert response.recommendations[0] == "Current user goal: Measure the desk items"
    intents.clear()
    assert intents.goal is None
