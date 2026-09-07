import pytest

from ai.applications.local import LocalSpatialAssistant
from ai.models import SpatialAIRequest
from ai.tools.base import SpatialToolRegistry
from core.world.models import WorldObject
from core.world.world import SpatialWorld


def _tools() -> SpatialToolRegistry:
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))
    world.objects.upsert(WorldObject(id="phone-1", label="cell phone", confidence=0.8))
    world.objects.upsert(WorldObject(id="lost-cup", label="cup", confidence=0.7, visibility="lost"))
    return SpatialToolRegistry(world)


def test_spatial_tools_search_visible_objects_without_device_access():
    tools = _tools()

    assert [item["id"] for item in tools.find_object("cup")] == ["cup-1"]
    assert [item["id"] for item in tools.find_object("phone")] == ["phone-1"]
    assert [item["id"] for item in tools.list_objects()] == ["cup-1", "phone-1"]


@pytest.mark.asyncio
async def test_local_spatial_assistant_uses_semantic_tools_for_list_and_find_queries():
    assistant = LocalSpatialAssistant(_tools())

    listing = await assistant.respond(SpatialAIRequest(query="What can you see?"))
    found = await assistant.respond(SpatialAIRequest(query="Where is the cup?"))
    missing = await assistant.respond(SpatialAIRequest(query="Find bottle"))

    assert listing.tool_calls[0].name == "list_objects"
    assert "cup (cup-1)" in listing.answer
    assert found.tool_calls[0].arguments == {"label": "cup"}
    assert found.data["objects"][0]["id"] == "cup-1"
    assert missing.answer == "I cannot find a visible bottle."


@pytest.mark.asyncio
async def test_local_spatial_assistant_delegates_measurement_to_semantic_tool():
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))
    tools = SpatialToolRegistry(
        world,
        measure=lambda object_id: {
            "object_id": object_id,
            "label": "cup",
            "width_m": 0.08,
            "height_m": 0.12,
            "center_m": [0.2, 0.3],
        },
    )

    response = await LocalSpatialAssistant(tools).respond(SpatialAIRequest(query="Measure the cup"))

    assert response.tool_calls[0].name == "measure_object"
    assert "0.080 m wide" in response.answer
