import pytest

from ai.applications.agent import SceneAutomationAgent
from ai.applications.scene import LocalScenePlanner
from ai.models import (
    GeminiProjectionGuidance,
    SceneAgentPlanRequest,
    SceneApplication,
    SceneApplicationRequest,
    SceneApplicationWidget,
)
from ai.tools.base import SpatialToolRegistry
from core.events.models import Event, EventType
from core.world.models import WorldObject
from core.world.world import SpatialWorld


def _agent() -> SceneAutomationAgent:
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))
    tools = SpatialToolRegistry(world)
    agent = SceneAutomationAgent(tools)
    agent.observe(LocalScenePlanner(tools).understand(None))
    return agent


def test_scene_automation_agent_observes_then_requires_approval_for_projection_plan():
    agent = _agent()

    planned = agent.plan(SceneAgentPlanRequest(instruction="Highlight the cup"))

    assert planned.stage == "pending_approval"
    assert planned.plan is not None
    assert planned.plan.actions[0].kind == "highlight"
    assert planned.plan.actions[0].object_ids == ["cup-1"]
    assert planned.plan.status == "pending_approval"
    assert agent.approve().status == "applied"
    assert agent.status().stage == "applied"


def test_scene_automation_agent_never_assumes_untracked_objects():
    agent = _agent()

    plan = agent.plan(SceneAgentPlanRequest(instruction="Organize the books"))

    assert plan.plan is not None
    assert plan.plan.actions[0].kind == "message"
    assert plan.plan.actions[0].object_ids == []
    assert "does not move physical objects" in plan.plan.safety_note


def test_scene_automation_agent_requires_an_observation_before_planning():
    agent = SceneAutomationAgent(SpatialToolRegistry(SpatialWorld()))

    with pytest.raises(ValueError, match="Analyze the scene"):
        agent.plan(SceneAgentPlanRequest(instruction="Show a welcome message"))


def test_gemini_guidance_can_highlight_only_visible_tracked_labels():
    agent = _agent()

    status = agent.plan_with_gemini_guidance(
        SceneAgentPlanRequest(instruction="Highlight the cup", use_gemini=True),
        GeminiProjectionGuidance(
            message="The cup is highlighted.",
            explanation="The tracked cup matches the request.",
            highlight_labels=["cup", "invented-object"],
        ),
    )

    assert status.plan is not None
    assert status.plan.actions[0].message == "The cup is highlighted."
    assert status.plan.actions[1].object_ids == ["cup-1"]


def test_scene_automation_agent_records_projected_interaction_events():
    agent = _agent()

    agent.record_interaction(Event(type=EventType.pointer_drag, payload={"target_id": "agent-message-0", "action": "agent_guidance"}))

    assert agent.status().last_interaction == "pointer.drag (agent_guidance) on agent-message-0"


def test_scene_automation_agent_plans_a_validated_declarative_application():
    agent = _agent()
    application = SceneApplication(
        id="study-board",
        title="Study board",
        summary="A projected study workspace.",
        widgets=[
            SceneApplicationWidget(id="read", label="Read chapter", kind="task"),
            SceneApplicationWidget(id="notes", label="Capture notes", kind="note"),
        ],
    )

    plan = agent.plan_application(SceneApplicationRequest(request="Create a study board"), application)

    assert plan.stage == "pending_approval"
    assert plan.plan is not None
    assert plan.plan.actions[0].kind == "application"
    assert plan.plan.actions[0].application == application
