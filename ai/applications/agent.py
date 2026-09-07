import re

from ai.models import (
    GeminiProjectionGuidance,
    SceneAgentPlan,
    SceneAgentPlanRequest,
    SceneAgentStatus,
    SceneApplication,
    SceneApplicationRequest,
    SceneProjectionAction,
    SceneUnderstandingResponse,
)
from ai.tools.base import SpatialToolRegistry
from core.events.models import Event


class SceneAutomationAgent:
    """Converts a user goal into a bounded, approval-required projection plan."""

    question = "I have analyzed the current scene. What would you like me to help with on the projected surface?"

    def __init__(self, tools: SpatialToolRegistry) -> None:
        self.tools = tools
        self._status = SceneAgentStatus()

    def observe(self, observation: SceneUnderstandingResponse) -> SceneAgentStatus:
        self._status = SceneAgentStatus(stage="awaiting_goal", observation=observation, question=self.question)
        return self.status()

    def plan(self, request: SceneAgentPlanRequest) -> SceneAgentStatus:
        observation = self._status.observation
        if observation is None:
            raise ValueError("Analyze the scene before asking the agent to plan a projection")
        instruction = request.instruction
        objects = self.tools.list_objects()
        matches = self._matching_objects(instruction, objects)
        actions: list[SceneProjectionAction] = []
        if self._requests_object_focus(instruction) and matches:
            actions.append(
                SceneProjectionAction(
                    kind="highlight",
                    label="Highlight tracked objects",
                    object_ids=[str(item["id"]) for item in matches],
                )
            )
        if not actions:
            message = self._projection_message(instruction, matches)
            actions.append(SceneProjectionAction(kind="message", label="Projection guidance", message=message))
            if matches:
                actions.append(
                    SceneProjectionAction(
                        kind="highlight",
                        label="Related tracked objects",
                        object_ids=[str(item["id"]) for item in matches],
                    )
                )
        description = self._explanation(matches)
        plan = SceneAgentPlan(
            instruction=instruction,
            scene_summary=observation.summary,
            actions=actions,
            explanation=description,
            safety_note=(
                "This plan only changes the calibrated projection overlay. "
                "It does not move physical objects, control camera hardware, or send device commands."
            ),
        )
        self._status = SceneAgentStatus(stage="pending_approval", observation=observation, question=None, plan=plan)
        return self.status()

    def plan_with_gemini_guidance(
        self,
        request: SceneAgentPlanRequest,
        guidance: GeminiProjectionGuidance,
    ) -> SceneAgentStatus:
        observation = self._status.observation
        if observation is None:
            raise ValueError("Analyze the scene before asking the agent to plan a projection")
        objects = self.tools.list_objects()
        matches = self._matching_labels(guidance.highlight_labels, objects)
        actions = [
            SceneProjectionAction(
                kind="message",
                label="Projection guidance",
                message=guidance.message,
            )
        ]
        if matches:
            actions.append(
                SceneProjectionAction(
                    kind="highlight",
                    label="Visible object highlights",
                    object_ids=[str(item["id"]) for item in matches],
                )
            )
        plan = SceneAgentPlan(
            instruction=request.instruction,
            scene_summary=observation.summary,
            actions=actions,
            explanation=guidance.explanation,
            safety_note=(
                "Gemini guidance is limited to a validated calibrated projection overlay. "
                "It cannot control hardware, move objects, or verify physical outcomes."
            ),
        )
        self._status = SceneAgentStatus(stage="pending_approval", observation=observation, question=None, plan=plan)
        return self.status()

    def plan_application(self, request: SceneApplicationRequest, application: SceneApplication) -> SceneAgentStatus:
        observation = self._status.observation
        if observation is None:
            raise ValueError("Analyze the scene before asking the agent to create an application")
        plan = SceneAgentPlan(
            instruction=request.request,
            scene_summary=observation.summary,
            actions=[
                SceneProjectionAction(
                    kind="application",
                    label=f"Create {application.title}",
                    application=application,
                )
            ],
            explanation="The agent created a declarative projected application from your request.",
            safety_note=(
                "Generated applications contain only validated projection widgets. "
                "They cannot execute code, access external services, or control hardware."
            ),
        )
        self._status = SceneAgentStatus(stage="pending_approval", observation=observation, question=None, plan=plan)
        return self.status()

    def approve(self) -> SceneAgentPlan:
        if self._status.plan is None or self._status.stage != "pending_approval":
            raise ValueError("Create a projection plan before approving it")
        approved = self._status.plan.model_copy(update={"status": "applied"})
        self._status = self._status.model_copy(update={"stage": "applied", "plan": approved})
        return approved

    def clear(self) -> SceneAgentStatus:
        self._status = SceneAgentStatus()
        return self.status()

    def record_interaction(self, event: Event) -> None:
        target_id = event.payload.get("target_id")
        if not isinstance(target_id, str) or not target_id.startswith("agent-"):
            return
        action = event.payload.get("action")
        action_text = "" if not isinstance(action, str) else f" ({action})"
        self._status = self._status.model_copy(update={"last_interaction": f"{event.type}{action_text} on {target_id}"})

    def status(self) -> SceneAgentStatus:
        return self._status.model_copy(deep=True)

    @staticmethod
    def _requests_object_focus(instruction: str) -> bool:
        query = instruction.casefold()
        return any(term in query for term in ("find", "locate", "show", "highlight", "focus", "point to", "where"))

    @staticmethod
    def _matching_objects(instruction: str, objects: list[dict[str, object]]) -> list[dict[str, object]]:
        query = re.sub(r"[^a-z0-9 ]+", " ", instruction.casefold())
        matches: list[dict[str, object]] = []
        for item in objects:
            label = str(item["label"]).casefold()
            label_words = label.split()
            if label in query or any(word in query for word in label_words if len(word) > 2):
                matches.append(item)
        return matches

    @staticmethod
    def _matching_labels(labels: list[str], objects: list[dict[str, object]]) -> list[dict[str, object]]:
        requested = {label.casefold().strip() for label in labels if label.strip()}
        return [item for item in objects if str(item["label"]).casefold() in requested]

    @staticmethod
    def _projection_message(instruction: str, matches: list[dict[str, object]]) -> str:
        if matches:
            labels = ", ".join(str(item["label"]) for item in matches)
            return f"{instruction} · Related visible objects: {labels}"
        return instruction

    @staticmethod
    def _explanation(matches: list[dict[str, object]]) -> str:
        if matches:
            return "The agent matched your request to visible tracked objects and will mark them on the projection."
        return "The agent will place your request as guidance on the projection without assuming untracked objects are present."
