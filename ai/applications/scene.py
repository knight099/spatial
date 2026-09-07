from ai.models import SceneUnderstandingResponse
from ai.tools.base import SpatialToolRegistry


class SceneIntentStore:
    """In-memory user goal for the current Spatial session."""

    def __init__(self) -> None:
        self._goal: str | None = None

    @property
    def goal(self) -> str | None:
        return self._goal

    def set(self, goal: str) -> str:
        self._goal = goal
        return goal

    def clear(self) -> None:
        self._goal = None


class LocalScenePlanner:
    """General deterministic scene summary based on semantic world tools."""

    def __init__(self, tools: SpatialToolRegistry) -> None:
        self.tools = tools

    def understand(self, goal: str | None) -> SceneUnderstandingResponse:
        objects = self.tools.list_objects()
        if objects:
            labels = ", ".join(f"{item['label']} ({item['id']})" for item in objects)
            summary = f"Active scene objects: {labels}."
        else:
            summary = "No active tracked objects are currently available in the semantic scene."
        recommendations = (
            [f"Current user goal: {goal}", "Use find, measure, QR, or OCR tools only when relevant to this goal."]
            if goal
            else ["Set a goal to tailor recommendations for this scene."]
        )
        return SceneUnderstandingResponse(
            summary=summary,
            goal=goal,
            source="local-semantic-world",
            objects=objects,
            recommendations=recommendations,
        )
