from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SpatialAIRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, query: str) -> str:
        normalized = query.strip()
        if not normalized:
            raise ValueError("Query must contain text")
        return normalized


class SpatialToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class SpatialAIResponse(BaseModel):
    answer: str
    tool_calls: list[SpatialToolCall] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class SceneIntentRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=500)

    @field_validator("goal")
    @classmethod
    def goal_must_contain_text(cls, goal: str) -> str:
        normalized = goal.strip()
        if not normalized:
            raise ValueError("Scene goal must contain text")
        return normalized


class SceneUnderstandingRequest(BaseModel):
    goal: str | None = Field(default=None, max_length=500)
    use_gemini: bool = False

    @field_validator("goal")
    @classmethod
    def optional_goal_must_contain_text(cls, goal: str | None) -> str | None:
        if goal is None:
            return None
        normalized = goal.strip()
        return normalized or None


class SceneUnderstandingResponse(BaseModel):
    summary: str
    goal: str | None = None
    source: str
    objects: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class SceneAgentPlanRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=500)
    use_gemini: bool = False

    @field_validator("instruction")
    @classmethod
    def instruction_must_contain_text(cls, instruction: str) -> str:
        normalized = instruction.strip()
        if not normalized:
            raise ValueError("Agent instruction must contain text")
        return normalized


class GeminiProjectionGuidance(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    explanation: str = Field(min_length=1, max_length=500)
    highlight_labels: list[str] = Field(default_factory=list, max_length=8)


class SceneApplicationRequest(BaseModel):
    request: str = Field(min_length=1, max_length=500)
    use_gemini: bool = False

    @field_validator("request")
    @classmethod
    def request_must_contain_text(cls, request: str) -> str:
        normalized = request.strip()
        if not normalized:
            raise ValueError("Application request must contain text")
        return normalized


class SceneApplicationWidget(BaseModel):
    id: str = Field(min_length=1, max_length=48, pattern=r"^[a-z0-9-]+$")
    label: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=180)
    kind: Literal["note", "task", "button"] = "note"


class SceneApplication(BaseModel):
    id: str = Field(min_length=1, max_length=48, pattern=r"^[a-z0-9-]+$")
    title: str = Field(min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=180)
    widgets: list[SceneApplicationWidget] = Field(min_length=1, max_length=6)


class SOPWorkflowRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    sop: str = Field(min_length=1, max_length=6000)

    @field_validator("title", "sop")
    @classmethod
    def sop_fields_must_contain_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("SOP fields must contain text")
        return normalized


class SOPWorkflowStep(BaseModel):
    index: int = Field(ge=1)
    instruction: str = Field(min_length=1, max_length=500)


class SOPWorkflowStatus(BaseModel):
    stage: Literal["needs_sop", "ready", "active", "paused", "completed"] = "needs_sop"
    title: str | None = None
    steps: list[SOPWorkflowStep] = Field(default_factory=list)
    current_step: SOPWorkflowStep | None = None
    expected_visible_objects: list[str] = Field(default_factory=list)
    safety_note: str = (
        "Use an approved SOP and follow required safety controls. "
        "The projection is guidance only and does not verify assembly quality or safety."
    )


class SceneProjectionAction(BaseModel):
    kind: Literal["highlight", "message", "application"]
    label: str
    object_ids: list[str] = Field(default_factory=list)
    message: str | None = None
    application: SceneApplication | None = None


class SceneAgentPlan(BaseModel):
    instruction: str
    scene_summary: str
    actions: list[SceneProjectionAction]
    explanation: str
    safety_note: str
    status: Literal["pending_approval", "applied"] = "pending_approval"


class SceneAgentStatus(BaseModel):
    stage: Literal["idle", "awaiting_goal", "pending_approval", "applied"] = "idle"
    observation: SceneUnderstandingResponse | None = None
    question: str | None = None
    plan: SceneAgentPlan | None = None
    last_interaction: str | None = None
