from enum import StrEnum

from pydantic import BaseModel, Field


class VisibilityState(StrEnum):
    visible = "visible"
    partially_visible = "partially_visible"
    occluded = "occluded"
    not_visible = "not_visible"


class VisibilityResult(BaseModel):
    observer_id: str
    target_id: str
    state: VisibilityState
    confidence: float = Field(ge=0, le=1)

