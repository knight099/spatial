from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, Field


class ProjectionFeedback(BaseModel):
    projector_id: str
    sensor_id: str
    timestamp: datetime
    observed_target_id: str | None = None
    reprojection_error_px: float | None = Field(default=None, ge=0)
    correction: dict[str, float] = Field(default_factory=dict)


class ProjectionFeedbackReceiver(Protocol):
    async def consume_feedback(self, feedback: ProjectionFeedback) -> None: ...
