from typing import Any

from pydantic import BaseModel, Field


class SpatialAction(BaseModel):
    name: str
    target_id: str | None = None
    # Arbitrary JSON arguments for action dispatch
    arguments: dict[str, Any] = Field(default_factory=dict)
