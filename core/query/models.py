from typing import Any

from pydantic import BaseModel, Field


class SpatialQuery(BaseModel):
    entity_type: str | None = None
    labels: list[str] = Field(default_factory=list)
    on: str | None = None
    near: str | None = None
    surface_type: str | None = None
    visible_by: str | None = None
    # Wire boundary: arbitrary query filter expressions from client-supplied payloads
    filters: dict[str, Any] = Field(default_factory=dict)
