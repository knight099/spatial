from typing import Any

from pydantic import BaseModel, Field

from core.interaction.manipulation import ObjectTransform
from core.projection.models import ProjectionTarget


class SpatialUIElement(BaseModel):
    id: str
    world_pose: ObjectTransform
    geometry: ProjectionTarget
    interaction_region: ProjectionTarget
    action: str
    # Wire boundary: arbitrary visual styling properties from UI element specifications
    visual: dict[str, Any] = Field(default_factory=dict)
    state: str = "idle"
