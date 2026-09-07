from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from core.events.models import Event
from core.world.models import Surface, WorldObject, WorldRelationship


class WorldSnapshot(BaseModel):
    timestamp: datetime
    objects: list[WorldObject] = Field(default_factory=list)
    surfaces: list[Surface] = Field(default_factory=list)
    relationships: list[WorldRelationship] = Field(default_factory=list)
    projectors: list[str] = Field(default_factory=list)


# Unconstructed model awaiting the stage that will write sessions. Element types for
# observations, interactions, and projections are to be fixed by the stage that first
# writes a session. Stage 0 does not record sessions.
class SpatialSession(BaseModel):
    metadata: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, Any] = Field(default_factory=dict)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    world_states: list[WorldSnapshot] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    interactions: list[dict[str, Any]] = Field(default_factory=list)
    projections: list[dict[str, Any]] = Field(default_factory=list)
