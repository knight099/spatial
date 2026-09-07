from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

EntityKind = Literal["object", "hand", "person", "surface", "room", "ui"]


class EntityIdentity(BaseModel):
    id: str
    kind: EntityKind
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_seen: datetime | None = None
    aliases: list[str] = Field(default_factory=list)


class ObservationAssociation(BaseModel):
    observation_id: str
    entity_id: str
    sensor_id: str
    confidence: float = Field(ge=0, le=1)

