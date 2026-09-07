from enum import StrEnum

from pydantic import BaseModel

from core.world.models import Vector3


class ZoneType(StrEnum):
    safety = "safety"
    restricted = "restricted"
    interaction = "interaction"
    no_projection = "no_projection"
    no_go = "no_go"


class SafetyZone(BaseModel):
    id: str
    type: ZoneType
    center: Vector3
    radius_m: float
    reason: str | None = None
