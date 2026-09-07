from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from core.interaction.models import Point2D, Quaternion
from core.world.models import Vector3


class ObjectTransform(BaseModel):
    model_config = ConfigDict(frozen=True)
    position_2d: Point2D | None = None
    position_3d: Vector3 | None = None
    rotation_2d: float | None = None
    rotation_3d: Quaternion | None = None
    scale: float = Field(gt=0, default=1.0)


class GrabConstraint(BaseModel):
    model_config = ConfigDict(frozen=True)
    hand_id: str
    object_id: str
    relative_transform: ObjectTransform


class ManipulationAction(StrEnum):
    grab_start = "grab_start"
    grab_move = "grab_move"
    grab_end = "grab_end"
    move = "move"
    release = "release"

