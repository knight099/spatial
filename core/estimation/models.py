from pydantic import BaseModel, Field

from core.world.models import Vector3


class Covariance3D(BaseModel):
    values: tuple[float, ...] = Field(min_length=9, max_length=9)


class UncertainVector3(BaseModel):
    value: Vector3
    covariance: Covariance3D
    confidence: float = Field(ge=0, le=1)

