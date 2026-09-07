from pydantic import BaseModel, Field

from core.world.models import Vector3


class Quaternion(BaseModel):
    x: float
    y: float
    z: float
    w: float = 1.0


class Ray(BaseModel):
    origin: Vector3
    direction: Vector3


class Plane(BaseModel):
    origin: Vector3
    normal: Vector3


class Frustum(BaseModel):
    origin: Vector3
    planes: list[Plane] = Field(default_factory=list)
