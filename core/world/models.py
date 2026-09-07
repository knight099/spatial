from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.identity.models import EntityIdentity
from core.world.components import EntityComponents


class Vector3(BaseModel):
    model_config = ConfigDict(frozen=True)
    x: float
    y: float
    z: float


class Pose(BaseModel):
    position: Vector3
    rotation: Vector3 = Field(default_factory=lambda: Vector3(x=0, y=0, z=0))
    frame: str = "world"


class ObjectState(StrEnum):
    stationary = "stationary"
    moving = "moving"
    unknown = "unknown"


class Object3D(BaseModel):
    id: str
    label: str
    confidence: float = Field(ge=0, le=1)
    pose: Pose
    dimensions: Vector3
    surface_id: str | None = None
    state: ObjectState = ObjectState.unknown
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorldObject(BaseModel):
    """Logical object with a planar representation and optional 3D enrichment."""

    id: str
    label: str
    confidence: float = Field(ge=0, le=1)
    identity: EntityIdentity | None = None
    position_2d: tuple[float, float] | None = None
    position_3d: Vector3 | None = None
    velocity_2d: tuple[float, float] | None = None
    velocity_3d: Vector3 | None = None
    acceleration_3d: Vector3 | None = None
    angular_velocity: Vector3 | None = None
    scale: float = Field(gt=0, default=1.0)
    covariance_3d: tuple[float, ...] | None = Field(default=None, min_length=9, max_length=9)
    rotation_2d: float | None = None
    rotation_3d: tuple[float, float, float, float] | None = None
    dimensions_2d: tuple[float, float] | None = None
    dimensions_3d: Vector3 | None = None
    entity_kind: Literal["physical", "virtual", "projected", "hybrid"] = "physical"
    surface_id: str | None = None
    state: ObjectState = ObjectState.unknown
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    observation_sources: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)
    visibility: Literal["visible", "partially_visible", "occluded", "lost"] = "visible"
    last_seen: datetime | None = None
    bounding_box: tuple[float, ...] | None = None
    oriented_bounding_box: tuple[float, ...] | None = None
    mesh_ref: str | None = None
    components: EntityComponents = Field(default_factory=EntityComponents)


class SpatialRelation(StrEnum):
    pointing_at = "pointing_at"
    over = "over"
    near = "near"
    grabbing = "grabbing"
    holding = "holding"
    touching = "touching"


class WorldRelationship(BaseModel):
    subject_id: str
    relation: SpatialRelation
    object_id: str
    confidence: float = Field(ge=0, le=1, default=1.0)


class Surface(BaseModel):
    id: str
    type: Literal[
        "desk",
        "floor",
        "ceiling",
        "wall",
        "door",
        "window",
        "table",
        "obstacle",
        "paper",
        "unknown",
    ]
    origin: Vector3
    normal: Vector3
    polygon: list[Vector3] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    area_m2: float | None = Field(default=None, ge=0)
    curvature: float | None = None
    material: str | None = None
    reflectivity: float | None = Field(default=None, ge=0, le=1)
    projection_quality: float | None = Field(default=None, ge=0, le=1)


class DeviceStatus(BaseModel):
    id: str
    kind: Literal["camera", "projector"]
    connected: bool
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)
