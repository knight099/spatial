from pydantic import BaseModel, Field


class TransformComponent(BaseModel):
    position_2d: tuple[float, float] | None = None
    position_3d: tuple[float, float, float] | None = None
    rotation_2d: float | None = None
    rotation_3d: tuple[float, float, float, float] | None = None
    scale: float = 1.0


class SemanticComponent(BaseModel):
    label: str | None = None
    tags: set[str] = Field(default_factory=set)


class TrackingComponent(BaseModel):
    confidence: float = 0.0
    velocity_3d: tuple[float, float, float] | None = None
    angular_velocity: tuple[float, float, float] | None = None


class GeometryComponent(BaseModel):
    dimensions_3d: tuple[float, float, float] | None = None
    bounds_2d: tuple[float, float, float, float] | None = None


class InteractionComponent(BaseModel):
    grabbable: bool = False
    movable: bool = False
    rotatable: bool = False
    scalable: bool = False
    clickable: bool = False


class ProjectionComponent(BaseModel):
    highlightable: bool = False
    projectable: bool = False


class EntityComponents(BaseModel):
    transform: TransformComponent | None = None
    semantic: SemanticComponent | None = None
    tracking: TrackingComponent | None = None
    geometry: GeometryComponent | None = None
    interaction: InteractionComponent | None = None
    projection: ProjectionComponent | None = None
    physical_properties: dict[str, str | float | bool] = Field(default_factory=dict)
