from typing import Literal

from pydantic import BaseModel, Field


class ProjectionTarget(BaseModel):
    """Semantic target for projection; it contains no camera or projector pixels."""

    object_id: str | None = None
    surface_id: str | None = None
    world_points: list[tuple[float, float, float]] = Field(default_factory=list)


class ProjectionCommand(BaseModel):
    overlay: Literal["rectangle", "border", "circle", "arrow", "line", "text", "image", "video"]
    target: ProjectionTarget
    content: str | None = None
    style: dict[str, str | float | int | bool] = Field(default_factory=dict)

