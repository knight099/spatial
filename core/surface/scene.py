"""The authoritative scene model.

Geometry is desk millimetres throughout. Nothing in this module knows that a
projector exists; the single conversion to projector pixels lives in
core/surface/warp.py. This is what lets widget code be written once and stay
correct across projector placements.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.functional_validators import ModelWrapValidatorHandler

ElementKind = Literal["rect", "text", "image", "outline", "arrow", "ring", "group"]


class RectMM(BaseModel):
    """Axis-aligned bounds in desk millimetres, origin at the desk frame origin."""

    model_config = ConfigDict(frozen=True)

    x_mm: float
    y_mm: float
    w_mm: float = Field(gt=0.0)
    h_mm: float = Field(gt=0.0)


class SceneElement(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    kind: ElementKind
    bounds: RectMM
    z: int = 0
    content: str | None = None
    style: Mapping[str, str | float | int | bool] = Field(default_factory=dict)
    interactive: bool = False
    parent: str | None = None

    @field_validator("style", mode="wrap")
    @classmethod
    def _freeze_style(
        cls,
        v: dict[str, str | float | int | bool],
        handler: ModelWrapValidatorHandler[dict[str, str | float | int | bool]],
    ) -> Mapping[str, str | float | int | bool]:
        validated = handler(v)
        if isinstance(validated, dict):
            return MappingProxyType(validated)
        return validated

    @field_serializer("style")
    def _serialize_style(self, v: Mapping[str, str | float | int | bool]) -> dict[str, str | float | int | bool]:
        return dict(v)


class Scene(BaseModel):
    model_config = ConfigDict(frozen=True)

    elements: tuple[SceneElement, ...] = ()

    @model_validator(mode="after")
    def _validate_graph(self) -> Scene:
        seen: set[str] = set()
        for item in self.elements:
            if item.id in seen:
                raise ValueError(f"duplicate element id: {item.id}")
            seen.add(item.id)
        for item in self.elements:
            if item.parent is not None and item.parent not in seen:
                raise ValueError(f"unknown parent {item.parent!r} for element {item.id!r}")
        # Sort elements by (z, id) for canonical ordering
        object.__setattr__(self, "elements", tuple(sorted(self.elements, key=lambda e: (e.z, e.id))))
        return self

    @cached_property
    def by_id(self) -> Mapping[str, SceneElement]:
        return MappingProxyType({item.id: item for item in self.elements})

    def element_ids(self) -> frozenset[str]:
        return frozenset(item.id for item in self.elements)

    def with_element(self, element: SceneElement) -> Scene:
        kept = tuple(item for item in self.elements if item.id != element.id)
        return Scene(elements=(*kept, element))

    def without_element(self, element_id: str) -> Scene:
        return Scene(elements=tuple(item for item in self.elements if item.id != element_id))
