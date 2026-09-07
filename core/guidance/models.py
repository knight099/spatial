"""What a work instruction is: a procedure, its steps, its parts, and what each step expects.

These models are the authored document. They are frozen, they contain no behaviour beyond
validation, and they never reach for a clock, a file or a camera — a procedure that could
change while a unit was being built would invalidate every production record made against
it, including the ones already signed.

Geometry here is desk millimetres, like everywhere else in `core/`. Part outlines are
closed simple polygons in the part's own frame, origin bottom-left of the outline as
authored; where a part is *placed* is a rendering decision, not a property of the part.

Every model here forbids extra keys. A typo'd field name in an authored document must be a
load error, because the alternative is a safety callout that was silently ignored.

`ExpectedObservation` is the contract Stage 5.5 verifies against. Every `kind` here needs a
verifier there, so adding one is a two-stage change on purpose.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.surface.scene import RectMM
from core.world.timeline import Presence

PartId = str
StepId = str
Point = tuple[float, float]

MIN_OUTLINE_POINTS = 3

ObservationKind = Literal[
    "part_present",
    "part_absent",
    "count",
    "measurement",
    "operator_confirm",
    "state_transition",
    "symbol_present",
]

CalloutKind = Literal["note", "warning", "measurement"]


class PartState(StrEnum):
    """Where a part is in this run. `failed` is a state, not an exception.

    A part that failed verification stays on the desk and stays visible: the operator has
    to see which one it was, and a run that erased its own failure would be worthless as a
    record.
    """

    not_started = "not_started"
    staged = "staged"
    installed = "installed"
    verified = "verified"
    failed = "failed"


def _cross(origin: Point, first: Point, second: Point) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
        second[0] - origin[0]
    )


def _on_segment(start: Point, end: Point, point: Point) -> bool:
    """True when `point` lies on the closed segment `start`–`end`, assuming collinearity."""
    return (
        min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
        and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    )


def _segments_intersect(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    a, b = first
    c, d = second
    d1 = _cross(c, d, a)
    d2 = _cross(c, d, b)
    d3 = _cross(a, b, c)
    d4 = _cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    # Collinear touching counts: an outline that doubles back along itself has no interior
    # to project, and simplification would silently delete the fold rather than report it.
    return (
        (d1 == 0.0 and _on_segment(c, d, a))
        or (d2 == 0.0 and _on_segment(c, d, b))
        or (d3 == 0.0 and _on_segment(a, b, c))
        or (d4 == 0.0 and _on_segment(a, b, d))
    )


def polygon_is_simple(points: Sequence[Point]) -> bool:
    """True when the closed polygon through `points` never touches or crosses itself."""
    count = len(points)
    if count < MIN_OUTLINE_POINTS:
        return False
    if len(set(points)) != count:
        return False
    edges = [(points[index], points[(index + 1) % count]) for index in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            adjacent = j == i + 1 or (i == 0 and j == count - 1)
            if adjacent:
                continue
            if _segments_intersect(edges[i], edges[j]):
                return False
    return True


class Part(BaseModel):
    """One physical part, with the outline a projector can draw around it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: PartId = Field(min_length=1)
    number: str = Field(min_length=1)
    name: str = Field(min_length=1)
    outline_mm: tuple[Point, ...]
    nominal_size_mm: Point
    marker_id: int | None = Field(default=None, ge=0)
    quantity: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_outline(self) -> Part:
        if len(self.outline_mm) < MIN_OUTLINE_POINTS:
            raise ValueError(
                f"part {self.id!r}: an outline needs at least {MIN_OUTLINE_POINTS} points, "
                f"got {len(self.outline_mm)}"
            )
        if not polygon_is_simple(self.outline_mm):
            raise ValueError(f"part {self.id!r}: outline is not a simple polygon")
        width, height = self.nominal_size_mm
        if width <= 0.0 or height <= 0.0:
            raise ValueError(f"part {self.id!r}: nominal_size_mm must be positive")
        return self


class Callout(BaseModel):
    """A note anchored to a point on the desk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    anchor_mm: Point
    kind: CalloutKind


class ExpectedObservation(BaseModel):
    """What the desk should see when this step is done.

    Stage 5.5 turns this into a verdict. It is authored data, so every field a verifier
    needs must be stated here rather than inferred: a tolerance that was never written down
    cannot be judged, and a verifier that invents one is worse than one that refuses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ObservationKind
    part_id: PartId | None = None
    target: float | None = None
    tolerance_mm: float | None = Field(default=None, gt=0.0)
    region_mm: RectMM | None = None
    from_state: Presence | None = None
    to_state: Presence | None = None
    require_hand_withdrawn: bool = False
    within_s: float | None = Field(default=None, gt=0.0)
    expected_payload: str | None = None

    @model_validator(mode="after")
    def _validate_kind(self) -> ExpectedObservation:
        if self.kind == "measurement" and (self.target is None or self.tolerance_mm is None):
            raise ValueError(
                "a measurement observation needs both target and tolerance_mm; "
                "an unstated tolerance cannot be judged"
            )
        if self.kind == "count" and self.target is None:
            raise ValueError("a count observation needs target")
        if self.kind == "state_transition" and (self.from_state is None or self.to_state is None):
            raise ValueError("a state_transition observation needs both from_state and to_state")
        if self.kind == "symbol_present" and self.expected_payload is None:
            raise ValueError("a symbol_present observation needs expected_payload")
        return self


class ProcedureStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: StepId = Field(min_length=1)
    ordinal: int = Field(ge=1)
    title: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    parts: tuple[PartId, ...] = ()
    tool: str | None = None
    # Reference-image *ids*, resolved to a `ReferenceImage` (and thence a content hash) by
    # the caller. Bytes never travel in a procedure: see `core/guidance/content.py`.
    images: tuple[str, ...] = ()
    callouts: tuple[Callout, ...] = ()
    expected_observation: ExpectedObservation
    requires_approver: bool = False
    estimated_seconds: int = Field(default=60, gt=0)


class Procedure(BaseModel):
    """An authored, revisioned work instruction.

    `revision` is required and has no default: a production record naming a procedure with
    no revision cannot answer "which document did they follow?", which is the whole point
    of keeping the record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    title: str = Field(min_length=1)
    product: str = Field(min_length=1)
    steps: tuple[ProcedureStep, ...]
    parts: tuple[Part, ...]

    @model_validator(mode="after")
    def _validate_document(self) -> Procedure:
        if not self.steps:
            raise ValueError(f"procedure {self.id!r}: needs at least one step")
        step_ids: set[StepId] = set()
        for step in self.steps:
            if step.id in step_ids:
                raise ValueError(f"procedure {self.id!r}: duplicate step id {step.id!r}")
            step_ids.add(step.id)
        ordinals = [step.ordinal for step in self.steps]
        expected = list(range(1, len(self.steps) + 1))
        if sorted(ordinals) != expected:
            raise ValueError(
                f"procedure {self.id!r}: ordinals must run 1..{len(self.steps)} with no gaps "
                f"and no repeats, got {sorted(ordinals)}"
            )
        part_ids: set[PartId] = set()
        for part in self.parts:
            if part.id in part_ids:
                raise ValueError(f"procedure {self.id!r}: duplicate part id {part.id!r}")
            part_ids.add(part.id)
        for step in self.steps:
            for part_id in step.parts:
                if part_id not in part_ids:
                    raise ValueError(
                        f"procedure {self.id!r}: step {step.id!r} names unknown part {part_id!r}"
                    )
            observed = step.expected_observation.part_id
            if observed is not None and observed not in part_ids:
                raise ValueError(
                    f"procedure {self.id!r}: step {step.id!r} expects unknown part {observed!r}"
                )
        # Canonical order, like `Scene`: the ordinal is what carries sequence, so a file
        # whose steps were re-sorted by an authoring tool is the same document and must
        # produce the same digest. It also lets `steps[0]` mean step 1 everywhere.
        object.__setattr__(self, "steps", tuple(sorted(self.steps, key=lambda item: item.ordinal)))
        object.__setattr__(self, "parts", tuple(sorted(self.parts, key=lambda item: item.id)))
        return self

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    def step(self, ordinal: int) -> ProcedureStep:
        for candidate in self.steps:
            if candidate.ordinal == ordinal:
                return candidate
        raise KeyError(f"procedure {self.id!r}: no step with ordinal {ordinal}")

    def part(self, part_id: PartId) -> Part:
        for candidate in self.parts:
            if candidate.id == part_id:
                return candidate
        raise KeyError(f"procedure {self.id!r}: no part {part_id!r}")
