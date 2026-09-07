"""Exploded layout: where each part of an assembly is drawn on a free patch of desk.

Three decisions are worth stating, because each one refuses something that would look
better and inform worse.

**One scale for every part.** Relative size is information: it is how an operator tells the
M4 bolt from the M5 without reading a label. Scaling parts individually to fill their cells
would make the layout tidier and the desk a liar.

**Never larger than life.** The scale is capped at 1.0. A projected outline is something an
operator lays a real part against, so an enlarged outline is not a diagram, it is a wrong
answer with a confident border.

**Refusal below legibility.** Under `MIN_SCALE` the drawing stops being usable, and
`LayoutImpossible` carries a reason the operator can act on ("clear the desk", "use a
larger area"). An illegible drawing is worse than an honest refusal, because it still
reads as guidance.

Everything here is pure arithmetic over an ordered input, so the layout is deterministic:
the same parts in the same area always produce the same drawing, which is what lets Stage
0's diff send nothing at all when nothing moved.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from core.guidance.catalogue import PartCatalogue
from core.guidance.models import PartId, Point
from core.surface.scene import RectMM

MIN_SCALE = 0.35
MAX_SCALE = 1.0
DEFAULT_GAP_MM = 12.0


class LayoutImpossible(ValueError):
    """The area cannot hold these parts legibly. The message is for the operator."""


class ExplodedItem(BaseModel):
    """One part, placed. `outline_mm` is already scaled and translated into desk space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    part_id: PartId = Field(min_length=1)
    origin_mm: Point
    outline_mm: tuple[Point, ...]
    leader_to_mm: Point | None = None
    order: int = Field(ge=0)


class ExplodedLayout(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    items: tuple[ExplodedItem, ...]
    bounds_mm: RectMM
    scale: float = Field(gt=0.0)

    def item(self, part_id: PartId) -> ExplodedItem:
        for candidate in self.items:
            if candidate.part_id == part_id:
                return candidate
        raise KeyError(f"no part {part_id!r} in this layout")


def _grid_scale(
    columns: int, rows: int, cell_w: float, cell_h: float, area: RectMM, gap_mm: float
) -> float:
    """The largest uniform scale at which `columns` x `rows` cells fit in `area`."""
    usable_w = area.w_mm - (columns - 1) * gap_mm
    usable_h = area.h_mm - (rows - 1) * gap_mm
    if usable_w <= 0.0 or usable_h <= 0.0:
        return 0.0
    return min(usable_w / (columns * cell_w), usable_h / (rows * cell_h), MAX_SCALE)


def explode(
    catalogue: PartCatalogue,
    part_ids: Sequence[PartId],
    *,
    area_mm: RectMM,
    gap_mm: float = DEFAULT_GAP_MM,
    assembly_anchor_mm: Point | None = None,
) -> ExplodedLayout:
    """Lay `part_ids` out in assembly order inside `area_mm`, at one scale for all of them.

    Cells are uniform — every cell is as large as the largest part — which is what makes
    non-overlap a property of the arithmetic rather than something to check afterwards.
    """
    if not part_ids:
        raise LayoutImpossible("no parts to lay out")
    if gap_mm < 0.0:
        raise ValueError(f"gap_mm cannot be negative, got {gap_mm}")

    bounds = [catalogue.bounds_mm(part_id) for part_id in part_ids]
    cell_w = max(rect.w_mm for rect in bounds)
    cell_h = max(rect.h_mm for rect in bounds)

    count = len(part_ids)
    area_aspect = math.log(area_mm.w_mm / area_mm.h_mm)
    # Ranked lexicographically: the largest scale first, then the grid whose shape best
    # matches the area, then the fewest columns. Scale comes first because legibility beats
    # tidiness; the aspect term settles the common tie, where several grids all reach the
    # 1.0 cap and only one of them looks like the space it is drawn in.
    best: tuple[float, float, int] | None = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        scale = _grid_scale(columns, rows, cell_w, cell_h, area_mm, gap_mm)
        if scale <= 0.0:
            continue
        grid_aspect = math.log((columns * cell_w) / (rows * cell_h))
        candidate = (scale, -abs(grid_aspect - area_aspect), -columns)
        if best is None or candidate > best:
            best = candidate
    best_scale = 0.0 if best is None else best[0]
    best_columns = 1 if best is None else -best[2]
    if best_scale < MIN_SCALE:
        raise LayoutImpossible(
            f"{count} part(s) need a scale of {best_scale:.2f} to fit "
            f"{area_mm.w_mm:.0f} x {area_mm.h_mm:.0f} mm, below the legible minimum "
            f"of {MIN_SCALE:.2f}; clear more desk or use a larger area"
        )

    columns = best_columns
    rows = math.ceil(count / columns)
    scaled_w = cell_w * best_scale
    scaled_h = cell_h * best_scale
    grid_w = columns * scaled_w + (columns - 1) * gap_mm
    grid_h = rows * scaled_h + (rows - 1) * gap_mm
    left = area_mm.x_mm + (area_mm.w_mm - grid_w) / 2.0
    # Row 0 is the top row, so assembly order reads the way a page does.
    top = area_mm.y_mm + (area_mm.h_mm + grid_h) / 2.0

    items: list[ExplodedItem] = []
    for order, part_id in enumerate(part_ids):
        column, row = order % columns, order // columns
        cell_x = left + column * (scaled_w + gap_mm)
        cell_y = top - (row + 1) * scaled_h - row * gap_mm
        outline = catalogue.outline_mm(part_id)
        part_bounds = catalogue.bounds_mm(part_id)
        # Centre the part in its cell: cells are sized for the largest part, so a small
        # part sitting in a corner would read as if it were placed, not just drawn.
        origin_x = cell_x + (scaled_w - part_bounds.w_mm * best_scale) / 2.0
        origin_y = cell_y + (scaled_h - part_bounds.h_mm * best_scale) / 2.0
        placed = tuple(
            (
                origin_x + (x - part_bounds.x_mm) * best_scale,
                origin_y + (y - part_bounds.y_mm) * best_scale,
            )
            for x, y in outline
        )
        items.append(
            ExplodedItem(
                part_id=part_id,
                origin_mm=(origin_x, origin_y),
                outline_mm=placed,
                leader_to_mm=assembly_anchor_mm,
                order=order,
            )
        )

    return ExplodedLayout(
        items=tuple(items),
        bounds_mm=RectMM(x_mm=left, y_mm=top - grid_h, w_mm=grid_w, h_mm=grid_h),
        scale=best_scale,
    )
