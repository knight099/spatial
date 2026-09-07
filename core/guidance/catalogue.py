"""The part catalogue: every outline materialised once, at construction.

Nothing here computes at query time. A lazy outline is a fast-loop hazard — the first frame
that needed it would pay for a 400-point simplification inside a 33 ms budget — so the
constructor does all of it and the accessors are lookups.

Bounds are derived from the outline, never from the authored `nominal_size_mm`. A declared
size that has drifted from the geometry is how a projected outline ends up the wrong size on
a real part, so the outline wins and the disagreement is logged with both numbers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from core.guidance import geometry
from core.guidance.models import Part, PartId, Point, Procedure
from core.surface.scene import RectMM

logger = logging.getLogger("spatial.guidance")

DEFAULT_SIMPLIFY_MM = 0.5
# Half a millimetre is the simplification tolerance, so a declared size that differs by
# more than the tolerance itself is a real disagreement rather than a rounding artefact.
NOMINAL_TOLERANCE_MM = 0.5


def _bounds_of(outline: tuple[Point, ...]) -> RectMM:
    xs = [x for x, _ in outline]
    ys = [y for _, y in outline]
    return RectMM(
        x_mm=min(xs), y_mm=min(ys), w_mm=max(xs) - min(xs), h_mm=max(ys) - min(ys)
    )


class PartCatalogue:
    """Part id → geometry and metadata, all of it precomputed."""

    def __init__(self, parts: Mapping[PartId, Part], *, simplify_mm: float = DEFAULT_SIMPLIFY_MM):
        self._parts: dict[PartId, Part] = dict(parts)
        self._outlines: dict[PartId, tuple[Point, ...]] = {}
        self._bounds: dict[PartId, RectMM] = {}
        self._by_marker: dict[int, PartId] = {}
        for part_id, part in self._parts.items():
            outline = geometry.simplify_polygon(part.outline_mm, simplify_mm)
            self._outlines[part_id] = outline
            bounds = _bounds_of(outline)
            self._bounds[part_id] = bounds
            self._warn_on_nominal_disagreement(part, bounds)
            if part.marker_id is not None:
                if part.marker_id in self._by_marker:
                    raise ValueError(
                        f"marker {part.marker_id} is claimed by both "
                        f"{self._by_marker[part.marker_id]!r} and {part_id!r}"
                    )
                self._by_marker[part.marker_id] = part_id

    @staticmethod
    def _warn_on_nominal_disagreement(part: Part, bounds: RectMM) -> None:
        declared_w, declared_h = part.nominal_size_mm
        if (
            abs(declared_w - bounds.w_mm) > NOMINAL_TOLERANCE_MM
            or abs(declared_h - bounds.h_mm) > NOMINAL_TOLERANCE_MM
        ):
            logger.warning(
                "part %s declares %.2f x %.2f mm but its outline measures %.2f x %.2f mm; "
                "the outline wins",
                part.id,
                declared_w,
                declared_h,
                bounds.w_mm,
                bounds.h_mm,
            )

    @classmethod
    def from_procedure(
        cls, procedure: Procedure, *, simplify_mm: float = DEFAULT_SIMPLIFY_MM
    ) -> PartCatalogue:
        return cls({part.id: part for part in procedure.parts}, simplify_mm=simplify_mm)

    def get(self, part_id: PartId) -> Part:
        try:
            return self._parts[part_id]
        except KeyError as exc:
            raise KeyError(f"no part {part_id!r} in the catalogue") from exc

    def outline_mm(self, part_id: PartId) -> tuple[Point, ...]:
        self.get(part_id)
        return self._outlines[part_id]

    def bounds_mm(self, part_id: PartId) -> RectMM:
        self.get(part_id)
        return self._bounds[part_id]

    def by_marker(self, marker_id: int) -> Part | None:
        """`None` is the common case, not an error: most parts carry no fiducial."""
        part_id = self._by_marker.get(marker_id)
        return None if part_id is None else self._parts[part_id]

    def ids(self) -> tuple[PartId, ...]:
        return tuple(sorted(self._parts))

    def __len__(self) -> int:
        return len(self._parts)
