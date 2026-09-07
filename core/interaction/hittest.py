"""Hit-testing with hover hysteresis.

Asymmetric on purpose: entering an element requires the exact bounds, while
staying inside it tolerates a margin. Symmetric bounds make a fingertip parked on
an edge oscillate between enter and leave every frame, which reads as a flickering
interface and makes dwell impossible to complete near a boundary.

Entry reuses `PlanarUIElement.contains`, so there is one definition of "inside this
element" and this module only adds the expanded test the margin needs.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.projection.planar import PlanarUIElement

DEFAULT_MARGIN_M = 0.004


def _within_margin(
    position_m: tuple[float, float],
    bounds_m: tuple[float, float, float, float],
    margin_m: float,
) -> bool:
    x, y, w, h = bounds_m
    return (
        x - margin_m <= position_m[0] <= x + w + margin_m
        and y - margin_m <= position_m[1] <= y + h + margin_m
    )


def hit_test(
    position_m: tuple[float, float],
    elements: Sequence[PlanarUIElement],
    current_target_id: str | None,
    margin_m: float = DEFAULT_MARGIN_M,
) -> str | None:
    """The element the fingertip is on, holding `current_target_id` where it can.

    A held id whose element has left the scene is simply not held: the hover falls
    through to an ordinary exact-bounds test rather than persisting on nothing.
    """
    if current_target_id is not None:
        held = next((item for item in elements if item.id == current_target_id), None)
        if held is not None and _within_margin(position_m, held.bounds_m, margin_m):
            return held.id
    for element in reversed(elements):
        if element.contains(position_m):
            return element.id
    return None
