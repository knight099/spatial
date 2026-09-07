"""Dwell feedback as scene elements.

The ring is an ordinary scene element, so it inherits the Stage 0 transport and
warp and needs no special path to the projector. Progress is carried in `style`
for the renderer to draw; this module makes no drawing decisions and computes no
pixels.
"""

from __future__ import annotations

from collections.abc import Mapping

from core.interaction.dwell import DwellPhase, DwellState
from core.surface import RectMM, Scene, SceneElement
from core.surface.units import point_m_to_mm

RING_DIAMETER_MM = 34.0
RING_Z = 1000
_ID_PREFIX = "dwell-ring-"

_VISIBLE_PHASES = frozenset({DwellPhase.charging, DwellPhase.activated})


def ring_id(hand_id: str) -> str:
    return f"{_ID_PREFIX}{hand_id}"


def dwell_ring_element(hand_id: str, state: DwellState) -> SceneElement | None:
    """The ring for one hand, or `None` when there is no charge worth showing.

    Idle and cooldown draw nothing: a ring left behind after activation would read as
    a dwell that is still charging, which is exactly the wrong thing to show.
    """
    if state.phase not in _VISIBLE_PHASES or state.position_m is None:
        return None
    x_mm, y_mm = point_m_to_mm(state.position_m)
    return SceneElement(
        id=ring_id(hand_id),
        kind="ring",
        bounds=RectMM(
            x_mm=x_mm - RING_DIAMETER_MM / 2,
            y_mm=y_mm - RING_DIAMETER_MM / 2,
            w_mm=RING_DIAMETER_MM,
            h_mm=RING_DIAMETER_MM,
        ),
        z=RING_Z,
        style={
            "progress": state.progress,
            "complete": state.phase is DwellPhase.activated,
        },
    )


def apply_dwell_rings(scene: Scene, states: Mapping[str, DwellState]) -> Scene:
    """`scene` with its dwell rings replaced by exactly the ones `states` calls for."""
    wanted: dict[str, SceneElement] = {}
    for hand_id, state in states.items():
        element = dwell_ring_element(hand_id, state)
        if element is not None:
            wanted[element.id] = element

    result = scene
    for element_id in scene.element_ids():
        if element_id.startswith(_ID_PREFIX) and element_id not in wanted:
            result = result.without_element(element_id)
    for element in wanted.values():
        result = result.with_element(element)
    return result
