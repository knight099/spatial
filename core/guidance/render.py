"""Turning a step into a scene. A pure function, and the only place guidance draws.

`render_guidance` takes a procedure, where we are in it, what the desk can see and what
state each part is in, and returns a `Scene`. It reads no clock, opens no socket and
touches no store: the same four arguments always produce the same drawing, which is what
lets Stage 0's diff send an update for the one outline that changed instead of a new scene.

Four decisions worth stating:

**No new element kinds.** Stage 0's `ElementKind` already covers all of this — an outline
is `outline`, a leader line is `arrow`, a callout or a part number is `text`, the
instruction panel is `rect`, the step badge is a `ring` with a `text`. Adding a kind would
be the cheap half: the browser renders every element as a div with the server's CSS and
special-cases only `ring`, so a new kind would silently draw a rectangle.

**Geometry travels in `style["points"]`** as an SVG points string in element-local
millimetres, because `SceneElement.style` values are `str | float | int | bool`. Widening
that type would widen the wire for every element in the system.

**State is a style key, not a colour.** `style["state"]` carries the `PartState` value and
`style["stroke-dasharray"]` a distinct dash pattern, because a projector on a green
workbench cannot rely on hue. Two states that differed only in colour would be one state.

**A callout is never silently dropped, and a warning is dropped last.** Callouts whose
authored anchor is not usable are relocated into slots under the panel in priority order;
anything that still does not fit is named in `message`, and a dropped *warning* says so in
as many words.

**Metres belong to Desk Sense, millimetres to the scene.** Guidance authors in millimetres
(CLAUDE.md) and `core.desk_sense.placement` reasons in metres, so every conversion here goes
through `core.surface.units` — the seam Stage 1 built for exactly this. A private converter
in this module would be a second, greppable-only-if-you-knew answer to the same question.

**A theme changes colour and nothing else.** Panel, text and badge colours come from `Theme`;
warning styling and the part-state stroke/dash table do not, and there is no argument by which
they could.

**Two neighbours own what this module would otherwise duplicate.** `core.guidance.fit` answers
"may we draw on this rectangle?" for the panel, the exploded area, the callouts and the
photographs alike, and `core.guidance.imagery` owns reference images and the caption that
stands in for one. This module composes them; it does not re-decide either question.

Element ids are stable and derived (`guidance-part-<id>`, `guidance-step-panel`,
`guidance-callout-<index>`), so an outline that changes colour is an update, not a
remove-and-add, and does not flicker.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.desk_sense.models import BoundsM, DeskSenseState
from core.desk_sense.placement import PlacementDecision, PlacementRequest, place
from core.guidance.catalogue import PartCatalogue
from core.guidance.content import EMPTY_IMAGES, ReferenceImage
from core.guidance.exploded import ExplodedLayout, LayoutImpossible, explode
from core.guidance.fit import is_usable, polygon_restricted
from core.guidance.imagery import IMAGE_MIN_LEGIBILITY, render_images
from core.guidance.models import Callout, CalloutKind, PartId, PartState, Point, Procedure
from core.guidance.theme import (
    DEFAULT_THEME,
    WARNING_BACKGROUND_RGB,
    WARNING_TEXT_RGB,
    Theme,
    accent,
    css_rgb,
    panel_background,
    panel_text,
)
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.units import bounds_m_from_rect, point_mm_to_m, rect_from_bounds_m

INSTRUCTION_PANEL_MM = (220.0, 140.0)
PART_BADGE_MM = 18.0
EXPLODED_AREA_MM = (300.0, 200.0)
CALLOUT_MM = (220.0, 24.0)
PART_LABEL_MM = (30.0, 8.0)

# Where the panel goes when the desk has never been surveyed. Stage 4 open item 7: on this
# hardware the perception loop has never observed a projector raster, so a `None` state
# means "nothing observed yet", not "calibration lost", and refusing would make the whole
# stage untestable. The corner is the documented guess, and `message` says it is a guess.
DEFAULT_PANEL_ORIGIN_MM = (20.0, 20.0)

PANEL_ID = "guidance-step-panel"
EXPLODED_AREA_ID = "guidance-exploded-area"

CALLOUT_MIN_LEGIBILITY = 0.4

# An `arrow` between two points has no thickness, and `RectMM` requires a positive extent.
MIN_SPAN_MM = 1.0

MAX_RELOCATED_CALLOUTS = 3
CALLOUT_PRIORITY: Mapping[CalloutKind, int] = {"warning": 0, "measurement": 1, "note": 2}

PART_STATE_STROKE: Mapping[PartState, str] = {
    PartState.not_started: "#4a4a4a",
    PartState.staged: "#4aa3ff",
    PartState.installed: "#7fe07f",
    PartState.verified: "#ffffff",
    PartState.failed: "#ff6b6b",
}
# Redundant with the stroke on purpose: hue alone is not a channel on a lit bench.
PART_STATE_DASH: Mapping[PartState, str] = {
    PartState.not_started: "4 6",
    PartState.staged: "12 4",
    PartState.installed: "none",
    PartState.verified: "none",
    PartState.failed: "2 3",
}
PART_STATE_WIDTH: Mapping[PartState, float] = {
    PartState.not_started: 0.6,
    PartState.staged: 1.2,
    PartState.installed: 1.6,
    PartState.verified: 2.0,
    PartState.failed: 2.0,
}


@dataclass(frozen=True)
class GuidanceView:
    """What the desk should show for one step, and what it could not show."""

    scene: Scene
    layout: ExplodedLayout | None
    placement: PlacementDecision
    message: str | None


def _points_string(points: Sequence[Point], origin: Point) -> str:
    """SVG points, element-local, in millimetres. Three decimals is a micron."""
    return " ".join(f"{x - origin[0]:.3f},{y - origin[1]:.3f}" for x, y in points)


def _span_rect(points: Sequence[Point]) -> RectMM:
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    width = max(max(xs) - min(xs), MIN_SPAN_MM)
    height = max(max(ys) - min(ys), MIN_SPAN_MM)
    return RectMM(x_mm=min(xs), y_mm=min(ys), w_mm=width, h_mm=height)


def _unsurveyed_placement(reason: str) -> PlacementDecision:
    rect = RectMM(
        x_mm=DEFAULT_PANEL_ORIGIN_MM[0],
        y_mm=DEFAULT_PANEL_ORIGIN_MM[1],
        w_mm=INSTRUCTION_PANEL_MM[0],
        h_mm=INSTRUCTION_PANEL_MM[1],
    )
    return PlacementDecision(PANEL_ID, bounds_m_from_rect(rect), False, reason)


def _place_panel(
    desk_state: DeskSenseState | None, preferred_origin_mm: Point | None
) -> PlacementDecision:
    if desk_state is None:
        return _unsurveyed_placement(
            "The desk has not been surveyed yet, so the panel is in its default corner."
        )
    preferred_m = None if preferred_origin_mm is None else point_mm_to_m(preferred_origin_mm)
    return place(
        PlacementRequest(PANEL_ID, point_mm_to_m(INSTRUCTION_PANEL_MM), preferred_m),
        polygon_restricted(desk_state),
    )


def _place_exploded_area(
    desk_state: DeskSenseState | None, panel: PlacementDecision
) -> RectMM | None:
    if desk_state is None:
        return RectMM(
            x_mm=DEFAULT_PANEL_ORIGIN_MM[0] + INSTRUCTION_PANEL_MM[0] + 20.0,
            y_mm=DEFAULT_PANEL_ORIGIN_MM[1],
            w_mm=EXPLODED_AREA_MM[0],
            h_mm=EXPLODED_AREA_MM[1],
        )
    occupied: tuple[BoundsM, ...] = () if panel.bounds_m is None else (panel.bounds_m,)
    decision = place(
        PlacementRequest(EXPLODED_AREA_ID, point_mm_to_m(EXPLODED_AREA_MM), None),
        polygon_restricted(desk_state),
        occupied_by_others=occupied,
    )
    return None if decision.bounds_m is None else rect_from_bounds_m(decision.bounds_m)


def _panel_elements(
    rect: RectMM, ordinal: int, total: int, title: str, instruction: str, theme: Theme
) -> tuple[SceneElement, ...]:
    inset = 6.0
    return (
        SceneElement(
            id=PANEL_ID,
            kind="rect",
            bounds=rect,
            z=20,
            style={"background": panel_background(theme), "border-radius": "4px"},
        ),
        SceneElement(
            id="guidance-step-badge",
            kind="ring",
            bounds=RectMM(
                x_mm=rect.x_mm + inset,
                y_mm=rect.y_mm + inset,
                w_mm=PART_BADGE_MM,
                h_mm=PART_BADGE_MM,
            ),
            z=22,
            parent=PANEL_ID,
            content=f"{ordinal}/{total}",
            style={
                "progress": ordinal / total,
                "complete": ordinal == total,
                "color": accent(theme),
            },
        ),
        SceneElement(
            id="guidance-step-title",
            kind="text",
            bounds=RectMM(
                x_mm=rect.x_mm + inset * 2 + PART_BADGE_MM,
                y_mm=rect.y_mm + inset,
                w_mm=rect.w_mm - inset * 3 - PART_BADGE_MM,
                h_mm=PART_BADGE_MM,
            ),
            z=21,
            parent=PANEL_ID,
            content=title,
            style={"color": panel_text(theme), "font-size": "9px", "font-weight": "600"},
        ),
        SceneElement(
            id="guidance-step-instruction",
            kind="text",
            bounds=RectMM(
                x_mm=rect.x_mm + inset,
                y_mm=rect.y_mm + inset * 2 + PART_BADGE_MM,
                w_mm=rect.w_mm - inset * 2,
                h_mm=rect.h_mm - inset * 3 - PART_BADGE_MM,
            ),
            z=21,
            parent=PANEL_ID,
            content=instruction,
            style={"color": panel_text(theme), "font-size": "7px"},
        ),
    )


def _part_elements(
    layout: ExplodedLayout,
    catalogue: PartCatalogue,
    part_states: Mapping[PartId, PartState],
) -> tuple[SceneElement, ...]:
    elements: list[SceneElement] = []
    for item in layout.items:
        state = part_states.get(item.part_id, PartState.not_started)
        rect = _span_rect(item.outline_mm)
        elements.append(
            SceneElement(
                id=f"guidance-part-{item.part_id}",
                kind="outline",
                bounds=rect,
                z=10,
                style={
                    "points": _points_string(item.outline_mm, (rect.x_mm, rect.y_mm)),
                    "state": state.value,
                    "stroke": PART_STATE_STROKE[state],
                    "stroke-dasharray": PART_STATE_DASH[state],
                    "stroke-width": PART_STATE_WIDTH[state],
                    "fill": "none",
                },
            )
        )
        elements.append(
            SceneElement(
                id=f"guidance-part-label-{item.part_id}",
                kind="text",
                bounds=RectMM(
                    x_mm=item.origin_mm[0],
                    y_mm=rect.y_mm + rect.h_mm + 1.0,
                    w_mm=PART_LABEL_MM[0],
                    h_mm=PART_LABEL_MM[1],
                ),
                z=11,
                content=catalogue.get(item.part_id).number,
                style={"color": "#c8c8c8", "font-size": "6px"},
            )
        )
        if item.leader_to_mm is not None:
            segment = (
                (rect.x_mm + rect.w_mm / 2.0, rect.y_mm + rect.h_mm / 2.0),
                item.leader_to_mm,
            )
            leader_rect = _span_rect(segment)
            elements.append(
                SceneElement(
                    id=f"guidance-leader-{item.part_id}",
                    kind="arrow",
                    bounds=leader_rect,
                    z=9,
                    style={
                        "points": _points_string(
                            segment, (leader_rect.x_mm, leader_rect.y_mm)
                        ),
                        "stroke": "#8a8a8a",
                        "stroke-width": 0.4,
                    },
                )
            )
    return tuple(elements)


def _callout_rect(anchor: Point) -> RectMM:
    return RectMM(x_mm=anchor[0], y_mm=anchor[1], w_mm=CALLOUT_MM[0], h_mm=CALLOUT_MM[1])


def _callout_element(
    index: int, callout: Callout, rect: RectMM, relocated: bool, theme: Theme
) -> SceneElement:
    """A warning takes no colour from `theme`, and there is no route by which it could.

    Fixed by legibility, not by brand: a warning in a customer's palette is a warning that
    reads as decoration. `core/guidance/theme.py` owns the two constants and the `Theme` has
    no field that reaches them.
    """
    warning = callout.kind == "warning"
    return SceneElement(
        id=f"guidance-callout-{index}",
        kind="text",
        bounds=rect,
        z=30,
        content=callout.text,
        style={
            "callout": callout.kind,
            "relocated": relocated,
            "color": css_rgb(WARNING_TEXT_RGB) if warning else panel_text(theme),
            "background": css_rgb(WARNING_BACKGROUND_RGB) if warning else panel_background(theme),
            "font-size": "7px",
            "font-weight": "700" if warning else "400",
        },
    )


def _relocation_slots(panel: PlacementDecision) -> tuple[RectMM, ...]:
    """Stacked under the panel. No panel means no slots — there is nowhere to stack."""
    if panel.bounds_m is None:
        return ()
    rect = rect_from_bounds_m(panel.bounds_m)
    return tuple(
        RectMM(
            x_mm=rect.x_mm,
            y_mm=rect.y_mm + rect.h_mm + 2.0 + index * (CALLOUT_MM[1] + 2.0),
            w_mm=CALLOUT_MM[0],
            h_mm=CALLOUT_MM[1],
        )
        for index in range(MAX_RELOCATED_CALLOUTS)
    )


def _render_callouts(
    callouts: Sequence[Callout],
    panel: PlacementDecision,
    desk_state: DeskSenseState | None,
    theme: Theme,
) -> tuple[tuple[SceneElement, ...], tuple[Callout, ...]]:
    """Returns the elements to draw and the callouts that could not be drawn at all."""
    at_anchor: list[SceneElement] = []
    homeless: list[tuple[int, Callout]] = []
    for index, callout in enumerate(callouts):
        rect = _callout_rect(callout.anchor_mm)
        if is_usable(rect, desk_state, min_legibility=CALLOUT_MIN_LEGIBILITY):
            at_anchor.append(_callout_element(index, callout, rect, False, theme))
        else:
            homeless.append((index, callout))

    slots = [
        slot
        for slot in _relocation_slots(panel)
        if is_usable(slot, desk_state, min_legibility=CALLOUT_MIN_LEGIBILITY)
    ]
    # Warnings first, then measurements, then notes; ties by authored order, so the drawing
    # is deterministic and a warning is the last thing that can be dropped.
    homeless.sort(key=lambda pair: (CALLOUT_PRIORITY[pair[1].kind], pair[0]))
    relocated: list[SceneElement] = []
    dropped: list[Callout] = []
    for position, (index, callout) in enumerate(homeless):
        if position < len(slots):
            relocated.append(_callout_element(index, callout, slots[position], True, theme))
        else:
            dropped.append(callout)
    return (*at_anchor, *relocated), tuple(dropped)


def render_guidance(
    procedure: Procedure,
    step_ordinal: int,
    desk_state: DeskSenseState | None,
    part_states: Mapping[PartId, PartState],
    *,
    catalogue: PartCatalogue,
    preferred_panel_origin_mm: Point | None = None,
    assembly_anchor_mm: Point | None = None,
    theme: Theme = DEFAULT_THEME,
    images: Mapping[str, ReferenceImage] = EMPTY_IMAGES,
    available_hashes: frozenset[str] | None = None,
    image_min_legibility: float = IMAGE_MIN_LEGIBILITY,
) -> GuidanceView:
    """Draw one step. Raises `KeyError` when `step_ordinal` is not in the procedure.

    `theme` is applied without being validated: `validate_theme` belongs at the boundary where
    a customer's palette is accepted, and a renderer that refused mid-procedure would blank a
    running station over a colour. `available_hashes` is the set of content hashes the caller
    can actually serve; `None` means the caller has not checked, and every referenced image is
    drawn as an image.
    """
    step = procedure.step(step_ordinal)
    notes: list[str] = []

    panel = _place_panel(desk_state, preferred_panel_origin_mm)
    elements: list[SceneElement] = []
    if panel.bounds_m is None:
        notes.append(panel.reason)
    else:
        elements.extend(
            _panel_elements(
                rect_from_bounds_m(panel.bounds_m),
                step.ordinal,
                procedure.total_steps,
                step.title,
                step.instruction,
                theme,
            )
        )
        if desk_state is None:
            notes.append(panel.reason)

    occupied: list[BoundsM] = [] if panel.bounds_m is None else [panel.bounds_m]

    layout: ExplodedLayout | None = None
    if step.parts:
        area = _place_exploded_area(desk_state, panel)
        if area is None:
            notes.append("There is no clear area for the exploded view of the parts.")
        else:
            try:
                layout = explode(
                    catalogue,
                    step.parts,
                    area_mm=area,
                    assembly_anchor_mm=assembly_anchor_mm,
                )
            except LayoutImpossible as exc:
                notes.append(str(exc))
            else:
                elements.extend(_part_elements(layout, catalogue, part_states))
                occupied.append(bounds_m_from_rect(area))

    image_elements, image_notes = render_images(
        step.images,
        images,
        desk_state,
        theme,
        occupied,
        available_hashes,
        fallback_origin_mm=(
            DEFAULT_PANEL_ORIGIN_MM[0],
            DEFAULT_PANEL_ORIGIN_MM[1] + INSTRUCTION_PANEL_MM[1] + 20.0,
        ),
        min_legibility=image_min_legibility,
    )
    elements.extend(image_elements)
    notes.extend(image_notes)

    callout_elements, dropped = _render_callouts(step.callouts, panel, desk_state, theme)
    elements.extend(callout_elements)
    for callout in dropped:
        if callout.kind == "warning":
            notes.append(f"A warning could not be shown anywhere: {callout.text}")
        else:
            notes.append(f"A {callout.kind} could not be shown: {callout.text}")

    return GuidanceView(
        scene=Scene(elements=tuple(elements)),
        layout=layout,
        placement=panel,
        message=" ".join(notes) if notes else None,
    )
