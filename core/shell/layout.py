"""Where the panels actually go, and the scene that draws them.

Pure: no clock, no store, no socket, no desk observation. `resolve_layout` asks Stage 2's
`place` once per visible panel and `layout` turns the answers into a `Scene`. Called on
mutation and on a material change in the desk, never per frame.

Four decisions, each one a place the obvious version is wrong:

- **Desk Sense decides, the shell prefers.** Every position here comes back from `place`, which
  refuses a region that is `occupied` *or* `unknown`. The shell never writes bounds it chose
  itself, so "the shell drew a panel over a customer's part" cannot happen by a different route.

- **Panels do not overlap each other either.** Already-placed panels are passed down as
  `occupied_by_others`, so the second panel is laid out against the first. Desk Sense knows about
  clutter, not about our own panels.

- **A pinned panel is never relocated.** If the desk no longer allows the spot the operator put
  it in, it is left out of the scene with a reason — moving something somebody deliberately
  positioned is worse than not showing it, and drawing it anyway is worst of all.

- **An unplaceable panel is never silent.** One status element carries the reasons. A panel that
  simply vanished would read as a bug to the operator and hide one from us.

Millimetres in, millimetres out. `place` works in metres, and the conversion happens here
through `core.surface.units` — the one metre/millimetre seam this package touches.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from core.desk_sense.models import BoundsM, DeskSenseState
from core.desk_sense.placement import PlacementRequest, place
from core.shell.models import Panel, PanelId, Workspace
from core.shell.paint import (
    body_style,
    chrome_style,
    close_style,
    resize_style,
    status_style,
    title_style,
)
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.units import bounds_m_from_rect, point_mm_to_m, rect_from_bounds_m

#: Every element the shell owns starts with this. `ShellController` diffs exactly this prefix,
#: so the fast loop's `pointer` and guidance's own elements are untouched by a shell mutation.
SHELL_ID_PREFIX = "shell-"

#: The status element's id — one, not one per panel: a desk with nowhere to put six panels does
#: not need six messages.
STATUS_ID = f"{SHELL_ID_PREFIX}status"

#: The title bar's height, and the side of the close and resize targets, in millimetres. 24 mm
#: is the smallest square a dwell can be aimed at reliably (Stage 1's measurement), so it is a
#: floor on the chrome rather than a style choice.
CHROME_MM = 24.0

#: Stacking room per panel, so chrome, title, targets and content sit above their own body
#: without colliding with the next panel's. A panel's z is multiplied by this, and a content
#: element asking for more than the band holds is clamped to the top of it.
Z_STRIDE = 100

#: Where a panel's content starts within its band. Below it: body, chrome, title, targets.
CONTENT_Z_OFFSET = 4

#: Where the status message goes when there is one — the near-left edge of the desk, out of the
#: way of work, and above every panel so nothing can bury it.
STATUS_BOUNDS_MM = RectMM(x_mm=10.0, y_mm=10.0, w_mm=260.0, h_mm=30.0)
STATUS_Z = 100_000


@dataclass(frozen=True)
class PanelPlacement:
    """Where one panel ended up, or why it did not: the layout's whole answer per panel."""

    panel_id: PanelId
    bounds_mm: RectMM | None
    honoured_preference: bool
    reason: str

    @property
    def placed(self) -> bool:
        return self.bounds_mm is not None


def resolve_layout(
    workspace: Workspace,
    desk_state: DeskSenseState,
    *,
    min_legibility: float = 0.5,
) -> tuple[PanelPlacement, ...]:
    """One `PanelPlacement` per visible panel, bottom of the stack first.

    In z-order deliberately: the lowest panel is placed first and the ones above it are laid
    out around it. A desk with room for three of four panels then keeps the three the operator
    has had longest, rather than whichever the iteration order happened to reach.
    """
    taken: list[BoundsM] = []
    placements: list[PanelPlacement] = []
    for panel in workspace.visible_panels():
        placement = _place_one(panel, desk_state, min_legibility, taken)
        if placement.bounds_mm is not None:
            taken.append(bounds_m_from_rect(placement.bounds_mm))
        placements.append(placement)
    return tuple(placements)


def _place_one(
    panel: Panel,
    desk_state: DeskSenseState,
    min_legibility: float,
    taken: list[BoundsM],
) -> PanelPlacement:
    preferred: tuple[float, float] | None
    if panel.pinned:
        # Pinning is about *this* spot, so a panel pinned without ever having stated a
        # preference is pinned where it is. Passing `None` here would ask `place` to choose,
        # every answer would read as a relocation, and the panel the operator just pinned
        # would be the one that disappeared.
        preferred = panel.preferred_origin_mm or panel.origin_mm
    else:
        # `None` means "anywhere", and the current bounds are not a preference — they are
        # wherever the desk allowed it last time.
        preferred = panel.preferred_origin_mm
    decision = place(
        PlacementRequest(
            panel_id=panel.id,
            size_m=point_mm_to_m(panel.size_mm),
            preferred_origin_m=None if preferred is None else point_mm_to_m(preferred),
            min_legibility=min_legibility,
        ),
        desk_state,
        occupied_by_others=tuple(taken),
    )
    if panel.pinned and not decision.honoured_preference:
        # Pinned: the only acceptable answer was the spot the operator chose. Whatever `place`
        # would have moved it to is discarded, and the reason it gave is the reason it is not
        # on the desk — it already says whether that was clutter or legibility.
        return PanelPlacement(
            panel_id=panel.id,
            bounds_mm=None,
            honoured_preference=False,
            reason=f"{panel.title} is pinned there and I have not moved it. {decision.reason}",
        )
    return PanelPlacement(
        panel_id=panel.id,
        bounds_mm=None if decision.bounds_m is None else rect_from_bounds_m(decision.bounds_m),
        honoured_preference=decision.honoured_preference,
        reason=decision.reason,
    )


def layout(
    workspace: Workspace,
    desk_state: DeskSenseState,
    *,
    min_legibility: float = 0.5,
    content: Mapping[PanelId, tuple[SceneElement, ...]] | None = None,
) -> tuple[Scene, tuple[PanelPlacement, ...]]:
    """The scene the shell wants on the desk, and where every visible panel went.

    `content` is a provider's already-translated elements per panel (Task 6). Absent, the panels
    are drawn as chrome and a title, which is what a panel with no content looks like.
    """
    placements = resolve_layout(workspace, desk_state, min_legibility=min_legibility)
    by_id = {placement.panel_id: placement for placement in placements}
    elements: list[SceneElement] = []
    for panel in workspace.visible_panels():
        placement = by_id[panel.id]
        if placement.bounds_mm is None:
            continue
        elements.extend(
            _panel_elements(
                panel,
                placement.bounds_mm,
                focused=workspace.focused == panel.id,
                content=(content or {}).get(panel.id, ()),
            )
        )
    refused = [placement for placement in placements if placement.bounds_mm is None]
    if refused:
        elements.append(_status_element(refused))
    return Scene(elements=tuple(elements)), placements


def _panel_elements(
    panel: Panel,
    bounds: RectMM,
    *,
    focused: bool,
    content: tuple[SceneElement, ...],
) -> list[SceneElement]:
    """A body, a title bar, its text, a close target and a resize corner — in that order.

    The targets sit above the chrome, and the chrome above the body, so Stage 1's
    topmost-wins hit test resolves a dwell on the close square to the close square.
    """
    base = panel.z * Z_STRIDE
    chrome_h = min(CHROME_MM, bounds.h_mm / 2.0)
    target = min(CHROME_MM, bounds.w_mm / 2.0, bounds.h_mm / 2.0)
    body = SceneElement(
        id=f"{SHELL_ID_PREFIX}panel-{panel.id}",
        kind="rect",
        bounds=bounds,
        z=base,
        interactive=True,
        style=body_style(focused=focused, pinned=panel.pinned),
    )
    chrome = SceneElement(
        id=f"{SHELL_ID_PREFIX}chrome-{panel.id}",
        kind="rect",
        bounds=RectMM(x_mm=bounds.x_mm, y_mm=bounds.y_mm, w_mm=bounds.w_mm, h_mm=chrome_h),
        z=base + 1,
        interactive=True,
        style=chrome_style(focused=focused),
    )
    title = SceneElement(
        id=f"{SHELL_ID_PREFIX}title-{panel.id}",
        kind="text",
        bounds=RectMM(
            x_mm=bounds.x_mm,
            y_mm=bounds.y_mm,
            w_mm=max(bounds.w_mm - target, 1.0),
            h_mm=chrome_h,
        ),
        z=base + 2,
        content=panel.title,
        style=title_style(),
    )
    close = SceneElement(
        id=f"{SHELL_ID_PREFIX}close-{panel.id}",
        kind="rect",
        bounds=RectMM(
            x_mm=bounds.x_mm + bounds.w_mm - target,
            y_mm=bounds.y_mm,
            w_mm=target,
            h_mm=target,
        ),
        z=base + 3,
        interactive=True,
        style=close_style(),
    )
    resize = SceneElement(
        id=f"{SHELL_ID_PREFIX}resize-{panel.id}",
        kind="rect",
        bounds=RectMM(
            x_mm=bounds.x_mm + bounds.w_mm - target,
            y_mm=bounds.y_mm + bounds.h_mm - target,
            w_mm=target,
            h_mm=target,
        ),
        z=base + 3,
        interactive=True,
        style=resize_style(),
    )
    return [body, chrome, title, close, resize, *_within(content, panel, bounds, base)]


def _within(
    content: tuple[SceneElement, ...],
    panel: Panel,
    bounds: RectMM,
    base: int,
) -> list[SceneElement]:
    """Content elements, clipped to the panel's body and stacked just above it.

    Clipped rather than refused: a provider that reports the time in a panel one millimetre too
    narrow should show a shorter clock, not nothing. An element entirely outside the body is
    dropped — there is nothing left of it to draw.

    A provider's z is relative to its own panel and is clamped to the panel's band, so no
    amount of z a provider asks for can draw its content over another panel.
    """
    ceiling = Z_STRIDE - 1
    kept: list[SceneElement] = []
    for element in content:
        clipped = _clip(element.bounds, bounds)
        if clipped is None:
            continue
        kept.append(
            element.model_copy(
                update={
                    "id": f"{SHELL_ID_PREFIX}content-{panel.id}-{element.id}",
                    "bounds": clipped,
                    "z": base + min(CONTENT_Z_OFFSET + max(element.z, 0), ceiling),
                }
            )
        )
    return kept


def _clip(inner: RectMM, outer: RectMM) -> RectMM | None:
    x = max(inner.x_mm, outer.x_mm)
    y = max(inner.y_mm, outer.y_mm)
    right = min(inner.x_mm + inner.w_mm, outer.x_mm + outer.w_mm)
    bottom = min(inner.y_mm + inner.h_mm, outer.y_mm + outer.h_mm)
    if right <= x or bottom <= y:
        return None
    return RectMM(x_mm=x, y_mm=y, w_mm=right - x, h_mm=bottom - y)


def _status_element(refused: list[PanelPlacement]) -> SceneElement:
    """One line saying which panels have nowhere to go, and why the first of them does not."""
    names = ", ".join(placement.panel_id for placement in refused)
    return SceneElement(
        id=STATUS_ID,
        kind="text",
        bounds=STATUS_BOUNDS_MM,
        z=STATUS_Z,
        content=f"No room for {names}. {refused[0].reason}",
        style=status_style(),
    )


__all__ = [
    "CHROME_MM",
    "CONTENT_Z_OFFSET",
    "SHELL_ID_PREFIX",
    "STATUS_BOUNDS_MM",
    "STATUS_ID",
    "Z_STRIDE",
    "PanelPlacement",
    "layout",
    "resolve_layout",
]
