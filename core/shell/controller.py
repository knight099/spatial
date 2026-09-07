"""Who holds the workspace, and when the desk is redrawn.

`layout` is a pure function of a workspace and a desk state; something has to hold those two
between calls, decide when they have changed enough to matter, ask the providers for content and
write the result. That is this. It is the only object in the shell that touches the scene store,
the only one that persists, and the only one that broadcasts.

Six decisions worth stating:

**The shell replaces its own elements and nothing else.** The scene is shared: the fast loop
writes `pointer` into it thirty times a second and guidance writes its own namespace. So this
diffs the `shell-` prefix against the store and calls `SceneStore.mutate`, exactly as
`core/guidance/controller.py` does. `set_scene` appears nowhere in this package.

**Nothing is broadcast unless something changed.** `mutate` returns no ops when the candidate
equals what is already there, and the broadcast is skipped on that. An idle desk sends nothing,
which is what keeps a per-cycle refresh off the projector's latency budget.

**A redraw is asked for, never performed, by a mutation.** `shell_changed` is the synchronous
`RedrawSink` a skill calls; it sets a flag. The perception loop's `refresh` is what lays out and
awaits the socket, so a spoken "move the notes" does not make the gateway wait for a projector.

**Time is an argument.** Providers are pure functions of a panel and `now_s`, and this passes the
loop's clock down rather than reading one, so a replayed cycle draws what the desk drew.

**A desk state we have not seen yet draws nothing.** Before the first observation there is no
`DeskSenseState`, and laying out against an assumed-empty desk is precisely how a panel lands on
a customer's part. The shell stays dark until Desk Sense has looked.

**Camera noise is not a change.** `refresh` re-lays out on a *material* change: a different
calibration, a different occupancy, or a legibility that moved by a whole `LEGIBILITY_STEP`. A
raw float comparison would re-place every panel on every frame, since a lit desk's legibility
never reads twice the same.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Protocol

from core.desk_sense.models import DeskSenseState
from core.events.models import Event, EventType
from core.projection.planar import PlanarUIElement
from core.shell.layout import (
    SHELL_ID_PREFIX,
    PanelPlacement,
    layout,
    resolve_layout,
)
from core.shell.models import Panel, PanelId, Workspace
from core.shell.paint import text_style
from core.shell.persistence import WorkspaceRepository
from core.shell.providers import (
    PanelContent,
    ProviderRegistry,
    UnknownPanelKind,
    content_area_mm,
    translate_content,
)
from core.shell.setups import SetupManager
from core.shell.workspace import UnknownPanel, WorkspaceManager
from core.surface.diff import AddOp, RemoveOp, SceneOp, UpdateOp
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.store import SceneStore
from core.surface.units import bounds_m_from_rect, point_m_to_mm

logger = logging.getLogger(__name__)

#: How much a region's legibility has to move before it counts as a change worth re-placing
#: panels for. A lit desk's measurement jitters in the third decimal; a shell that redrew on
#: that would spend the whole projector budget agreeing with itself.
LEGIBILITY_STEP = 0.05

#: What a touch on each part of a panel means. The action strings reach the interaction
#: controller's events and the dashboard, so they are the skill names the same gesture would
#: reach by voice — a touch and a phrase are two ways to ask for one thing.
BODY_ACTION = "shell.focus_panel"
CHROME_ACTION = "shell.move_panel"
CLOSE_ACTION = "shell.close_panel"
RESIZE_ACTION = "shell.resize_panel"


class SceneBroadcaster(Protocol):
    """Whoever pushes the scene to the connected projectors. `SurfaceHub` satisfies it."""

    async def broadcast(self) -> None: ...


def desk_signature(state: DeskSenseState) -> tuple[object, ...]:
    """What about the desk the shell would lay out differently for.

    Quantised deliberately — see the module docstring. A legibility change smaller than
    `LEGIBILITY_STEP` is not a change this acts on; the next one that crosses a step is.
    """
    return (
        state.desk_id,
        state.calibration_id,
        tuple(
            (region.id, region.occupancy.value, round(region.legibility / LEGIBILITY_STEP))
            for region in state.regions
        ),
    )


class ShellController:
    """The workspace, its content, and the one path from either to the projector."""

    def __init__(
        self,
        panels: WorkspaceManager,
        setups: SetupManager,
        providers: ProviderRegistry,
        store: SceneStore,
        hub: SceneBroadcaster | None = None,
        *,
        workspaces: WorkspaceRepository | None = None,
        min_legibility: float = 0.5,
    ) -> None:
        self.panels = panels
        self.setups = setups
        self._providers = providers
        self._store = store
        self._hub = hub
        self._workspaces = workspaces
        self._min_legibility = min_legibility
        self._desk_state: DeskSenseState | None = None
        self._signature: tuple[object, ...] | None = None
        self._content: dict[PanelId, PanelContent] = {}
        self._placements: tuple[PanelPlacement, ...] = ()
        # Dirty to begin with: a workspace loaded from disk has never been drawn.
        self._dirty = True
        self.draws = 0
        self.broadcasts = 0
        self.saves = 0

    # --- What a caller can read. ------------------------------------------------

    @property
    def workspace(self) -> Workspace:
        return self.panels.workspace

    @property
    def placements(self) -> tuple[PanelPlacement, ...]:
        return self._placements

    @property
    def content(self) -> Mapping[PanelId, PanelContent]:
        """The last render per panel, so a route can report what a panel is showing."""
        return dict(self._content)

    def shell_changed(self) -> None:
        """The `RedrawSink`: a mutation happened. Synchronous, and it draws nothing."""
        self._dirty = True

    # --- Drawing. --------------------------------------------------------------

    async def apply(
        self, mutation: Callable[[Workspace], Workspace], now_s: float
    ) -> tuple[PanelPlacement, ...]:
        """Mutate, lay out, render, diff, broadcast, persist — in that order.

        The mutation is a pure `Workspace -> Workspace`, which is what every `WorkspaceManager`
        method already is, so a caller that wants a mutation laid out immediately hands one here
        rather than mutating and hoping the next cycle notices.
        """
        self.panels.workspace = mutation(self.panels.workspace)
        self._dirty = True
        return await self.draw(now_s)

    async def refresh(self, desk_state: DeskSenseState, now_s: float) -> tuple[PanelPlacement, ...]:
        """Called once per perception cycle. Draws only when there is a reason to."""
        signature = desk_signature(desk_state)
        moved = signature != self._signature
        self._desk_state = desk_state
        self._signature = signature
        if not (self._dirty or moved or self._content_due(now_s)):
            return self._placements
        return await self.draw(now_s)

    async def draw(self, now_s: float) -> tuple[PanelPlacement, ...]:
        """Lay the workspace out on the desk as last observed, and write what changed."""
        if self._desk_state is None:
            # Nothing has looked at the desk yet. See the module docstring: an assumed-empty
            # desk is how a panel ends up over somebody's work.
            return self._placements
        pending_save = self._dirty
        self._dirty = False
        content, rendered = self._render_all(now_s)
        scene, placements = layout(
            self.workspace,
            self._desk_state,
            min_legibility=self._min_legibility,
            content=content,
        )
        self._content = rendered
        self._placements = placements
        self.draws += 1
        if self._commit(scene) and self._hub is not None:
            self.broadcasts += 1
            await self._hub.broadcast()
        if pending_save and self._workspaces is not None:
            self._workspaces.save(self.workspace)
            self.saves += 1
        return placements

    def _render_all(
        self, now_s: float
    ) -> tuple[dict[PanelId, tuple[SceneElement, ...]], dict[PanelId, PanelContent]]:
        """Provider content per placed panel, translated to where the panel actually landed.

        `resolve_layout` is asked first for the placements, and `layout` asks again with the
        content. Both calls are pure and deterministic over the same two arguments, so the
        second answer is the first — and content cannot be positioned before the position is
        known, which is the reason for the order.
        """
        placements = {
            placement.panel_id: placement
            for placement in resolve_layout(
                self.workspace, self._require_desk(), min_legibility=self._min_legibility
            )
        }
        content: dict[PanelId, tuple[SceneElement, ...]] = {}
        rendered: dict[PanelId, PanelContent] = {}
        for panel in self.workspace.visible_panels():
            placement = placements.get(panel.id)
            if placement is None or placement.bounds_mm is None:
                continue
            piece = self._render_one(panel, now_s)
            rendered[panel.id] = piece
            content[panel.id] = translate_content(piece, placement.bounds_mm)
        return content, rendered

    def _render_one(self, panel: Panel, now_s: float) -> PanelContent:
        try:
            return self._providers.render(panel, now_s)
        except UnknownPanelKind:
            # Said on the desk rather than swallowed: this desk was not given a provider for
            # that kind, and a panel drawn empty would read as a document with nothing in it.
            logger.warning("shell: no provider for a %s panel (%s)", panel.kind.value, panel.id)
            area = content_area_mm(panel)
            return PanelContent(
                elements=(
                    SceneElement(
                        id="unavailable",
                        kind="text",
                        bounds=RectMM(
                            x_mm=area.x_mm, y_mm=area.y_mm, w_mm=area.w_mm, h_mm=area.h_mm
                        ),
                        z=0,
                        content=f"This desk cannot draw a {panel.kind.value} panel.",
                        style=text_style("shell-unavailable"),
                    ),
                ),
                updated_at_s=now_s,
            )

    def _content_due(self, now_s: float) -> bool:
        """Whether any panel asked to be redrawn by now. A clock does; a note never does."""
        for piece in self._content.values():
            if piece.refresh_after_s is None:
                continue
            if now_s >= piece.updated_at_s + piece.refresh_after_s:
                return True
        return False

    def _commit(self, scene: Scene) -> bool:
        """Write only the `shell-` namespace. Returns whether anything changed."""
        showing = {
            element.id: element
            for element in self._store.scene.elements
            if element.id.startswith(SHELL_ID_PREFIX)
        }
        wanted = {element.id: element for element in scene.elements}
        ops: list[SceneOp] = [
            RemoveOp(id=element_id) for element_id in showing if element_id not in wanted
        ]
        for element_id, element in wanted.items():
            previous = showing.get(element_id)
            if previous is None:
                ops.append(AddOp(element=element))
            elif previous != element:
                ops.append(UpdateOp(element=element))
        return bool(self._store.mutate(*ops).ops)

    def _require_desk(self) -> DeskSenseState:
        state = self._desk_state
        if state is None:  # pragma: no cover - `draw` returns before reaching here
            raise RuntimeError("the shell has no desk observation to lay out against")
        return state

    # --- Touch. ----------------------------------------------------------------

    def ui_elements(self) -> list[PlanarUIElement]:
        """The chrome, as Stage 1's interaction controller wants it: desk metres and actions.

        Built from the placements the projector is actually showing, so a dwell can only land on
        a target the operator can see. Every one is at least `CHROME_MM` in its smallest
        dimension because `layout` sized it that way.
        """
        by_id = {panel.id: panel for panel in self.workspace.panels}
        elements: list[PlanarUIElement] = []
        for placement in self._placements:
            panel = by_id.get(placement.panel_id)
            if panel is None or placement.bounds_mm is None:
                continue
            for element in self._store.scene.elements:
                role = _role_of(element.id, placement.panel_id)
                action = _ACTIONS.get(role or "")
                if action is None:
                    continue
                elements.append(
                    PlanarUIElement(
                        id=element.id,
                        label=panel.title,
                        action=action,
                        bounds_m=bounds_m_from_rect(element.bounds),
                        draggable=action in (CHROME_ACTION, RESIZE_ACTION),
                    )
                )
        return elements

    def handle_interaction(self, event: Event) -> bool:
        """One pointer event into one workspace mutation. Returns whether anything changed.

        Synchronous and drawing nothing, for `RedrawSink`'s reason: the fast loop emits these,
        and a hand on the desk must never wait for a socket. It sets the same flag a skill sets.

        A touch reaches the mutations the `shell.*` skills reach — the same `WorkspaceManager`
        object the `ShellBroker` holds — rather than the gateway, because a fingertip carries no
        principal and so cannot present a token. Nothing here writes to the host: the panels are
        this desk's own state, and the file the workspace is saved to is written by `draw`.
        """
        target_id = event.payload.get("target_id")
        if not isinstance(target_id, str):
            return False
        parsed = _parse_target(target_id)
        if parsed is None:
            return False
        role, panel_id = parsed
        try:
            return self._act(event, role, panel_id)
        except UnknownPanel:
            # The panel went away between the frame that hit it and this one. Not an error: the
            # operator closed it, and a crash in the fast loop would be the real fault.
            return False

    def _act(self, event: Event, role: str, panel_id: PanelId) -> bool:
        position = _point(event.payload.get("desk_position_m"))
        if event.type == EventType.pointer_click:
            if role == "close":
                self.panels.close(panel_id)
                self.shell_changed()
                return True
            if role in ("panel", "chrome", "title"):
                self.panels.focus(panel_id)
                self.shell_changed()
                return True
            return False
        if event.type == EventType.pointer_drag and position is not None:
            if role == "chrome":
                offset = _point(event.payload.get("drag_offset_m")) or (0.0, 0.0)
                origin_m = (position[0] - offset[0], position[1] - offset[1])
                self.panels.move(panel_id, point_m_to_mm(origin_m))
                self.shell_changed()
                return True
            if role == "resize":
                panel = self.panels.workspace.panel(panel_id)
                if panel is None:
                    raise UnknownPanel(panel_id)
                corner = point_m_to_mm(position)
                self.panels.resize(
                    panel_id,
                    (
                        corner[0] - panel.bounds_mm.x_mm,
                        corner[1] - panel.bounds_mm.y_mm,
                    ),
                )
                self.shell_changed()
                return True
        return False


#: Which roles a touch means something for, and what it means. A title bar drag moves the panel
#: it titles; the body is not draggable, because a drag from the middle of a note is how an
#: operator points at a line in it.
_ACTIONS: Mapping[str, str] = {
    "panel": BODY_ACTION,
    "chrome": CHROME_ACTION,
    "close": CLOSE_ACTION,
    "resize": RESIZE_ACTION,
}


def _role_of(element_id: str, panel_id: PanelId) -> str | None:
    parsed = _parse_target(element_id)
    if parsed is None or parsed[1] != panel_id:
        return None
    return parsed[0]


def _parse_target(element_id: str) -> tuple[str, PanelId] | None:
    """`shell-close-note-1` → `("close", "note-1")`. Anything else is not ours."""
    if not element_id.startswith(SHELL_ID_PREFIX):
        return None
    remainder = element_id[len(SHELL_ID_PREFIX) :]
    role, separator, panel_id = remainder.partition("-")
    if not separator or not panel_id:
        return None
    return role, panel_id


def _point(raw: object) -> tuple[float, float] | None:
    if not isinstance(raw, Mapping):
        return None
    x = raw.get("x")
    y = raw.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    return float(x), float(y)


__all__ = [
    "BODY_ACTION",
    "CHROME_ACTION",
    "CLOSE_ACTION",
    "LEGIBILITY_STEP",
    "RESIZE_ACTION",
    "SceneBroadcaster",
    "ShellController",
    "desk_signature",
]
