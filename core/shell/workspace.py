"""Panel mutations: what the operator asked for, before the desk has an opinion.

Every method here returns a new `Workspace`, and the manager holds the current one — so a
mutation can be laid out, refused by Desk Sense and discarded without anything having changed.

The division of labour this module exists to keep: **intent here, feasibility in `layout.py`.**
`move` records the origin the operator asked for and does not ask whether the desk has room
there; `resolve_layout` is what asks. Mixing the two would make a "move" that quietly did
nothing, and would make both halves untestable without a desk state.

The one exception is size, and it is a clamp rather than a refusal: a resize drag toward zero
stops at `MIN_PANEL_MM`. Raising mid-drag would make the panel jump out from under the finger,
and the operator would have to guess how small is too small. A `Panel` below the minimum is
still impossible — `models.py` refuses to construct one — so nothing can persist an illegible
panel by another route.
"""

from __future__ import annotations

from collections.abc import Mapping

from core.shell.models import (
    MAX_PANELS,
    MIN_PANEL_MM,
    Panel,
    PanelId,
    PanelKind,
    Workspace,
)
from core.surface.scene import RectMM

#: Where a panel opens when nobody said. Not the desk origin: the origin is the corner, and a
#: panel there is half off the near edge of most desks. Layout may move it anyway — this is a
#: preference like any other, and `preferred_origin_mm` stays `None` so it reads as one.
DEFAULT_ORIGIN_MM = (100.0, 100.0)

#: What a panel opens at, in millimetres. Comfortably above `MIN_PANEL_MM` so the first thing
#: an operator sees is legible rather than at the limit.
DEFAULT_SIZE_MM = (160.0, 110.0)


class UnknownPanel(KeyError):
    """A mutation named a panel this workspace does not hold."""


class PanelLimitReached(RuntimeError):
    """The desk is already holding as many panels as it may."""


def next_z(workspace: Workspace) -> int:
    """One above the topmost panel, so `open` and `focus` never collide with an existing z."""
    return max((panel.z for panel in workspace.panels), default=0) + 1


class WorkspaceManager:
    """The current workspace, and the mutations the operator may ask for.

    Not a store: nothing here persists, broadcasts or lays out. `ShellController` owns that,
    and it is the only object in the shell that writes a scene.
    """

    def __init__(self, workspace: Workspace, *, max_panels: int = MAX_PANELS) -> None:
        self.workspace = workspace
        self.max_panels = max_panels

    # --- Opening and closing. --------------------------------------------------

    def open(
        self,
        kind: PanelKind,
        title: str,
        *,
        preferred_origin_mm: tuple[float, float] | None = None,
        size_mm: tuple[float, float] = DEFAULT_SIZE_MM,
        config: Mapping[str, str | int | float | bool] | None = None,
    ) -> tuple[Workspace, PanelId]:
        """A new panel on top, focused, and the id the operator can now name it by."""
        if len(self.workspace.panels) >= self.max_panels:
            raise PanelLimitReached(
                f"the desk is already holding {self.max_panels} panels; close one first"
            )
        panel_id = self._mint_id(kind)
        origin = preferred_origin_mm or DEFAULT_ORIGIN_MM
        panel = Panel(
            id=panel_id,
            kind=kind,
            title=title,
            bounds_mm=RectMM(x_mm=origin[0], y_mm=origin[1], w_mm=size_mm[0], h_mm=size_mm[1]),
            z=next_z(self.workspace),
            preferred_origin_mm=preferred_origin_mm,
            config=dict(config or {}),
        )
        opened = self.workspace
        return self._commit(
            opened.with_panels((*opened.panels, panel), focused=panel_id)
        ), panel_id

    def close(self, panel_id: PanelId) -> Workspace:
        """Remove a panel, and hand focus to whatever is now on top.

        Not to `None` while panels remain: "close that" followed by "make it bigger" has to
        mean something, and a shell that drops focus on every close makes every following
        phrase ambiguous.
        """
        self._require(panel_id)
        remaining = tuple(item for item in self.workspace.panels if item.id != panel_id)
        focused = self.workspace.focused
        if focused == panel_id or focused is None:
            focused = self._top_of(remaining)
        return self._commit(self.workspace.with_panels(remaining, focused=focused))

    # --- Visibility. -----------------------------------------------------------

    def hide(self, panel_id: PanelId) -> Workspace:
        self._require(panel_id)
        panels = tuple(
            item.model_copy(update={"visible": False}) if item.id == panel_id else item
            for item in self.workspace.panels
        )
        focused = self.workspace.focused
        if focused == panel_id:
            focused = self._top_of(panels)
        return self._commit(self.workspace.with_panels(panels, focused=focused))

    def show(self, panel_id: PanelId) -> Workspace:
        panel = self._require(panel_id)
        return self._commit(self.workspace.with_panel(panel.model_copy(update={"visible": True})))

    # --- Geometry. -------------------------------------------------------------

    def move(self, panel_id: PanelId, origin_mm: tuple[float, float]) -> Workspace:
        """Where the operator wants it. Whether the desk allows it is `resolve_layout`'s answer.

        Recorded as both the current bounds and the stated preference, so a later relocation
        for clutter can be undone by the desk clearing rather than by the operator asking again.
        """
        panel = self._require(panel_id)
        bounds = panel.bounds_mm.model_copy(update={"x_mm": origin_mm[0], "y_mm": origin_mm[1]})
        moved = panel.model_copy(update={"bounds_mm": bounds, "preferred_origin_mm": origin_mm})
        return self._commit(self.workspace.with_panel(moved))

    def resize(self, panel_id: PanelId, size_mm: tuple[float, float]) -> Workspace:
        """Clamped at `MIN_PANEL_MM`, never refused — see the module docstring."""
        panel = self._require(panel_id)
        bounds = panel.bounds_mm.model_copy(
            update={
                "w_mm": max(size_mm[0], MIN_PANEL_MM[0]),
                "h_mm": max(size_mm[1], MIN_PANEL_MM[1]),
            }
        )
        return self._commit(self.workspace.with_panel(panel.model_copy(update={"bounds_mm": bounds})))

    # --- Stacking and focus. ---------------------------------------------------

    def focus(self, panel_id: PanelId) -> Workspace:
        """Raise it to the top and focus it, showing it if it was hidden.

        "focus the notes" is a request to see them, so a hidden panel is shown rather than
        refused. `Workspace` would refuse the pair anyway — a focused hidden panel is not a
        state this shell can hold.
        """
        panel = self._require(panel_id)
        raised = panel.model_copy(update={"z": next_z(self.workspace), "visible": True})
        others = tuple(item for item in self.workspace.panels if item.id != panel_id)
        return self._commit(self.workspace.with_panels((*others, raised), focused=panel_id))

    def pin(self, panel_id: PanelId) -> Workspace:
        return self._set_pinned(panel_id, True)

    def unpin(self, panel_id: PanelId) -> Workspace:
        return self._set_pinned(panel_id, False)

    def reorder_after(self, panel_id: PanelId, other_id: PanelId) -> Workspace:
        """Put `panel_id` directly above `other_id`, keeping every z unique.

        The panels above `other_id` move up by one rather than the moved panel taking a
        fractional z: z is an `int` because the scene sorts by it, and a shell that ran out of
        room between two integers would start reordering by id.
        """
        self._require(panel_id)
        other = self._require(other_id)
        if panel_id == other_id:
            return self.workspace
        shifted = tuple(
            item.model_copy(update={"z": item.z + 1})
            if item.id != panel_id and item.z > other.z
            else item
            for item in self.workspace.panels
        )
        moved = tuple(
            item.model_copy(update={"z": other.z + 1}) if item.id == panel_id else item
            for item in shifted
        )
        return self._commit(self.workspace.with_panels(moved, focused=self.workspace.focused))

    # --- Internals. ------------------------------------------------------------

    def _set_pinned(self, panel_id: PanelId, pinned: bool) -> Workspace:
        panel = self._require(panel_id)
        return self._commit(self.workspace.with_panel(panel.model_copy(update={"pinned": pinned})))

    @staticmethod
    def _top_of(panels: tuple[Panel, ...]) -> PanelId | None:
        """The topmost *visible* panel's id, or `None` because nothing is showing."""
        visible = sorted((item for item in panels if item.visible), key=lambda item: item.z)
        return visible[-1].id if visible else None

    def _require(self, panel_id: PanelId) -> Panel:
        panel = self.workspace.panel(panel_id)
        if panel is None:
            raise UnknownPanel(f"no panel {panel_id!r} on this desk")
        return panel

    def _commit(self, workspace: Workspace) -> Workspace:
        self.workspace = workspace
        return workspace

    def _mint_id(self, kind: PanelKind) -> PanelId:
        """`note-1`, `note-2`, … — the lowest free suffix, so ids are stable across a restart.

        Deliberately not a UUID and deliberately not a counter on the manager: a saved
        workspace reloaded into a fresh manager has to keep minting ids that do not collide
        with the ones already in it, and the panels themselves are the only record of that.
        """
        taken = {panel.id for panel in self.workspace.panels}
        index = 1
        while f"{kind.value}-{index}" in taken:
            index += 1
        return f"{kind.value}-{index}"


__all__ = [
    "DEFAULT_ORIGIN_MM",
    "DEFAULT_SIZE_MM",
    "PanelLimitReached",
    "UnknownPanel",
    "WorkspaceManager",
    "next_z",
]
