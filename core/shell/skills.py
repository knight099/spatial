"""The `shell.*` skill group: how anything reaches a panel.

There are no `POST /api/shell/*` routes that act. Opening, moving, resizing, closing, pinning
and recalling all change what the desk is showing, and nothing changes the host except through
`DoGateway` — so each is a skill, with one authorisation path and one audit line. Touch and
voice both arrive here: the interaction controller builds a `SkillRequest` exactly as the
fast-path router does, so there is one call site to read when a panel moves and nobody knows why.

Two new capabilities, and the reason there are two: `shell.layout` is what an operator's hands
do all day (open, close, move, resize, focus, pin), while `shell.setup` replaces or destroys an
arrangement somebody built. Both are mapped to `core.shell.skills` in
`core.editions.licence.CAPABILITY_MODULES`, so on the industrial edition — where the manifest
excludes `core.shell` and the build does not copy it — no licence and no role can grant either.
The boundary is absence, not a runtime flag.

The tiers are the design:

- **The six layout mutations are `reversible`**, and none of them asks for a confirmation. A
  shell that asks permission to nudge a note is not a shell; the undo journal is what makes that
  safe, and every one of them declares a reverser the registry checks for.
- **`shell.close_panel` reverses to a reopen, and refuses to claim more than that.** A panel
  carrying `config` — a note's dictated text — has no honest reversal, because a `Reversal`
  holds scalars and a reopened note would be an empty one wearing the same title. So the
  reverser returns `None` for that case, exactly as `surface.move_panel`'s does when it has no
  prior position, and the result says so in words the operator reads before undoing.
- **`shell.recall_setup` is `consequential`**, which is the one tier assignment here that
  departs from the plan. Recall closes every unpinned panel, and there is no reversal that
  brings a dictated note back — `guidance.load` is `consequential` for the same reason, and a
  `reversible` skill whose reverser does not reverse is worse than a prompt.
- **`shell.save_setup` and `shell.delete_setup` are `consequential`** because overwriting or
  deleting a layout somebody arranged is a small, quiet data loss.
- **`shell.list_panels` and `shell.list_setups` are `info`**: they read.

The broker is here rather than in `core/do/brokers/` for the reason `GuidanceBroker` is: it
hands over `core.shell` types, and `core/do/` importing `core/shell/` to hold them would point
the dependency the wrong way — and would put the shell into the industrial build. `ResourceBroker`
is a Protocol, so this satisfies it structurally without either package importing the other.
"""

from __future__ import annotations

from typing import Protocol

from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal
from core.shell.models import Panel, PanelId, PanelKind, Workspace
from core.shell.persistence import BadSetupName
from core.shell.setups import SetupExists, SetupManager, SetupTooLarge, UnknownSetup
from core.shell.workspace import PanelLimitReached, UnknownPanel, WorkspaceManager

BROKER_NAME = "shell"

OPEN_SKILL = "shell.open_panel"
CLOSE_SKILL = "shell.close_panel"
MOVE_SKILL = "shell.move_panel"
RESIZE_SKILL = "shell.resize_panel"
FOCUS_SKILL = "shell.focus_panel"
PIN_SKILL = "shell.pin_panel"
LIST_PANELS_SKILL = "shell.list_panels"
RECALL_SKILL = "shell.recall_setup"
SAVE_SETUP_SKILL = "shell.save_setup"
DELETE_SETUP_SKILL = "shell.delete_setup"
LIST_SETUPS_SKILL = "shell.list_setups"

#: The one value of `panel_id` that is not an id. A spoken "close that" carries a literal
#: scalar rather than an absent argument — every argument in a schema is required — and this is
#: the literal it carries. Panel ids are minted as `kind-N`, so nothing can collide with it.
FOCUSED = "focused"

NO_BROKER = "This desk has no shell, so there are no panels to arrange."
NO_TARGET = "Nothing is focused, so there is no panel that 'that' could mean."
BAD_KIND = "A panel is one of " + ", ".join(sorted(kind.value for kind in PanelKind)) + "."


class RedrawSink(Protocol):
    """Whoever draws the workspace. Told that it changed, never how.

    Synchronous, for the reason `ProcedureSink.install` is: the mutation is synchronous and the
    perception loop is what re-lays out and broadcasts. A skill that could await the projector
    would make the fast path wait for a socket.
    """

    def shell_changed(self) -> None: ...


class ShellBroker:
    """What a shell skill may reach: this desk's panels and its saved setups.

    Nothing is minted per session, and `forget` does nothing, because a desk has one workspace
    in front of whoever is standing at it. A panel id is not a handle: it names something the
    operator can see and point at, and it grants nothing on its own — reaching it still needs
    `Capability.shell_layout` through the gateway.
    """

    def __init__(
        self,
        panels: WorkspaceManager,
        setups: SetupManager,
        redraw: RedrawSink | None = None,
    ) -> None:
        self._panels = panels
        self._setups = setups
        self._redraw = redraw

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.shell_layout})

    def forget(self, session_id: str) -> None:
        """One desk, one workspace: nothing was minted for the session that just ended."""

    @property
    def panels(self) -> WorkspaceManager:
        return self._panels

    @property
    def setups(self) -> SetupManager:
        return self._setups

    @property
    def workspace(self) -> Workspace:
        return self._panels.workspace

    def install(self, workspace: Workspace) -> None:
        """Replace the workspace wholesale — what a recall does — and ask for a redraw."""
        self._panels.workspace = workspace
        self.changed()

    def changed(self) -> None:
        if self._redraw is not None:
            self._redraw.shell_changed()


def _broker(context: SkillContext) -> ShellBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, ShellBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an operator can
        # read, and a TypeError would surface as a crash.
        raise LookupError(NO_BROKER)  # noqa: TRY004
    return broker


def resolve_panel(workspace: Workspace, named: str) -> Panel | None:
    """The panel `named` refers to: an exact id, `"focused"`, or a kind — in that order.

    A kind resolves to the topmost *visible* panel of that kind, so "focus the notes" means the
    notes the operator can see rather than one buried under three others. The order matters: an
    exact id is checked first so a saved workspace always resolves the way it reads.
    """
    exact = workspace.panel(named)
    if exact is not None:
        return exact
    if named == FOCUSED:
        return workspace.panel(workspace.focused) if workspace.focused is not None else None
    of_kind = [panel for panel in workspace.visible_panels() if panel.kind.value == named]
    return of_kind[-1] if of_kind else None


def _target(context: SkillContext, request: SkillRequest) -> tuple[ShellBroker, Panel] | str:
    """The broker and the panel, or the sentence to refuse with."""
    broker = _broker(context)
    named = str(request.arguments["panel_id"])
    panel = resolve_panel(broker.workspace, named)
    if panel is None:
        return NO_TARGET if named == FOCUSED else f"There is no panel called {named!r} open."
    return (broker, panel)


def _placement(panel: Panel) -> dict[str, object]:
    return {
        "panel_id": panel.id,
        "kind": panel.kind.value,
        "title": panel.title,
        "x_mm": panel.bounds_mm.x_mm,
        "y_mm": panel.bounds_mm.y_mm,
        "w_mm": panel.bounds_mm.w_mm,
        "h_mm": panel.bounds_mm.h_mm,
        "pinned": panel.pinned,
    }


# --- Layout. -----------------------------------------------------------------------


def open_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Open a panel of a kind, stating no preferred origin — see `DEFAULT_ORIGIN_MM`."""
    broker = _broker(context)
    raw = str(request.arguments["kind"])
    if raw not in {kind.value for kind in PanelKind}:
        return SkillResult(ok=False, summary=BAD_KIND)
    title = str(request.arguments["title"]).strip()
    if not title:
        return SkillResult(ok=False, summary="A panel needs a title to be named by.")
    try:
        _, panel_id = broker.panels.open(PanelKind(raw), title)
    except PanelLimitReached as error:
        return SkillResult(ok=False, summary=f"I could not open that: {error}")
    broker.changed()
    panel = broker.workspace.panel(panel_id)
    if panel is None:  # Unreachable: `open` just minted it. Cheap to keep honest.
        return SkillResult(ok=False, summary="That panel did not open.")
    return SkillResult(ok=True, summary=f"Opened {title}.", data=_placement(panel))


def close_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    found = _target(context, request)
    if isinstance(found, str):
        return SkillResult(ok=False, summary=found)
    broker, panel = found
    try:
        broker.panels.close(panel.id)
    except UnknownPanel as error:  # Unreachable via `_target`; the manager is the authority.
        return SkillResult(ok=False, summary=str(error))
    broker.changed()
    held = dict(panel.config)
    summary = f"Closed {panel.title}."
    if held:
        summary += " Undo will not bring back what was written in it."
    return SkillResult(
        ok=True,
        summary=summary,
        data={**_placement(panel), "restorable": not held},
    )


def move_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Where the operator wants it. Whether the desk has room is `resolve_layout`'s answer."""
    found = _target(context, request)
    if isinstance(found, str):
        return SkillResult(ok=False, summary=found)
    broker, panel = found
    before = panel.origin_mm
    broker.panels.move(
        panel.id, (float(request.arguments["x_mm"]), float(request.arguments["y_mm"]))
    )
    broker.changed()
    return SkillResult(
        ok=True,
        summary=f"Moved {panel.title}.",
        # The prior origin travels in the result so the reverser needs no state of its own.
        data={"panel_id": panel.id, "previous_x_mm": before[0], "previous_y_mm": before[1]},
    )


def resize_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    found = _target(context, request)
    if isinstance(found, str):
        return SkillResult(ok=False, summary=found)
    broker, panel = found
    before = panel.size_mm
    broker.panels.resize(
        panel.id, (float(request.arguments["w_mm"]), float(request.arguments["h_mm"]))
    )
    broker.changed()
    resized = broker.workspace.panel(panel.id)
    after = resized.size_mm if resized is not None else before
    return SkillResult(
        ok=True,
        summary=f"{panel.title} is now {after[0]:.0f} x {after[1]:.0f} mm.",
        data={
            "panel_id": panel.id,
            "w_mm": after[0],
            "h_mm": after[1],
            "previous_w_mm": before[0],
            "previous_h_mm": before[1],
        },
    )


def focus_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    found = _target(context, request)
    if isinstance(found, str):
        return SkillResult(ok=False, summary=found)
    broker, panel = found
    before = broker.workspace.focused
    broker.panels.focus(panel.id)
    broker.changed()
    return SkillResult(
        ok=True,
        summary=f"{panel.title} is on top.",
        data={"panel_id": panel.id, "previous_focused": before or ""},
    )


def pin_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Pin or unpin. A pinned panel is never relocated for clutter — it is hidden with a reason."""
    found = _target(context, request)
    if isinstance(found, str):
        return SkillResult(ok=False, summary=found)
    broker, panel = found
    wanted = bool(request.arguments["pinned"])
    before = panel.pinned
    if wanted:
        broker.panels.pin(panel.id)
    else:
        broker.panels.unpin(panel.id)
    broker.changed()
    verb = "Pinned" if wanted else "Unpinned"
    return SkillResult(
        ok=True,
        summary=f"{verb} {panel.title}.",
        data={"panel_id": panel.id, "pinned": wanted, "previously_pinned": before},
    )


def list_panels(context: SkillContext, request: SkillRequest) -> SkillResult:
    workspace = _broker(context).workspace
    panels = workspace.visible_panels()
    return SkillResult(
        ok=True,
        summary=(
            "Nothing is open."
            if not panels
            else f"{len(panels)} open: " + ", ".join(panel.title for panel in panels) + "."
        ),
        data={
            "focused": workspace.focused or "",
            "panels": [_placement(panel) for panel in panels],
        },
    )


# --- Setups. -----------------------------------------------------------------------


def recall_setup(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Close everything unpinned and open the setup's panels, as preferences."""
    broker = _broker(context)
    name = str(request.arguments["name"])
    try:
        workspace = broker.setups.recall(name, broker.workspace)
    except (UnknownSetup, SetupTooLarge, BadSetupName) as error:
        return SkillResult(ok=False, summary=f"I could not recall that: {error}")
    broker.install(workspace)
    opened = workspace.visible_panels()
    return SkillResult(
        ok=True,
        summary=f"Recalled {name}: " + ", ".join(panel.title for panel in opened) + ".",
        data={"panel_count": len(opened), "panels": [panel.id for panel in opened]},
    )


def save_setup(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    name = str(request.arguments["name"])
    try:
        setup = broker.setups.save(
            broker.workspace, name, context.now_s, replace=bool(request.arguments["replace"])
        )
    except (SetupExists, BadSetupName) as error:
        return SkillResult(ok=False, summary=f"I did not save that: {error}")
    return SkillResult(
        ok=True,
        summary=f"Saved {setup.name} with {len(setup.panels)} panel(s).",
        data={"setup_id": setup.id, "name": setup.name, "panel_count": len(setup.panels)},
    )


def delete_setup(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    name = str(request.arguments["name"])
    try:
        broker.setups.delete(name)
    except (UnknownSetup, BadSetupName) as error:
        return SkillResult(ok=False, summary=f"I did not delete that: {error}")
    return SkillResult(ok=True, summary=f"Deleted the {name} setup.", data={"name": name})


def list_setups(context: SkillContext, request: SkillRequest) -> SkillResult:
    setups = _broker(context).setups.list()
    return SkillResult(
        ok=True,
        summary=(
            "No setups are saved."
            if not setups
            else "Saved: " + ", ".join(setup.name for setup in setups) + "."
        ),
        data={"setups": [{"id": setup.id, "name": setup.name} for setup in setups]},
    )


# --- Reversals. ------------------------------------------------------------------


def _panel_argument(result: SkillResult) -> PanelId | None:
    panel_id = result.data.get("panel_id")
    return panel_id if isinstance(panel_id, str) and panel_id else None


def _reverse_open(request: SkillRequest, result: SkillResult) -> Reversal | None:
    panel_id = _panel_argument(result)
    if panel_id is None:
        return None
    return Reversal(
        skill=CLOSE_SKILL, arguments={"panel_id": panel_id}, label="close that panel again"
    )


def _reverse_close(request: SkillRequest, result: SkillResult) -> Reversal | None:
    """Reopen it — unless it held content, in which case there is no honest reversal.

    A `Reversal` carries scalars, and a reopened note would be an empty one wearing the right
    title. Recording nothing is better than recording something that looks like a restore.
    """
    kind = result.data.get("kind")
    title = result.data.get("title")
    if result.data.get("restorable") is not True:
        return None
    if not isinstance(kind, str) or not isinstance(title, str):
        return None
    return Reversal(
        skill=OPEN_SKILL, arguments={"kind": kind, "title": title}, label="open that panel again"
    )


def _reverse_move(request: SkillRequest, result: SkillResult) -> Reversal | None:
    panel_id = _panel_argument(result)
    previous_x = result.data.get("previous_x_mm")
    previous_y = result.data.get("previous_y_mm")
    if panel_id is None or not isinstance(previous_x, float) or not isinstance(previous_y, float):
        # No prior position means no honest reversal: better than a move to a guessed place.
        return None
    return Reversal(
        skill=MOVE_SKILL,
        arguments={"panel_id": panel_id, "x_mm": previous_x, "y_mm": previous_y},
        label="put that panel back",
    )


def _reverse_resize(request: SkillRequest, result: SkillResult) -> Reversal | None:
    panel_id = _panel_argument(result)
    previous_w = result.data.get("previous_w_mm")
    previous_h = result.data.get("previous_h_mm")
    if panel_id is None or not isinstance(previous_w, float) or not isinstance(previous_h, float):
        return None
    return Reversal(
        skill=RESIZE_SKILL,
        arguments={"panel_id": panel_id, "w_mm": previous_w, "h_mm": previous_h},
        label="put that panel back to the size it was",
    )


def _reverse_focus(request: SkillRequest, result: SkillResult) -> Reversal | None:
    previous = result.data.get("previous_focused")
    if not isinstance(previous, str) or not previous:
        # Nothing was focused before, and "focus nothing" is not a thing to ask for.
        return None
    return Reversal(
        skill=FOCUS_SKILL,
        arguments={"panel_id": previous},
        label="put the other panel back on top",
    )


def _reverse_pin(request: SkillRequest, result: SkillResult) -> Reversal | None:
    panel_id = _panel_argument(result)
    previously = result.data.get("previously_pinned")
    if panel_id is None or not isinstance(previously, bool):
        return None
    return Reversal(
        skill=PIN_SKILL,
        arguments={"panel_id": panel_id, "pinned": previously},
        label="pin that panel again" if previously else "unpin that panel again",
    )


def register(registry: SkillRegistry) -> None:
    """Register the eleven shell skills. Called at the edge, never from `core/do/skills/`.

    `register_builtin_skills` deliberately does not know about these: importing `core.shell`
    there would put the shell into every edition, which is the one thing the manifest exists to
    prevent.
    """
    layout = frozenset({Capability.shell_layout})
    setups = frozenset({Capability.shell_setup})
    registry.register(
        SkillSpec(
            name=OPEN_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"kind": str, "title": str},
            handler=open_panel,
            description="Open a panel on the desk.",
            reverser=_reverse_open,
        )
    )
    registry.register(
        SkillSpec(
            name=CLOSE_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"panel_id": str},
            handler=close_panel,
            description="Close a panel.",
            reverser=_reverse_close,
        )
    )
    registry.register(
        SkillSpec(
            name=MOVE_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"panel_id": str, "x_mm": float, "y_mm": float},
            handler=move_panel,
            description="Ask for a panel to be somewhere else on the desk.",
            reverser=_reverse_move,
        )
    )
    registry.register(
        SkillSpec(
            name=RESIZE_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"panel_id": str, "w_mm": float, "h_mm": float},
            handler=resize_panel,
            description="Resize a panel, no smaller than legible.",
            reverser=_reverse_resize,
        )
    )
    registry.register(
        SkillSpec(
            name=FOCUS_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"panel_id": str},
            handler=focus_panel,
            description="Bring a panel to the top and focus it.",
            reverser=_reverse_focus,
        )
    )
    registry.register(
        SkillSpec(
            name=PIN_SKILL,
            tier=RiskTier.reversible,
            capabilities=layout,
            argument_schema={"panel_id": str, "pinned": bool},
            handler=pin_panel,
            description="Pin a panel where it is, or unpin it.",
            reverser=_reverse_pin,
        )
    )
    registry.register(
        SkillSpec(
            name=LIST_PANELS_SKILL,
            tier=RiskTier.info,
            capabilities=layout,
            argument_schema={},
            handler=list_panels,
            description="Say what is open on the desk.",
        )
    )
    registry.register(
        SkillSpec(
            name=RECALL_SKILL,
            tier=RiskTier.consequential,
            capabilities=setups,
            argument_schema={"name": str},
            handler=recall_setup,
            description="Recall a saved setup, closing everything that is not pinned.",
        )
    )
    registry.register(
        SkillSpec(
            name=SAVE_SETUP_SKILL,
            tier=RiskTier.consequential,
            capabilities=setups,
            argument_schema={"name": str, "replace": bool},
            handler=save_setup,
            description="Save what is open under a name.",
        )
    )
    registry.register(
        SkillSpec(
            name=DELETE_SETUP_SKILL,
            tier=RiskTier.consequential,
            capabilities=setups,
            argument_schema={"name": str},
            handler=delete_setup,
            description="Delete a saved setup.",
        )
    )
    registry.register(
        SkillSpec(
            name=LIST_SETUPS_SKILL,
            tier=RiskTier.info,
            capabilities=setups,
            argument_schema={},
            handler=list_setups,
            description="Say which setups are saved.",
        )
    )


SHELL_SKILLS: tuple[str, ...] = (
    CLOSE_SKILL,
    DELETE_SETUP_SKILL,
    FOCUS_SKILL,
    LIST_PANELS_SKILL,
    LIST_SETUPS_SKILL,
    MOVE_SKILL,
    OPEN_SKILL,
    PIN_SKILL,
    RECALL_SKILL,
    RESIZE_SKILL,
    SAVE_SETUP_SKILL,
)


__all__ = [
    "BROKER_NAME",
    "FOCUSED",
    "SHELL_SKILLS",
    "RedrawSink",
    "ShellBroker",
    "register",
    "resolve_panel",
]
