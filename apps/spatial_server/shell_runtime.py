"""The desk shell inside the server: what holds the workspace, and what the loop calls.

One `ServerContext` field, `shell`, following `do`, `listen`, `guidance`, `verify` and
`advisor`. A field rather than a `cached_property` for the reason those five are: `context.py`
is at its size limit, and the composition belongs where the decisions are.

Four seams are deliberately explicit:

- **`core.shell` is imported inside the functions that need it, never at module scope.** The
  industrial manifest excludes the package and `scripts/build_edition.py` does not copy it,
  while this module ships in every edition because `routes/__init__.py` imports the route that
  reads it. A module-scope import would fail that build. Deferring it inside the branch
  `shell_enabled` guards makes this the fail-closed seam the build lists: an industrial station
  that turned the shell on gets an `ImportError` at start-up rather than a desk that half works.

- **The skills and the broker are handed to the gateway, not imported by it.**
  `do_runtime.py` ships in the industrial artefact too, so it names no feature package;
  `ShellSkills` satisfies its `SkillGroup` Protocol structurally, and the import of
  `core.shell.skills` happens here, behind the same setting.

- **The desk state is passed in, not fetched.** Reading `context.desk_sense` opens the camera
  to learn its resolution. A desk with the shell off must not be made to, and a desk with the
  shell on already has the state: `observe_desk` produced it a few lines earlier in
  `perception_cycle`. It is kept on the runtime so a status panel can report the accuracy
  without going and looking either.

- **Nothing here draws.** `refresh_shell` asks the controller, which decides whether anything
  changed; `handle_shell_interaction` sets a flag and returns. The controller is the one object
  that writes a scene, and `core/shell/controller.py` says why.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and the industrial build has no shell
    from apps.spatial_server.context import ServerContext
    from core.desk_sense.models import DeskSenseState
    from core.do.registry import SkillRegistry
    from core.events.models import Event
    from core.projection.planar import PlanarUIElement
    from core.shell.controller import ShellController
    from core.shell.providers import DeskStatus
    from core.shell.skills import ShellBroker

#: The one workspace a desk has, and the name of the file it is saved to. A station has one
#: operator standing at it — see `ShellBroker`, which mints nothing per session for the same
#: reason — so there is no id to choose and none to configure.
WORKSPACE_ID = "desk"
WORKSPACE_NAME = "Desk"


class DeskStatusReader:
    """`StatusSource`: what a status panel may know, from what the server already holds.

    Reads three things and reaches for nothing: whether there is a planar calibration, the p95
    of the desk state the perception loop last handed us, and the licence's safe-mode reason
    *if the gateway has already been built*. An unbuilt gateway reports no safe mode rather
    than building one to ask — a status panel must not be the thing that commissions a desk.
    """

    def __init__(self, context: ServerContext) -> None:
        self._context = context

    def desk_status(self) -> DeskStatus:
        from core.shell.providers import DeskStatus

        state = self._context.shell.desk_state
        licence = self._context.do.licence
        safe_mode = None if licence is None else licence.safe_mode
        return DeskStatus(
            calibration=(
                "absent" if self._context.latest_planar_calibration is None else "present"
            ),
            accuracy_mm=None if state is None else state.accuracy.p95_mm,
            safe_mode_reason=None if safe_mode is None else safe_mode.reason,
        )


class ShellSkills:
    """The shell's broker and its skills, in the shape `do_runtime.SkillGroup` asks for."""

    def __init__(self, broker: ShellBroker) -> None:
        self._broker = broker

    @property
    def broker(self) -> ShellBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.shell import skills as shell_skills

        shell_skills.register(registry)


@dataclass
class ShellRuntime:
    """Where the server keeps the panels on the desk.

    `desk_state` is the last observation the perception loop handed over, held so that a status
    panel and a redraw both read the same desk. `None` before the first observation, which is
    what keeps the shell dark until Desk Sense has looked.
    """

    controller: ShellController | None = None
    group: ShellSkills | None = None
    desk_state: DeskSenseState | None = None
    built: bool = False

    def ensure(self, context: ServerContext) -> ShellController | None:
        """Build the shell once, or answer `None` because this desk has none."""
        if self.built:
            return self.controller
        self.built = True
        if not settings.shell_enabled:
            return None
        self.controller, self.group = _build(context)
        return self.controller


def _build(context: ServerContext) -> tuple[ShellController, ShellSkills]:
    """Every shell object, in one place, so the broker and the controller share the workspace.

    They must: the skills mutate through `WorkspaceManager` and the controller lays that same
    object out. Two managers would be two answers to what is on the desk, and the one with the
    projector attached would win.
    """
    from core.shell.controller import ShellController
    from core.shell.models import Workspace
    from core.shell.persistence import SetupRepository, WorkspaceRepository
    from core.shell.providers import default_providers
    from core.shell.setups import SetupManager
    from core.shell.skills import ShellBroker
    from core.shell.workspace import WorkspaceManager

    root = settings.shell_workspace_root
    workspaces = WorkspaceRepository(root)
    stored = workspaces.load_optional(WORKSPACE_ID)
    panels = WorkspaceManager(
        stored if stored is not None else Workspace(id=WORKSPACE_ID, name=WORKSPACE_NAME),
        max_panels=settings.shell_max_panels,
    )
    setups = SetupManager(SetupRepository(root), max_panels=settings.shell_max_panels)
    controller = ShellController(
        panels,
        setups,
        # No `reference` provider: a file handle is minted per session by `FileBroker`, and this
        # object outlives every session. A reference panel therefore says it cannot be drawn,
        # which is the honest answer rather than an empty document.
        default_providers(status=DeskStatusReader(context)),
        context.scene_store,
        context.surface_hub,
        workspaces=workspaces,
        min_legibility=settings.shell_min_legibility,
    )
    return controller, ShellSkills(ShellBroker(panels, setups, controller))


def shell_group(context: ServerContext) -> ShellSkills | None:
    """The broker and skills the gateway should register, or `None` on a desk with no shell."""
    context.shell.ensure(context)
    return context.shell.group


def shell_ui_elements(context: ServerContext) -> list[PlanarUIElement]:
    """The chrome the interaction controller should hit-test, or nothing.

    Built from what the projector is showing, so a dwell can only land on a target the operator
    can see — `ShellController.ui_elements` is where that is enforced.
    """
    controller = context.shell.controller
    return [] if controller is None else controller.ui_elements()


def handle_shell_interaction(context: ServerContext, event: Event) -> bool:
    """One pointer event into one panel mutation. Returns whether anything changed.

    Synchronous, and it draws nothing: the redraw is `refresh_shell` on the next cycle. A hand
    on the desk must never wait for a socket.
    """
    controller = context.shell.controller
    return False if controller is None else controller.handle_interaction(event)


async def refresh_shell(context: ServerContext, *, observed: bool) -> bool:
    """One shell redraw. Returns whether anything was laid out.

    `observed` is what `observe_desk` just returned, passed for `refresh_guidance`'s reason.
    Cheap on a desk with the shell off by construction: `ensure` answers `None` after one
    comparison and nothing else here runs.
    """
    controller = context.shell.ensure(context)
    if controller is None:
        return False
    if observed:
        context.shell.desk_state = context.desk_sense.state
    state = context.shell.desk_state
    if state is None:
        # Nothing has looked at the desk yet. Laying panels out against an assumed-empty desk
        # is how one lands on somebody's work; see `core/shell/controller.py`.
        return False
    await controller.refresh(state, _now_s())
    return True


def _now_s() -> float:
    """The wall clock, because a clock panel shows the time of day.

    `core.do.gateway.monotonic_s` is the clock everything that measures a duration uses, and a
    process uptime cannot be formatted as `09:00:02`. Nothing here compares the two.
    """
    return time.time()


__all__ = [
    "WORKSPACE_ID",
    "DeskStatusReader",
    "ShellRuntime",
    "ShellSkills",
    "handle_shell_interaction",
    "refresh_shell",
    "shell_group",
    "shell_ui_elements",
]
