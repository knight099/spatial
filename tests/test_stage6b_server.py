"""Stage 6B Task 7, the server half: the runtime, the two reads, and the seam that ships.

Three properties are load-bearing here, and each is asserted from both sides:

- **A desk that was not given a shell has none.** `shell_enabled` is off by default, and with it
  off `refresh_shell` returns before it builds anything, the routes say `enabled: false`, and no
  `shell.*` skill is registered — so every one of them is refused by name at the gateway.
- **`core.shell` is imported by nothing under `apps/` at import time.** The industrial artefact
  does not contain the package and `routes/__init__.py` imports the route module regardless, so
  a module-scope import would fail that build. Read with `ast`, and paired with the positive
  that the deferred imports really are there.
- **A workspace survives a restart.** The controller persists on mutation; this asserts a second
  runtime reads back what the first one wrote, because a shell that forgot the panels on every
  restart would look identical to one that never saved.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import SkillGroup, build_gateway
from apps.spatial_server.routes.shell import shell_setups, shell_workspace
from apps.spatial_server.shell_runtime import (
    WORKSPACE_ID,
    DeskStatusReader,
    ShellRuntime,
    ShellSkills,
    handle_shell_interaction,
    refresh_shell,
    shell_group,
    shell_ui_elements,
)
from core.config import settings
from core.do.registry import SkillRegistry
from core.events.models import Event, EventType
from core.shell import skills as shell_skills
from core.shell.layout import SHELL_ID_PREFIX
from core.shell.models import PanelKind
from tests.test_stage6b_controller import NOW, desk

REPO = Path(__file__).resolve().parent.parent

#: Every module under `apps/` that is allowed to name `core.shell` at all, and only inside a
#: function. The route module names it nowhere; it reads what the runtime already built.
SHELL_AWARE = ("apps/spatial_server/shell_runtime.py",)


def shell_desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ServerContext:
    """A context whose desk has a shell, with its workspace written under `tmp_path`."""
    monkeypatch.setattr(settings, "shell_enabled", True)
    monkeypatch.setattr(settings, "shell_workspace_root", tmp_path / "shell")
    context = ServerContext.create()
    context.shell.desk_state = desk()
    return context


def shell_ids(context: ServerContext) -> list[str]:
    return [
        element.id
        for element in context.scene_store.scene.elements
        if element.id.startswith(SHELL_ID_PREFIX)
    ]


# --- A desk with no shell. ------------------------------------------------------


async def test_a_desk_that_was_not_given_a_shell_has_none() -> None:
    """Off by default, and off means nothing is built, drawn, hit-tested or registered."""
    assert settings.shell_enabled is False
    context = ServerContext.create()

    assert await refresh_shell(context, observed=False) is False
    assert context.shell.controller is None
    assert context.shell.built is True
    assert shell_group(context) is None
    assert shell_ui_elements(context) == []
    assert (
        handle_shell_interaction(
            context, Event(type=EventType.pointer_click, payload={"target_id": "shell-close-p1"})
        )
        is False
    )
    assert shell_ids(context) == []
    assert await shell_workspace(context) == {"enabled": False, "panels": [], "placements": []}
    assert await shell_setups(context) == {"enabled": False, "setups": []}


async def test_no_shell_skill_is_registered_on_a_desk_with_no_shell() -> None:
    """The gateway's refusal is by name: an unregistered skill is `UnknownSkill`, not a denial.

    Both halves in one test, because the interesting comparison is between them: the eleven are
    absent from a registry built without the group and present in one built with it.
    """
    without = SkillRegistry()
    assert [name for name in without.names() if name.startswith("shell.")] == []

    with_shell = SkillRegistry()
    shell_skills.register(with_shell)
    named = sorted(name for name in with_shell.names() if name.startswith("shell."))
    assert len(named) == 11, named
    assert "shell.open_panel" in named
    assert "shell.recall_setup" in named


def test_the_gateway_takes_the_group_rather_than_importing_the_shell() -> None:
    """The seam that lets `core.shell` be absent from an artefact `do_runtime.py` ships in."""
    parameters = list(build_gateway.__annotations__)
    assert "extra" in parameters, parameters
    assert "SkillGroup" in str(build_gateway.__annotations__["extra"])
    # And the shell satisfies it structurally, which is the only reason no import is needed.
    for attribute in ("broker", "register"):
        assert hasattr(SkillGroup, attribute), attribute
        assert hasattr(ShellSkills, attribute), attribute


# --- A desk with a shell. -------------------------------------------------------


async def test_a_shell_desk_draws_its_panels_and_the_route_reports_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = shell_desk(tmp_path, monkeypatch)
    controller = context.shell.ensure(context)
    assert controller is not None
    _, panel_id = controller.panels.open(PanelKind.note, "Notes", config={"text": "38 Nm"})
    controller.shell_changed()

    assert await refresh_shell(context, observed=False) is True

    drawn = shell_ids(context)
    assert f"{SHELL_ID_PREFIX}panel-{panel_id}" in drawn
    assert f"{SHELL_ID_PREFIX}close-{panel_id}" in drawn
    assert controller.draws == 1

    reported = await shell_workspace(context)
    assert reported["enabled"] is True
    assert reported["workspace_id"] == WORKSPACE_ID
    assert reported["focused"] == panel_id
    assert reported["draws"] == 1
    panels = reported["panels"]
    placements = reported["placements"]
    assert isinstance(panels, list) and isinstance(placements, list)
    assert [panel["id"] for panel in panels] == [panel_id]
    assert placements[0]["panel_id"] == panel_id
    assert placements[0]["bounds_mm"] is not None
    assert isinstance(placements[0]["reason"], str) and placements[0]["reason"]
    # The chrome is hit-testable, and only the chrome: four targets for one panel.
    actions = sorted(element.action for element in shell_ui_elements(context))
    assert actions == [
        "shell.close_panel",
        "shell.focus_panel",
        "shell.move_panel",
        "shell.resize_panel",
    ]


async def test_nothing_is_drawn_before_the_desk_has_been_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shell laid out against an assumed-empty desk is how a panel lands on somebody's work."""
    context = shell_desk(tmp_path, monkeypatch)
    context.shell.desk_state = None
    controller = context.shell.ensure(context)
    assert controller is not None
    controller.panels.open(PanelKind.note, "Notes")
    controller.shell_changed()

    assert await refresh_shell(context, observed=False) is False

    assert controller.draws == 0
    assert shell_ids(context) == []
    # And the moment there is a desk to draw on, the same call draws.
    context.shell.desk_state = desk()
    assert await refresh_shell(context, observed=False) is True
    assert controller.draws == 1
    assert len(shell_ids(context)) >= 4


async def test_the_workspace_survives_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = shell_desk(tmp_path, monkeypatch)
    controller = context.shell.ensure(context)
    assert controller is not None
    _, panel_id = controller.panels.open(PanelKind.note, "Torque", config={"text": "38 Nm"})
    controller.shell_changed()
    await refresh_shell(context, observed=False)
    assert controller.saves == 1

    # A second runtime over the same directory: what a restart is, from the shell's side.
    context.shell = ShellRuntime()
    context.shell.desk_state = desk()
    restarted = context.shell.ensure(context)
    assert restarted is not None and restarted is not controller
    titles = [panel.title for panel in restarted.workspace.panels]
    assert titles == ["Torque"]
    assert restarted.workspace.panel(panel_id) is not None
    assert restarted.draws == 0


async def test_a_touch_asks_for_a_redraw_and_never_performs_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fast loop must not wait for a socket, so the handler mutates and returns."""
    context = shell_desk(tmp_path, monkeypatch)
    controller = context.shell.ensure(context)
    assert controller is not None
    _, panel_id = controller.panels.open(PanelKind.note, "Notes")
    controller.shell_changed()
    await refresh_shell(context, observed=False)
    assert controller.draws == 1

    touched = handle_shell_interaction(
        context,
        Event(
            type=EventType.pointer_click,
            payload={"target_id": f"{SHELL_ID_PREFIX}close-{panel_id}"},
        ),
    )

    assert touched is True
    # Nothing was drawn by the touch itself: the panel is gone from the workspace and still on
    # the desk until the next cycle.
    assert controller.draws == 1
    assert controller.workspace.panels == ()
    assert f"{SHELL_ID_PREFIX}panel-{panel_id}" in shell_ids(context)

    assert await refresh_shell(context, observed=False) is True
    assert controller.draws == 2
    assert shell_ids(context) == []
    # And an event that is not the shell's changes nothing at all.
    assert (
        handle_shell_interaction(
            context, Event(type=EventType.pointer_click, payload={"target_id": "folder-home"})
        )
        is False
    )


async def test_a_shell_desk_registers_the_eleven_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = shell_desk(tmp_path, monkeypatch)

    group = shell_group(context)

    assert group is not None
    assert group.broker.name == "shell"
    registry = SkillRegistry()
    group.register(registry)
    assert len([name for name in registry.names() if name.startswith("shell.")]) == 11
    # The broker and the controller share one workspace: two would be two answers to what is on
    # the desk, and the one holding the projector would win.
    controller = context.shell.controller
    assert controller is not None
    assert group.broker.panels is controller.panels
    assert group.broker.setups is controller.setups


# --- The status panel. ----------------------------------------------------------


def test_the_status_panel_reads_what_the_server_already_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It reports the desk's accuracy and never goes and looks for it."""
    context = shell_desk(tmp_path, monkeypatch)

    status = DeskStatusReader(context).desk_status()

    assert status.calibration == "absent"
    assert status.accuracy_mm == 0.8
    # No licence has been loaded on any desk in this repository, and `context.do.licence` is
    # `None` until the gateway is built — so a status panel is not what commissions a station.
    assert context.do.built is False
    assert status.safe_mode_reason is None


def test_the_status_panel_reports_nothing_it_has_not_been_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unmeasured accuracy is `None`, which the provider renders as "unmeasured"."""
    context = shell_desk(tmp_path, monkeypatch)
    context.shell.desk_state = None

    status = DeskStatusReader(context).desk_status()

    assert status.accuracy_mm is None
    assert status.calibration == "absent"


# --- The seam that lets the industrial artefact ship this. -----------------------


def test_nothing_under_apps_imports_the_shell_at_import_time() -> None:
    """`ast`, not grep: the docstrings in both modules say this, and a grep would read them."""
    deferred: dict[str, list[str]] = {}
    for path in sorted((REPO / "apps").rglob("*.py")):
        relative = str(path.relative_to(REPO))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if not node.module.startswith("core.shell"):
                continue
            assert relative in SHELL_AWARE, f"{relative}:{node.lineno} names {node.module}"
            deferred.setdefault(relative, []).append(node.module)
    # The paired positive: the one module that may name it does, in more than one place, and
    # every one of those statements is inside a function rather than at module scope.
    assert sorted(deferred) == list(SHELL_AWARE), sorted(deferred)
    assert len(deferred[SHELL_AWARE[0]]) >= 5, deferred

    module = SHELL_AWARE[0]
    tree = ast.parse((REPO / module).read_text(encoding="utf-8"), filename=module)
    at_module_scope = [
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("core.shell")
    ]
    assert at_module_scope == [], at_module_scope
    inside_functions = [
        child.module
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        for child in ast.walk(node)
        if isinstance(child, ast.ImportFrom) and (child.module or "").startswith("core.shell")
    ]
    assert len(inside_functions) >= 5, inside_functions


def test_the_shell_never_reads_a_clock_of_its_own_in_core() -> None:
    """The wall clock is read here, at the edge, and passed down as an argument.

    A clock panel shows the time of day, so `time.time()` is the honest source — and it is read
    in the server, never in `core/shell/`, which is what makes a replayed cycle draw what the
    desk drew. `NOW` is imported here to hold that contract: every controller assertion is an
    equality against a fixed instant, which is only possible because nothing under the shell
    reads a clock.
    """
    assert NOW == 1772614800.0
    for path in sorted((REPO / "core" / "shell").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for forbidden in ("time.time(", "time.monotonic", "datetime.now", "utcnow"):
            assert forbidden not in source, f"{path.name}: {forbidden}"
    runtime = (REPO / SHELL_AWARE[0]).read_text(encoding="utf-8")
    assert "return time.time()" in runtime
