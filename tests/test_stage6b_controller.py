"""Stage 6B Task 7: the controller — the only thing in the shell that writes a scene.

Everything here is about *when* the desk is redrawn, because that is the whole risk in putting a
panel manager on a projector: a shell that re-laid out per camera frame would spend the projector
budget agreeing with itself, and one that re-laid out too rarely would leave a panel over a part
somebody just put down. So the counters (`draws`, `broadcasts`, `saves`) are asserted from both
sides on every path.

The touch tests drive Stage 1's real `PlanarInteractionController` with scripted fingertips
through `tests/test_stage1_touch_e2e.py`'s own helpers — no mocked interaction logic, and the
targets are the ones `layout` actually put on the desk.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.config import Settings
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.events.bus import EventBus
from core.events.models import Event, EventType
from core.interaction.planar import PlanarInteractionController
from core.shell.controller import LEGIBILITY_STEP, ShellController, desk_signature
from core.shell.layout import CHROME_MM, SHELL_ID_PREFIX
from core.shell.models import MIN_PANEL_MM, PanelKind, Workspace
from core.shell.persistence import SetupRepository, WorkspaceRepository
from core.shell.providers import NoteProvider, ProviderRegistry, default_providers
from core.shell.setups import SetupManager
from core.shell.workspace import WorkspaceManager
from core.simulation import SimClock, SyntheticHandDriver
from core.surface.diff import AddOp
from core.surface.scene import RectMM, SceneElement
from core.surface.store import SceneStore
from core.telemetry import STAGE0_BUDGETS
from tests.test_phase3_projection import _calibration
from tests.test_stage1_touch_e2e import _run

#: 2026-09-04T09:00:00Z. Every clock assertion in this module is an equality against it.
NOW = 1772614800.0


class Hub:
    """A `SceneBroadcaster` that counts. What `SurfaceHub` is, from this side."""

    def __init__(self) -> None:
        self.calls = 0

    async def broadcast(self) -> None:
        self.calls += 1


def desk(*, legibility: float = 1.0, occupied: tuple[str, ...] = ()) -> DeskSenseState:
    """A 1.2 x 0.7 m desk in 0.1 m cells: free and legible unless a region is named."""
    regions = tuple(
        SurfaceRegion(
            id=f"r{col}-{row}",
            bounds_m=(col * 0.1, row * 0.1, 0.1, 0.1),
            occupancy=Occupancy.occupied if f"r{col}-{row}" in occupied else Occupancy.free,
            legibility=legibility,
        )
        for col in range(12)
        for row in range(7)
    )
    return DeskSenseState(
        desk_id="desk",
        calibration_id="cal",
        accuracy=CalibrationAccuracy(rms_mm=0.4, p95_mm=0.8, inlier_count=40, sample_count=42),
        scale_source=ScaleSource.charuco,
        regions=regions,
    )


def build(
    tmp_path: Path,
    *,
    providers: ProviderRegistry | None = None,
) -> tuple[ShellController, Hub, SceneStore, WorkspaceRepository]:
    store = SceneStore()
    hub = Hub()
    workspaces = WorkspaceRepository(tmp_path / "shell")
    controller = ShellController(
        WorkspaceManager(Workspace(id="w1", name="Desk")),
        SetupManager(SetupRepository(tmp_path / "shell")),
        providers or default_providers(),
        store,
        hub,
        workspaces=workspaces,
    )
    return controller, hub, store, workspaces


def open_note(
    controller: ShellController,
    title: str = "Notes",
    *,
    preferred_origin_mm: tuple[float, float] | None = None,
) -> str:
    """Open a panel the way a skill does: mutate the manager, then ask for a redraw."""
    _, panel_id = controller.panels.open(
        PanelKind.note,
        title,
        preferred_origin_mm=preferred_origin_mm,
        config={"text": "torque 38 Nm"},
    )
    controller.shell_changed()
    return panel_id


# --- Drawing, diffing, broadcasting, persisting. --------------------------------


async def test_a_mutation_reaches_the_desk_and_the_disk(tmp_path: Path) -> None:
    controller, hub, store, workspaces = build(tmp_path)
    panel_id = open_note(controller)

    placements = await controller.refresh(desk(), NOW)

    assert len(placements) == 1 and placements[0].bounds_mm is not None
    body = store.scene.by_id[f"{SHELL_ID_PREFIX}panel-{panel_id}"]
    assert body.bounds.w_mm == 160.0
    assert store.scene.by_id[f"{SHELL_ID_PREFIX}title-{panel_id}"].content == "Notes"
    content = store.scene.by_id[f"{SHELL_ID_PREFIX}content-{panel_id}-line-0"]
    assert content.content == "torque 38 Nm"
    assert (controller.draws, hub.calls, controller.saves) == (1, 1, 1)
    reloaded = workspaces.load("w1")
    assert [panel.id for panel in reloaded.panels] == [panel_id]
    assert reloaded.focused == panel_id


async def test_the_controller_writes_only_its_own_namespace(tmp_path: Path) -> None:
    """The fast loop's pointer and guidance's step are in the same scene."""
    controller, _, store, _ = build(tmp_path)
    foreign = SceneElement(
        id="pointer",
        kind="ring",
        bounds=RectMM(x_mm=5.0, y_mm=5.0, w_mm=20.0, h_mm=20.0),
        z=100_001,
    )
    version_before = store.version
    store.mutate(AddOp(element=foreign))
    panel_id = open_note(controller)

    await controller.refresh(desk(), NOW)

    assert store.scene.by_id["pointer"] == foreign
    assert f"{SHELL_ID_PREFIX}panel-{panel_id}" in store.scene.by_id
    assert store.version > version_before

    # And closing the panel removes the shell's elements without touching the pointer.
    controller.panels.close(panel_id)
    controller.shell_changed()
    await controller.refresh(desk(), NOW)
    assert store.scene.by_id["pointer"] == foreign
    assert [item.id for item in store.scene.elements] == ["pointer"]


async def test_refresh_does_not_broadcast_when_nothing_changed(tmp_path: Path) -> None:
    controller, hub, _, _ = build(tmp_path)
    open_note(controller)
    state = desk()
    await controller.refresh(state, NOW)

    for _ in range(30):
        await controller.refresh(state, NOW)

    # One draw for the mutation, and thirty idle cycles that sent nothing.
    assert (controller.draws, hub.calls, controller.saves) == (1, 1, 1)


async def test_a_redraw_that_changes_nothing_sends_nothing_and_saves_nothing(
    tmp_path: Path,
) -> None:
    """The diff, not the draw gate: `draw` runs, and the store answers with no ops."""
    controller, hub, _, _ = build(tmp_path)
    open_note(controller)
    await controller.refresh(desk(), NOW)

    await controller.draw(NOW)
    await controller.draw(NOW)

    assert controller.draws == 3
    assert hub.calls == 1
    assert controller.saves == 1


async def test_provider_refresh_interval_is_respected(tmp_path: Path) -> None:
    """A clock redraws once a simulated second, not once per 33 ms cycle."""
    controller, hub, store, _ = build(tmp_path)
    _, panel_id = controller.panels.open(PanelKind.clock, "Clock")
    controller.shell_changed()
    state = desk()
    await controller.refresh(state, NOW)
    assert store.scene.by_id[f"{SHELL_ID_PREFIX}content-{panel_id}-line-0"].content == "09:00:00"

    cycles = 0
    for step in range(1, 9):
        cycles += 1
        await controller.refresh(state, NOW + step * 0.25)

    assert cycles == 8
    # Two whole seconds elapsed, so two redraws followed the first — not eight, and not one.
    assert controller.draws == 3
    assert hub.calls == 3
    assert store.scene.by_id[f"{SHELL_ID_PREFIX}content-{panel_id}-line-0"].content == "09:00:02"
    # A content tick is not a mutation, so nothing was written to disk for it.
    assert controller.saves == 1


async def test_camera_jitter_is_not_a_change_but_clutter_is(tmp_path: Path) -> None:
    controller, hub, _, _ = build(tmp_path)
    open_note(controller)
    await controller.refresh(desk(), NOW)

    await controller.refresh(desk(legibility=1.0 - LEGIBILITY_STEP / 2.0), NOW)
    assert (controller.draws, hub.calls) == (1, 1)

    await controller.refresh(desk(occupied=("r1-1", "r2-1")), NOW)
    assert (controller.draws, hub.calls) == (2, 2)
    assert desk_signature(desk()) != desk_signature(desk(occupied=("r1-1",)))
    assert desk_signature(desk()) == desk_signature(desk(legibility=1.0 - LEGIBILITY_STEP / 3.0))


async def test_nothing_is_drawn_before_the_desk_has_been_observed(tmp_path: Path) -> None:
    """An assumed-empty desk is how a panel lands on a part."""
    controller, hub, store, _ = build(tmp_path)
    open_note(controller)

    assert await controller.draw(NOW) == ()
    assert store.scene.elements == ()
    assert (controller.draws, hub.calls, controller.saves) == (0, 0, 0)

    # The paired positive: the same workspace draws as soon as Desk Sense has looked.
    assert len(await controller.refresh(desk(), NOW)) == 1
    assert controller.draws == 1


async def test_every_mutation_is_persisted_and_survives_a_restart(tmp_path: Path) -> None:
    controller, _, _, workspaces = build(tmp_path)
    first = open_note(controller, "Notes")
    await controller.refresh(desk(), NOW)
    second = open_note(controller, "Torque")
    await controller.refresh(desk(), NOW)
    controller.panels.focus(first)
    controller.shell_changed()
    await controller.refresh(desk(), NOW)

    assert controller.saves == 3

    revived = ShellController(
        WorkspaceManager(workspaces.load("w1")),
        SetupManager(SetupRepository(tmp_path / "shell")),
        default_providers(),
        SceneStore(),
        Hub(),
        workspaces=workspaces,
    )
    assert [panel.id for panel in revived.workspace.panels] == [second, first]
    assert revived.workspace.focused == first
    assert revived.workspace.panel(first) is not None
    assert revived.workspace.panel(first).z > revived.workspace.panel(second).z  # type: ignore[union-attr]
    # Asserting the runtime guard above: `panel` returns `None` for an id this desk has not got,
    # and the two lines before it are what rule that out.
    await revived.refresh(desk(), NOW)
    assert revived.draws == 1


async def test_a_panel_this_desk_cannot_draw_says_so(tmp_path: Path) -> None:
    """No status provider was given, so the panel reports that rather than drawing blank."""
    controller, _, store, _ = build(tmp_path, providers=ProviderRegistry((NoteProvider(),)))
    _, panel_id = controller.panels.open(PanelKind.status, "Desk")
    controller.shell_changed()

    await controller.refresh(desk(), NOW)

    line = store.scene.by_id[f"{SHELL_ID_PREFIX}content-{panel_id}-unavailable"]
    assert line.content == "This desk cannot draw a status panel."
    assert line.bounds.h_mm > 0.0


async def test_apply_lays_out_the_mutation_it_was_handed(tmp_path: Path) -> None:
    controller, hub, store, _ = build(tmp_path)
    await controller.refresh(desk(), NOW)
    assert controller.draws == 1

    manager = controller.panels
    placements = await controller.apply(
        lambda _: manager.open(PanelKind.note, "Notes")[0], NOW
    )

    assert len(placements) == 1
    assert hub.calls == 1
    assert any(item.id.startswith(f"{SHELL_ID_PREFIX}panel-") for item in store.scene.elements)


# --- Touch, through Stage 1's real controller. ----------------------------------


def targets(store: SceneStore, role: str) -> SceneElement:
    """The drawn element for a role — the scene, because the scene is what a finger can hit."""
    return next(
        item
        for item in store.scene.elements
        if item.id.startswith(f"{SHELL_ID_PREFIX}{role}-")
    )


def centre_mm(element: SceneElement) -> tuple[float, float]:
    return (
        element.bounds.x_mm + element.bounds.w_mm / 2.0,
        element.bounds.y_mm + element.bounds.h_mm / 2.0,
    )


def feed(controller: ShellController, events: list[Event]) -> int:
    return sum(1 for event in events if controller.handle_interaction(event))


async def test_drag_on_the_title_bar_moves_the_panel(tmp_path: Path) -> None:
    controller, _, store, _ = build(tmp_path)
    panel_id = open_note(controller)
    await controller.refresh(desk(), NOW)
    drawn = targets(store, "panel").bounds
    start = centre_mm(targets(store, "chrome"))
    touch = PlanarInteractionController(EventBus(), dwell_ms=300.0)
    elements = controller.ui_elements()

    events = _run(
        SyntheticHandDriver.dwell(at=start, duration_ms=400.0, hz=60.0, jitter_mm=1.0),
        touch,
        elements,
        _calibration(),
    )
    events += _run(
        SyntheticHandDriver.line(
            start=start,
            end=(start[0] + 30.0, start[1] + 8.0),
            duration_ms=200.0,
            hz=60.0,
            clock=SimClock(400.0),
        ),
        touch,
        elements,
        _calibration(),
    )

    drags = [event for event in events if event.type == EventType.pointer_drag]
    assert len(drags) > 1
    assert feed(controller, events) == len(drags)
    moved = controller.workspace.panel(panel_id)
    assert moved is not None
    # The panel followed the finger: the origin is the last reported fingertip less the offset
    # the grab was taken at, in millimetres — an equality, not a direction.
    last = drags[-1].payload
    expected = (
        (last["desk_position_m"]["x"] - last["drag_offset_m"]["x"]) * 1000.0,
        (last["desk_position_m"]["y"] - last["drag_offset_m"]["y"]) * 1000.0,
    )
    assert moved.bounds_mm.x_mm == pytest.approx(expected[0])
    assert moved.bounds_mm.y_mm == pytest.approx(expected[1])
    # And it went the way the hand went, by more than the smoothing filter's own lag. The
    # comparison is against where the panel was *drawn*, which is where the finger touched it.
    assert drawn.x_mm + 5.0 < moved.bounds_mm.x_mm < drawn.x_mm + 30.0
    assert drawn.y_mm < moved.bounds_mm.y_mm < drawn.y_mm + 8.0
    # A drag is a stated preference, so the desk clearing later can return it here.
    assert moved.preferred_origin_mm is not None
    assert moved.preferred_origin_mm[0] == pytest.approx(moved.bounds_mm.x_mm)


async def test_dwell_on_the_close_target_closes_the_panel(tmp_path: Path) -> None:
    controller, _, store, _ = build(tmp_path)
    open_note(controller)
    await controller.refresh(desk(), NOW)
    close = targets(store, "close")
    # A dwell has to be able to land on it: 24 mm in both dimensions, from the drawn scene.
    assert close.bounds.w_mm >= CHROME_MM
    assert close.bounds.h_mm >= CHROME_MM
    touch = PlanarInteractionController(EventBus(), dwell_ms=300.0)

    events = _run(
        SyntheticHandDriver.dwell(at=centre_mm(close), duration_ms=400.0, hz=60.0, jitter_mm=1.0),
        touch,
        controller.ui_elements(),
        _calibration(),
    )

    clicks = [event for event in events if event.type == EventType.pointer_click]
    assert len(clicks) == 1
    assert clicks[0].payload["action"] == "shell.close_panel"
    assert feed(controller, events) == 1
    assert controller.workspace.panels == ()
    await controller.refresh(desk(), NOW)
    assert store.scene.elements == ()


async def test_dwell_on_the_body_focuses_the_panel(tmp_path: Path) -> None:
    controller, _, store, _ = build(tmp_path)
    lower = open_note(controller, "Notes")
    upper = open_note(controller, "Torque", preferred_origin_mm=(600.0, 300.0))
    await controller.refresh(desk(), NOW)
    assert controller.workspace.focused == upper
    body = store.scene.by_id[f"{SHELL_ID_PREFIX}panel-{lower}"]
    # Below the chrome, so this is the body and not the title bar.
    at = (body.bounds.x_mm + 40.0, body.bounds.y_mm + body.bounds.h_mm - 20.0)
    touch = PlanarInteractionController(EventBus(), dwell_ms=300.0)

    events = _run(
        SyntheticHandDriver.dwell(at=at, duration_ms=400.0, hz=60.0, jitter_mm=1.0),
        touch,
        controller.ui_elements(),
        _calibration(),
    )

    assert feed(controller, events) == 1
    assert controller.workspace.focused == lower
    lower_panel = controller.workspace.panel(lower)
    upper_panel = controller.workspace.panel(upper)
    assert lower_panel is not None and upper_panel is not None
    assert lower_panel.z > upper_panel.z


async def test_resize_drag_clamps_at_the_minimum(tmp_path: Path) -> None:
    """Synthesised rather than scripted: a corner drag can only report positions inside the
    24 mm target it grabbed (Stage 1's hover rule), so a drag long enough to reach the minimum
    cannot be expressed as one gesture. What is asserted here is the mapping the events feed."""
    controller, _, _, _ = build(tmp_path)
    panel_id = open_note(controller)
    await controller.refresh(desk(), NOW)
    panel = controller.workspace.panel(panel_id)
    assert panel is not None
    origin = panel.bounds_mm

    assert controller.handle_interaction(
        Event(
            type=EventType.pointer_drag,
            payload={
                "target_id": f"{SHELL_ID_PREFIX}resize-{panel_id}",
                "desk_position_m": {
                    "x": (origin.x_mm + 5.0) / 1000.0,
                    "y": (origin.y_mm + 5.0) / 1000.0,
                },
                "drag_offset_m": {"x": 0.0, "y": 0.0},
            },
        )
    )

    shrunk = controller.workspace.panel(panel_id)
    assert shrunk is not None
    assert (shrunk.bounds_mm.w_mm, shrunk.bounds_mm.h_mm) == MIN_PANEL_MM
    # And a grow reaches the size asked for, so the clamp above is a floor and not a fixed size.
    controller.handle_interaction(
        Event(
            type=EventType.pointer_drag,
            payload={
                "target_id": f"{SHELL_ID_PREFIX}resize-{panel_id}",
                "desk_position_m": {
                    "x": (origin.x_mm + 200.0) / 1000.0,
                    "y": (origin.y_mm + 150.0) / 1000.0,
                },
                "drag_offset_m": {"x": 0.0, "y": 0.0},
            },
        )
    )
    grown = controller.workspace.panel(panel_id)
    assert grown is not None
    assert (grown.bounds_mm.w_mm, grown.bounds_mm.h_mm) == (200.0, 150.0)


async def test_the_controller_ignores_what_is_not_its_own(tmp_path: Path) -> None:
    controller, _, _, _ = build(tmp_path)
    panel_id = open_note(controller)
    await controller.refresh(desk(), NOW)

    for target in ("pointer", "guidance-step", "shell-status", "shell-", ""):
        assert not controller.handle_interaction(
            Event(type=EventType.pointer_click, payload={"target_id": target})
        )
    assert controller.handle_interaction(
        Event(type=EventType.pointer_click, payload={"target_id": f"shell-close-{panel_id}"})
    )
    # The panel is gone; the same event again is not an error, because the operator closed it.
    assert not controller.handle_interaction(
        Event(type=EventType.pointer_click, payload={"target_id": f"shell-close-{panel_id}"})
    )
    assert not controller.handle_interaction(Event(type=EventType.pointer_click, payload={}))


async def test_only_the_chrome_and_the_targets_are_touchable(tmp_path: Path) -> None:
    controller, _, _, _ = build(tmp_path)
    panel_id = open_note(controller)
    await controller.refresh(desk(), NOW)

    elements = controller.ui_elements()

    by_action = {element.action: element for element in elements}
    assert set(by_action) == {
        "shell.focus_panel",
        "shell.move_panel",
        "shell.close_panel",
        "shell.resize_panel",
    }
    assert {element.id for element in elements} == {
        f"{SHELL_ID_PREFIX}panel-{panel_id}",
        f"{SHELL_ID_PREFIX}chrome-{panel_id}",
        f"{SHELL_ID_PREFIX}close-{panel_id}",
        f"{SHELL_ID_PREFIX}resize-{panel_id}",
    }
    # The title bar drags and the corner resizes; the body does not, because a drag across a note
    # is how an operator points at a line in it.
    assert by_action["shell.move_panel"].draggable is True
    assert by_action["shell.resize_panel"].draggable is True
    assert by_action["shell.focus_panel"].draggable is False
    assert by_action["shell.close_panel"].draggable is False


# --- What the shell must not have changed. --------------------------------------


def test_the_shell_never_calls_set_scene() -> None:
    """Read with `ast`, because a grep would find the sentence in the docstring saying so."""
    root = Path(__file__).resolve().parent.parent / "core" / "shell"
    called: dict[str, set[str]] = {}
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        called[path.name] = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
    assert len(called) >= 8
    for name, attributes in called.items():
        assert "set_scene" not in attributes, name
    # The paired positive: the controller does write the scene, and through the diff.
    assert "mutate" in called["controller.py"]


def test_the_shell_is_off_by_default_and_asks_for_the_desks_own_legibility() -> None:
    settings = Settings()
    assert settings.shell_enabled is False
    assert settings.shell_min_legibility == 0.5
    assert settings.shell_max_panels == 12
    assert settings.shell_workspace_root == Path("configs/shell")


def test_stage0_latency_budgets_are_unchanged() -> None:
    assert {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS} == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }
