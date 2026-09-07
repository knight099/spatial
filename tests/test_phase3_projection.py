import pytest

from core.calibration.models import PlanarCalibration
from core.events.bus import EventBus
from core.events.models import Event, EventType
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.interaction.planar import PlanarInteractionController
from core.projection.planar import (
    PlanarProjectionRenderer,
    PlanarSurfaceController,
    PlanarUIElement,
)


def _calibration() -> PlanarCalibration:
    return PlanarCalibration(
        id="desk-projector",
        camera_id="camera-1",
        desk_id="desk-1",
        projector_id="projector-1",
        camera_to_desk_matrix=[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )


def _hand(index_tip: tuple[float, float], thumb_tip: tuple[float, float]) -> HandState:
    landmarks = {joint: (0.0, 0.0) for joint in REQUIRED_HAND_JOINTS}
    landmarks.update(index_tip=index_tip, thumb_tip=thumb_tip)
    return HandState(id="hand-1", landmarks_2d=landmarks, confidence=0.95)


def test_planar_renderer_projects_desk_ui_into_projector_svg():
    renderer = PlanarProjectionRenderer(_calibration(), (1920, 1080))
    element = PlanarUIElement(id="folder", label="Open folder", action="open_folder", bounds_m=(1.0, 1.0, 1.0, 0.5))

    assert renderer.project_corners(element) == [(100.0, 100.0), (200.0, 100.0), (200.0, 150.0), (100.0, 150.0)]
    assert 'data-action="open_folder"' in renderer.render_svg([element])
    assert 'data-hovered="true"' in renderer.render_svg([element], {"folder"})


def _pointer_types(events: list[Event]) -> list[str]:
    """Event types with the dwell progress stream removed.

    Dwell charges the moment a fingertip lands on an element, so a hovering hand now
    emits a progress event on every frame. These tests are about the pointer lifecycle,
    so they filter it out and assert on the stream separately — see
    `test_dwell_emits_progress_events_while_charging`.
    """
    return [event.type for event in events if event.type != EventType.pointer_dwell_progress]


def test_planar_interaction_emits_hover_and_click_for_a_calibrated_pinch():
    controller = PlanarInteractionController(EventBus())
    surface = PlanarSurfaceController()
    element = PlanarUIElement(id="folder", label="Open folder", action="open_folder", bounds_m=(1.0, 1.0, 1.0, 1.0))
    calibration = _calibration()

    hover_events = controller.update([_hand((0.15, 0.15), (0.7, 0.7))], calibration, (1000, 1000), [element], t_ms=0.0)
    down_events = controller.update([_hand((0.15, 0.15), (0.16, 0.15))], calibration, (1000, 1000), [element], t_ms=16.0)
    click_events = controller.update([_hand((0.15, 0.15), (0.7, 0.7))], calibration, (1000, 1000), [element], t_ms=32.0)

    assert _pointer_types(hover_events) == [EventType.pointer_enter]
    assert _pointer_types(down_events) == [EventType.pointer_down]
    assert _pointer_types(click_events) == [EventType.pointer_up, EventType.pointer_click]
    # 32 ms in, far short of the 700 ms dwell: this click came from the pinch.
    assert click_events[-1].payload["action"] == "open_folder"
    assert controller.snapshot()["hovered"] == {"hand-1": "folder"}
    assert surface.consume(click_events[-1])
    assert surface.snapshot() == {"folder_open": True}
    assert "Folder opened" in PlanarProjectionRenderer(calibration, (1920, 1080)).render_svg(surface.elements())


def test_surface_layout_uses_calibrated_desk_bounds_and_resets_between_runs():
    calibration = _calibration().model_copy(
        update={"metadata": {"desk_bounds_m": {"min_x": -2.0, "min_y": 1.0, "max_x": 2.0, "max_y": 3.0}}}
    )
    surface = PlanarSurfaceController()

    assert surface.elements(calibration)[0].bounds_m == pytest.approx((-1.6, 1.2, 0.96, 0.6))
    surface.consume(Event(type=EventType.pointer_click, payload={"action": "open_folder"}))
    assert surface.snapshot() == {"folder_open": True}
    surface.reset()
    assert surface.snapshot() == {"folder_open": False}


def test_draggable_agent_projection_follows_calibrated_pinch_movement():
    controller = PlanarInteractionController(EventBus())
    surface = PlanarSurfaceController()
    agent_element = PlanarUIElement(
        id="agent-message-0",
        label="Spatial agent",
        action="agent_guidance",
        bounds_m=(1.0, 1.0, 1.0, 1.0),
        draggable=True,
    )
    surface.set_agent_elements([agent_element])
    calibration = _calibration()

    step = 1000.0 / 60.0
    controller.update([_hand((0.15, 0.15), (0.70, 0.70))], calibration, (1000, 1000), surface.elements(), t_ms=0.0)
    down_events = controller.update([_hand((0.15, 0.15), (0.16, 0.15))], calibration, (1000, 1000), surface.elements(), t_ms=step)
    drag_events = controller.update([_hand((0.18, 0.15), (0.19, 0.15))], calibration, (1000, 1000), surface.elements(), t_ms=2 * step)
    for event in drag_events:
        surface.consume(event)
    release_events = controller.update([_hand((0.18, 0.15), (0.70, 0.70))], calibration, (1000, 1000), surface.elements(), t_ms=3 * step)

    assert _pointer_types(down_events) == [EventType.pointer_down]
    assert _pointer_types(drag_events) == [EventType.pointer_drag]
    # The pointer is smoothed now, so one frame of a 300 mm jump moves the dragged element
    # part of the way rather than all of it. Bounded both sides: above 1.0 proves the drag
    # moved at all, below 1.3 proves the smoothing is in the path.
    dragged_x = surface.elements()[1].bounds_m[0]
    assert 1.01 < dragged_x < 1.2
    assert surface.elements()[1].bounds_m[1] == pytest.approx(1.0)
    assert _pointer_types(release_events) == [EventType.pointer_up]


def test_toggleable_agent_widget_updates_without_executing_an_external_action():
    surface = PlanarSurfaceController()
    surface.set_agent_elements(
        [
            PlanarUIElement(
                id="agent-app-study-read-0",
                label="Read chapter",
                action="agent_toggle",
                bounds_m=(1.0, 1.0, 1.0, 1.0),
                toggleable=True,
            )
        ]
    )

    assert surface.consume(Event(type=EventType.pointer_click, payload={"target_id": "agent-app-study-read-0", "action": "agent_toggle"}))
    assert surface.elements()[1].toggled is True
    assert "✓ Read chapter" in PlanarProjectionRenderer(_calibration(), (1920, 1080)).render_svg(surface.elements())


def _open_hand() -> HandState:
    """A hand resting on the desk with thumb and index far apart — no pinch."""
    return _hand((0.15, 0.15), (0.70, 0.70))


def _pinched_hand() -> HandState:
    return _hand((0.15, 0.15), (0.16, 0.15))


def _folder(draggable: bool = False) -> PlanarUIElement:
    return PlanarUIElement(
        id="folder",
        label="Open folder",
        action="open_folder",
        bounds_m=(1.0, 1.0, 1.0, 1.0),
        draggable=draggable,
    )


def _rest(
    controller: PlanarInteractionController,
    until_ms: float,
    elements: list[PlanarUIElement],
    start_ms: float = 0.0,
    hand: HandState | None = None,
) -> list[Event]:
    """Hold one hand still over `elements` at 60 Hz, returning everything emitted."""
    step = 1000.0 / 60.0
    resting = _open_hand() if hand is None else hand
    emitted: list[Event] = []
    t = start_ms
    while t <= until_ms:
        emitted.extend(controller.update([resting], _calibration(), (1000, 1000), elements, t_ms=t))
        t += step
    return emitted


def test_dwell_produces_click_without_any_pinch():
    controller = PlanarInteractionController(EventBus(), dwell_ms=200.0)
    emitted = _rest(controller, 260.0, [_folder()])

    types = _pointer_types(emitted)
    assert types.count(EventType.pointer_click) == 1
    assert types == [
        EventType.pointer_enter,
        EventType.pointer_down,
        EventType.pointer_up,
        EventType.pointer_click,
    ]
    click = next(event for event in emitted if event.type == EventType.pointer_click)
    assert click.payload["action"] == "open_folder"


def test_a_resting_finger_selects_once_rather_than_repeatedly():
    """The cooldown is what stops a rested hand from firing sixty times a second."""
    controller = PlanarInteractionController(EventBus(), dwell_ms=200.0)
    emitted = _rest(controller, 2000.0, [_folder()])

    assert _pointer_types(emitted).count(EventType.pointer_click) == 1


def test_dwell_emits_progress_events_while_charging():
    controller = PlanarInteractionController(EventBus(), dwell_ms=400.0)
    emitted = _rest(controller, 200.0, [_folder()])

    progress = [event for event in emitted if event.type == EventType.pointer_dwell_progress]
    # About twelve frames in 200 ms, each carrying a fraction of the wait.
    assert len(progress) >= 10
    assert progress[0].payload["progress"] == 0.0
    assert 0.4 < progress[-1].payload["progress"] < 0.6
    assert progress[-1].payload["target_id"] == "folder"


def test_withdrawing_mid_dwell_emits_no_click():
    controller = PlanarInteractionController(EventBus(), dwell_ms=700.0)
    elements = [_folder()]
    emitted = _rest(controller, 300.0, elements)
    step = 1000.0 / 60.0
    t = 300.0 + step
    while t <= 600.0:
        emitted.extend(controller.update([], _calibration(), (1000, 1000), elements, t_ms=t))
        t += step

    types = _pointer_types(emitted)
    assert EventType.pointer_click not in types
    assert EventType.pointer_down not in types
    assert types == [EventType.pointer_enter, EventType.pointer_leave]
    assert controller.dwell_state("hand-1").progress == 0.0


def test_pinch_still_activates_immediately_as_an_accelerator():
    controller = PlanarInteractionController(EventBus(), dwell_ms=5000.0)
    elements = [_folder()]
    emitted = controller.update([_open_hand()], _calibration(), (1000, 1000), elements, t_ms=0.0)
    emitted += controller.update([_pinched_hand()], _calibration(), (1000, 1000), elements, t_ms=16.0)
    emitted += controller.update([_open_hand()], _calibration(), (1000, 1000), elements, t_ms=32.0)

    assert _pointer_types(emitted).count(EventType.pointer_click) == 1


def test_a_pinch_click_does_not_also_dwell_click_on_the_same_rest():
    """Suppressing the charge after a pinch: one deliberate selection, one event."""
    controller = PlanarInteractionController(EventBus(), dwell_ms=200.0)
    elements = [_folder()]
    emitted = controller.update([_open_hand()], _calibration(), (1000, 1000), elements, t_ms=0.0)
    emitted += controller.update([_pinched_hand()], _calibration(), (1000, 1000), elements, t_ms=16.0)
    emitted += _rest(controller, 2000.0, elements, start_ms=32.0)

    assert _pointer_types(emitted).count(EventType.pointer_click) == 1


def test_dwell_opens_a_drag_on_a_draggable_element_and_closes_it_when_the_hand_leaves():
    controller = PlanarInteractionController(EventBus(), dwell_ms=100.0)
    elements = [_folder(draggable=True)]
    step = 1000.0 / 60.0
    emitted = _rest(controller, 150.0, elements)
    assert _pointer_types(emitted) == [EventType.pointer_enter, EventType.pointer_down]

    moving = _hand((0.20, 0.15), (0.70, 0.70))
    t = 150.0 + step
    while t <= 400.0:
        emitted.extend(controller.update([moving], _calibration(), (1000, 1000), elements, t_ms=t))
        t += step
    assert EventType.pointer_drag in [event.type for event in emitted]

    closing = controller.update([], _calibration(), (1000, 1000), elements, t_ms=t)
    assert _pointer_types(closing) == [EventType.pointer_leave, EventType.pointer_up]
    # It was dragged, so releasing is not a click.
    assert EventType.pointer_click not in [event.type for event in emitted + closing]


def test_snapshot_reports_dwell_state():
    controller = PlanarInteractionController(EventBus(), dwell_ms=400.0)
    _rest(controller, 100.0, [_folder()])

    snapshot = controller.snapshot()
    dwell = snapshot["dwell"]
    assert isinstance(dwell, dict)  # narrows the snapshot's `object` value for the reads below
    assert snapshot["hovered"] == {"hand-1": "folder"}
    assert dwell["hand-1"]["phase"] == "charging"
    assert 0.1 < dwell["hand-1"]["progress"] < 0.4
    assert list(controller.dwell_states()) == ["hand-1"]


def test_reset_clears_dwell_and_smoothing_state():
    controller = PlanarInteractionController(EventBus(), dwell_ms=400.0)
    _rest(controller, 100.0, [_folder()])
    controller.reset()

    assert controller.dwell_state("hand-1").progress == 0.0
    assert controller.dwell_states() == {}
    assert controller.snapshot()["dwell"] == {}
