import pytest

from core.calibration.models import PlanarCalibration
from core.events.bus import EventBus
from core.events.models import Event, EventType
from core.interaction.dwell import DwellPhase, DwellState
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.interaction.planar import PlanarInteractionController
from core.projection.dwell_ring import RING_DIAMETER_MM, apply_dwell_rings, dwell_ring_element
from core.projection.planar import PlanarUIElement
from core.simulation import Fingertip, SimClock, SyntheticHandDriver
from core.surface import MM_PER_M, Scene
from tests.test_phase3_projection import _calibration


def charging(progress: float, at: tuple[float, float] = (0.30, 0.20)) -> DwellState:
    return DwellState(
        phase=DwellPhase.charging, target_id="file-a", progress=progress, position_m=at
    )


def test_idle_state_produces_no_ring() -> None:
    assert dwell_ring_element("h1", DwellState()) is None


def test_cooldown_produces_no_ring() -> None:
    state = DwellState(phase=DwellPhase.cooldown, target_id="file-a", progress=1.0, position_m=(0.1, 0.1))
    assert dwell_ring_element("h1", state) is None


def test_ring_is_centred_on_the_fingertip_in_millimetres() -> None:
    element = dwell_ring_element("h1", charging(0.5))
    assert element is not None
    assert element.bounds.x_mm == pytest.approx(300.0 - RING_DIAMETER_MM / 2)
    assert element.bounds.y_mm == pytest.approx(200.0 - RING_DIAMETER_MM / 2)
    assert element.bounds.w_mm == pytest.approx(RING_DIAMETER_MM)


def test_ring_carries_progress_for_the_renderer() -> None:
    element = dwell_ring_element("h1", charging(0.42))
    assert element is not None
    assert element.kind == "ring"
    assert element.style["progress"] == pytest.approx(0.42)
    assert element.style["complete"] is False


def test_activated_ring_is_marked_complete() -> None:
    state = DwellState(phase=DwellPhase.activated, target_id="file-a", progress=1.0, position_m=(0.1, 0.1))
    element = dwell_ring_element("h1", state)
    assert element is not None
    assert element.style["complete"] is True


def test_apply_adds_updates_and_removes_rings_to_match_states() -> None:
    scene = apply_dwell_rings(Scene(), {"left": charging(0.2), "right": charging(0.8)})
    assert {item.id for item in scene.elements} == {"dwell-ring-left", "dwell-ring-right"}

    scene = apply_dwell_rings(scene, {"left": charging(0.6)})
    assert {item.id for item in scene.elements} == {"dwell-ring-left"}
    assert scene.by_id["dwell-ring-left"].style["progress"] == pytest.approx(0.6)

    scene = apply_dwell_rings(scene, {})
    assert scene.elements == ()


def test_rings_do_not_disturb_other_scene_elements() -> None:
    from core.surface import RectMM, SceneElement

    base = Scene(
        elements=(
            SceneElement(id="file-a", kind="rect", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=100.0, h_mm=60.0)),
        )
    )
    result = apply_dwell_rings(base, {"left": charging(0.3)})
    assert "file-a" in result.by_id
    result = apply_dwell_rings(result, {})
    assert result.element_ids() == {"file-a"}


def test_ring_draws_above_content() -> None:
    element = dwell_ring_element("h1", charging(0.5))
    assert element is not None
    assert element.z >= 100


async def test_the_fast_loop_draws_the_ring_the_controller_is_charging() -> None:
    """The fast loop renders dwell state; it does not compute it.

    Written through the real controller rather than a hand-made `DwellState`, so the
    seam the fast loop reads (`dwell_states()`) is the one the perception loop writes.
    """
    from apps.spatial_server.context import ServerContext
    from apps.spatial_server.loops import fast_loop
    from core.projection.dwell_ring import RING_Z, ring_id
    from tests.test_phase3_projection import _folder, _rest

    context = ServerContext.create()
    controller = context.planar_interaction
    _rest(controller, 200.0, [_folder()])
    assert controller.dwell_state("hand-1").phase is DwellPhase.charging

    await fast_loop(context, iterations=2)

    scene = context.scene_store.scene
    ring = scene.by_id[ring_id("hand-1")]
    assert ring.kind == "ring"
    assert ring.z == RING_Z
    assert 0.1 < float(ring.style["progress"]) < 0.5
    # 0.15 of 1000 camera px through a 0.01 camera→desk scale is 1.5 m, so 1500 mm.
    assert ring.bounds.x_mm == pytest.approx(1500.0 - RING_DIAMETER_MM / 2)
    # And the pointer the fast loop already drew is still there beside it.
    assert "pointer" in scene.by_id

    controller.update([], _calibration(), (1000, 1000), [_folder()], t_ms=5000.0)
    await fast_loop(context, iterations=2)
    assert ring_id("hand-1") not in context.scene_store.scene.by_id


# --- Simulation-driven acceptance ------------------------------------------------
#
# The stage spec (§12) requires each stage's acceptance to be demonstrable in
# simulation before hardware. These drive the real controller with scripted
# trajectories: no camera, no browser, and no mocked interaction logic.


def _hand_from_tip(
    tip: Fingertip,
    calibration: PlanarCalibration,
    resolution: tuple[int, int] = (640, 480),
) -> HandState:
    """The `HandState` a detector would report for a fingertip at `tip`.

    Inverts the calibration rather than assuming its scale, so a change to the fixture
    cannot silently move the simulated finger off the element it is meant to rest on.
    Thumb far from index, so nothing here reads as a pinch.
    """
    desk_m = (tip.x_mm / MM_PER_M, tip.y_mm / MM_PER_M)
    camera_px = calibration.camera_to_desk().inverse().apply(desk_m)
    index_tip = (camera_px[0] / resolution[0], camera_px[1] / resolution[1])
    landmarks = {joint: (0.0, 0.0) for joint in REQUIRED_HAND_JOINTS}
    landmarks.update(index_tip=index_tip, thumb_tip=(index_tip[0] + 0.5, index_tip[1] + 0.5))
    return HandState(id="hand-1", landmarks_2d=landmarks, confidence=0.95)


def _run(
    driver: SyntheticHandDriver,
    controller: PlanarInteractionController,
    elements: list[PlanarUIElement],
    calibration: PlanarCalibration,
    resolution: tuple[int, int] = (640, 480),
) -> list[Event]:
    """Feed a synthetic trajectory through the real controller."""
    emitted: list[Event] = []
    for frame in driver.frames():
        emitted.extend(
            controller.update(
                [_hand_from_tip(frame, calibration, resolution)],
                calibration,
                resolution,
                elements,
                t_ms=frame.t_ms,
            )
        )
    return emitted


def _folder_element(draggable: bool = False) -> PlanarUIElement:
    return PlanarUIElement(
        id="folder",
        label="SOP",
        action="open_folder",
        bounds_m=(0.2, 0.1, 0.1, 0.08),
        draggable=draggable,
    )


def test_acceptance_resting_a_finger_on_a_folder_opens_it() -> None:
    controller = PlanarInteractionController(EventBus(), dwell_ms=700.0)
    driver = SyntheticHandDriver.dwell(at=(250.0, 140.0), duration_ms=900.0, hz=60.0, jitter_mm=3.0)

    events = _run(driver, controller, [_folder_element()], _calibration())

    clicks = [event for event in events if event.type == EventType.pointer_click]
    assert len(clicks) == 1
    assert clicks[0].payload["action"] == "open_folder"


def test_acceptance_withdrawing_cancels_without_activating() -> None:
    controller = PlanarInteractionController(EventBus(), dwell_ms=700.0)
    driver = SyntheticHandDriver.withdraw(
        at=(250.0, 140.0), hold_ms=400.0, retreat_to=(600.0, 400.0), retreat_ms=200.0, hz=60.0
    )

    events = _run(driver, controller, [_folder_element()], _calibration())

    types = [event.type for event in events]
    assert EventType.pointer_click not in types
    # The charge was shown before it was abandoned: without this the test would also
    # pass on a controller that never noticed the finger.
    assert EventType.pointer_dwell_progress in types
    assert EventType.pointer_leave in types


def test_acceptance_grazing_an_edge_does_not_flicker() -> None:
    controller = PlanarInteractionController(EventBus(), dwell_ms=700.0)
    driver = SyntheticHandDriver.edge_graze(
        edge_x_mm=300.0, y_mm=140.0, wobble_mm=0.5, duration_ms=1000.0, hz=60.0
    )

    events = _run(driver, controller, [_folder_element()], _calibration())

    enters = sum(1 for event in events if event.type == EventType.pointer_enter)
    leaves = sum(1 for event in events if event.type == EventType.pointer_leave)
    # Bounded from both sides. `enters <= 1` alone is satisfied by zero, which is what a
    # controller that never saw the hand at all would report: the test would then pass by
    # measuring nothing, which is the Stage 0 defect shape this stage is built to avoid.
    assert enters == 1
    assert leaves == 0
    assert sum(1 for event in events if event.type == EventType.pointer_dwell_progress) > 0


def test_acceptance_dwell_then_move_drags_the_element() -> None:
    controller = PlanarInteractionController(EventBus(), dwell_ms=300.0)
    elements = [_folder_element(draggable=True)]
    calibration = _calibration()
    hold = SyntheticHandDriver.dwell(at=(250.0, 140.0), duration_ms=400.0, hz=60.0, jitter_mm=1.0)
    slide = SyntheticHandDriver.line(
        start=(250.0, 140.0), end=(280.0, 140.0), duration_ms=200.0, hz=60.0, clock=SimClock(400.0)
    )

    events = _run(hold, controller, elements, calibration)
    events += _run(slide, controller, elements, calibration)

    types = [event.type for event in events]
    assert EventType.pointer_down in types
    assert EventType.pointer_drag in types


def test_touch_path_does_not_import_ai() -> None:
    """Spec principle: touch never waits for the AI."""
    import subprocess

    result = subprocess.run(
        ["grep", "-rn", "-E", r"^\s*(from|import)\s+(ai|providers)\b",
         "core/interaction", "core/surface", "core/projection/dwell_ring.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout == "", f"touch path imports the AI layer:\n{result.stdout}"
