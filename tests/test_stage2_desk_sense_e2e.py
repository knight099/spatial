"""Stage 2 acceptance: a cold desk becomes a desk that knows where it can draw.

Every test here goes through `DeskSenseService` or the HTTP surface rather than the
individual modules, because the thing being checked is that the parts still agree
once they are wired together.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from numpy.typing import NDArray

from core.calibration.persistence import PlanarCalibrationRepository
from core.config import settings
from core.desk_sense.autocal import AutoCalibrator
from core.desk_sense.models import Occupancy, ScaleSource
from core.desk_sense.placement import PlacementRequest
from core.desk_sense.service import DeskSenseService
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.simulation.desk import VirtualDesk
from core.world.timeline import EventKind, Timeline

DESK = (1.2, 0.7)
CAMERA = (640, 480)
PROJECTOR = (1280, 720)
LIT: NDArray[np.uint8] = np.full((PROJECTOR[1], PROJECTOR[0]), 255, dtype=np.uint8)
DARK: NDArray[np.uint8] = np.zeros((PROJECTOR[1], PROJECTOR[0]), dtype=np.uint8)


@pytest.fixture(autouse=True)
def isolated_calibration_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API tests calibrate a real `ServerContext`, whose repository is built from
    `settings.calibration_directory`. Left alone it would write `configs/calibration`
    in the working tree, and the next app to start would load that calibration and
    derive a warp — which is how a passing suite starts asserting a warp of `None`
    against a desk it never calibrated."""
    monkeypatch.setattr(settings, "calibration_directory", tmp_path)


@pytest.fixture
def timeline() -> Timeline:
    return Timeline()


@pytest.fixture
def service(tmp_path: Path, timeline: Timeline) -> DeskSenseService:
    return DeskSenseService(
        AutoCalibrator(),
        PlanarCalibrationRepository(tmp_path),
        desk_id="virtual",
        camera_id="cam-1",
        projector_id="proj-1",
        camera_size=CAMERA,
        projector_size=PROJECTOR,
        desk_size_m=DESK,
        timeline=timeline,
    )


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


def capture_from(virtual: VirtualDesk) -> Callable[[NDArray[np.uint8]], NDArray[np.uint8]]:
    def capture(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return virtual.render_camera(frame)

    return capture


def test_cold_desk_becomes_usable_in_one_calibration_pass(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    state = service.calibrate(capture_from(virtual))
    assert 0.0 < state.accuracy.p95_mm < 5.0
    assert state.scale_source is ScaleSource.assumed
    assert state.needs_recalibration is False
    # The pass really observed blobs; a calibrator that fitted nothing would report zero.
    assert service.last_observation_count >= 8


def test_calibration_is_persisted_and_reloadable(
    service: DeskSenseService, virtual: VirtualDesk, tmp_path: Path
) -> None:
    state = service.calibrate(capture_from(virtual))
    reloaded = PlanarCalibrationRepository(tmp_path).load(state.calibration_id)
    assert reloaded.desk_id == "virtual"
    assert reloaded.id == state.calibration_id


def test_one_measurement_upgrades_the_scale_source(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    service.calibrate(capture_from(virtual))
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    state = service.set_scale_from_measurement(
        observed_span_m=DESK[0] - 0.10,
        reference_points_camera=(
            desk_to_camera.apply((0.05, DESK[1] / 2)),
            desk_to_camera.apply((DESK[0] - 0.05, DESK[1] / 2)),
        ),
    )
    assert state.scale_source is ScaleSource.spoken_measurement
    assert state.accuracy.is_sufficient_for(20.0) is True
    # And the desk it now believes in is close to the truth, not merely re-labelled.
    assert abs(service.desk_size_m[0] - DESK[0]) < 0.05


def test_object_placed_on_the_desk_makes_layout_move(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    service.calibrate(capture_from(virtual))
    for step in range(40):
        service.observe(virtual.render_camera(LIT), LIT, [], t_s=step * 0.1)
    clear = service.place_panel(PlacementRequest("sop", (0.2, 0.2), (0.2, 0.2)))
    assert clear.honoured_preference is True
    assert clear.bounds_m == (0.2, 0.2, 0.2, 0.2)

    for step in range(40):
        service.observe(
            virtual.render_camera(LIT, objects=[(0.18, 0.18, 0.25, 0.25)]),
            LIT,
            [],
            t_s=4.0 + step * 0.1,
        )
    moved = service.place_panel(PlacementRequest("sop", (0.2, 0.2), (0.2, 0.2)))
    assert moved.honoured_preference is False
    assert moved.bounds_m is not None
    assert moved.bounds_m != (0.2, 0.2, 0.2, 0.2)


def hand_at(virtual: VirtualDesk, desk_point_m: tuple[float, float]) -> HandState:
    """A hand whose every joint sits on one spot of the desk, in camera-normalized units."""
    desk_to_camera = virtual.truth_camera_to_desk.inverse()
    pixel_x, pixel_y = desk_to_camera.apply(desk_point_m)
    normalized = (pixel_x / CAMERA[0], pixel_y / CAMERA[1])
    return HandState(
        id="hand-1",
        landmarks_2d={joint: normalized for joint in REQUIRED_HAND_JOINTS},
        palm_position_2d=normalized,
        confidence=0.9,
    )


def test_a_hand_over_the_desk_reserves_nothing(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    """A hand is not clutter. Spec §4.3: the space under a hand goes `unknown` and never
    `occupied`, so reaching across the desk cannot reserve the space you reached over —
    and the desk goes back to `free` once the hand leaves, without a settling penalty."""
    service.calibrate(capture_from(virtual))
    for step in range(40):
        service.observe(virtual.render_camera(LIT), LIT, [], t_s=step * 0.1)
    before = service.place_panel(PlacementRequest("sop", (0.2, 0.2), (0.2, 0.2)))
    assert before.bounds_m == (0.2, 0.2, 0.2, 0.2)

    hand = hand_at(virtual, (0.32, 0.32))
    covered = service.observe(
        virtual.render_camera(LIT, hands=[(0.18, 0.18, 0.25, 0.25)]), LIT, [hand], t_s=4.0
    )
    for step in range(1, 20):
        covered = service.observe(
            virtual.render_camera(LIT, hands=[(0.18, 0.18, 0.25, 0.25)]),
            LIT,
            [hand],
            t_s=4.0 + step * 0.1,
        )
    under_hand = [
        region for region in covered.regions if region.contains((0.32, 0.32))
    ]
    assert len(under_hand) == 1
    assert under_hand[0].occupancy is Occupancy.unknown
    assert not any(region.occupancy is Occupancy.occupied for region in covered.regions)

    for step in range(20):
        after_state = service.observe(virtual.render_camera(LIT), LIT, [], t_s=6.0 + step * 0.1)
    assert all(region.occupancy is Occupancy.free for region in after_state.regions)
    after = service.place_panel(PlacementRequest("sop", (0.2, 0.2), (0.2, 0.2)))
    assert after.bounds_m == before.bounds_m
    assert after.honoured_preference is True


def test_moving_the_camera_flags_recalibration(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    """`move_camera`, not `shift`: shifting the desk frame moves the camera and the
    projector's idea of the desk together, which leaves camera↔projector agreement
    intact and so is exactly the change drift detection should *not* fire on."""
    service.calibrate(capture_from(virtual))
    steady = service.check_drift(capture_from(virtual))
    moved = service.check_drift(capture_from(virtual.move_camera(dx_px=26.0, dy_px=14.0)))
    assert steady.needs_recalibration is False
    assert steady.drift_score < moved.drift_score
    assert moved.needs_recalibration is True


def test_state_reports_unknown_where_the_projector_cannot_reach(
    service: DeskSenseService, virtual: VirtualDesk
) -> None:
    service.calibrate(capture_from(virtual))
    state = service.observe(virtual.render_camera(DARK), DARK, [], t_s=0.0)
    for step in range(1, 30):
        state = service.observe(virtual.render_camera(DARK), DARK, [], t_s=step * 0.1)
    unknown = [region for region in state.regions if region.occupancy is Occupancy.unknown]
    assert len(unknown) == len(state.regions)
    assert len(state.regions) > 8
    # Unknown is never spent: nothing can be placed on a desk nobody can see.
    assert service.place_panel(PlacementRequest("sop", (0.2, 0.2), (0.2, 0.2))).bounds_m is None


def test_occupancy_transitions_reach_the_timeline_and_a_still_desk_adds_nothing(
    service: DeskSenseService, virtual: VirtualDesk, timeline: Timeline
) -> None:
    """Spec §2.5 through §7.2: the region's story must be readable afterwards, and a
    frame in which nothing changed must not spend a slot in the window."""
    service.calibrate(capture_from(virtual))
    for step in range(40):
        service.observe(virtual.render_camera(LIT), LIT, [], t_s=step * 0.1)
    settled = len(timeline)
    for step in range(20):
        service.observe(virtual.render_camera(LIT), LIT, [], t_s=4.0 + step * 0.1)
    assert len(timeline) == settled, "an unchanged desk appended events"

    for step in range(40):
        service.observe(
            virtual.render_camera(LIT, objects=[(0.18, 0.18, 0.25, 0.25)]),
            LIT,
            [],
            t_s=6.0 + step * 0.1,
        )
    occupied = timeline.of_kind(EventKind.region_occupied)
    assert len(occupied) > 0
    region_id = occupied[0].region_id
    assert region_id is not None
    story = [event.kind for event in timeline.for_region(region_id, since_s=0.0)]
    assert EventKind.region_released in story
    assert story.index(EventKind.region_released) < story.index(EventKind.region_occupied)


@pytest.mark.asyncio
async def test_api_exposes_calibrate_scale_state_and_dwell(virtual: VirtualDesk) -> None:
    from apps.spatial_server.app import create_app

    app = create_app()
    context = app.state.context
    context.desk_capture = capture_from(virtual)
    context.desk_sense.desk_id = "virtual"
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Uncalibrated, the state route says so rather than inventing an empty desk.
        assert (await client.get("/api/desk/state")).status_code == 409

        calibrate = await client.post("/api/desk/calibrate")
        assert calibrate.status_code == 200
        body = calibrate.json()
        assert 0.0 < body["accuracy"]["p95_mm"] < 5.0
        assert body["observation_count"] >= 8
        assert body["rejected_count"] < body["observation_count"]

        state = await client.get("/api/desk/state")
        assert state.status_code == 200
        assert state.json()["desk_id"] == "virtual"
        assert state.json()["scale_source"] == "assumed"

        desk_to_camera = virtual.truth_camera_to_desk.inverse()
        scale = await client.post(
            "/api/desk/scale",
            json={
                "observed_span_m": DESK[0] - 0.10,
                "reference_points_camera": [
                    list(desk_to_camera.apply((0.05, DESK[1] / 2))),
                    list(desk_to_camera.apply((DESK[0] - 0.05, DESK[1] / 2))),
                ],
            },
        )
        assert scale.status_code == 200
        assert scale.json()["scale_source"] == "spoken_measurement"

        dwell = await client.post("/api/desk/dwell", json={"dwell_ms": 420.0})
        assert dwell.status_code == 200
        assert dwell.json()["dwell_ms"] == 420.0
        # Untouched fields keep their configured value rather than resetting to a default.
        assert dwell.json()["release_ms"] > 0.0
        assert context.planar_interaction.dwell_state("nobody").progress == 0.0


@pytest.mark.asyncio
async def test_calibrating_without_a_camera_says_so(virtual: VirtualDesk) -> None:
    """503, not a stack trace and not a guess: a desk with no capture seam cannot flash
    a pattern, and the person standing at it needs to be told that in words."""
    from apps.spatial_server.app import create_app

    app = create_app()
    assert app.state.context.desk_capture is None
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/desk/calibrate")
    assert response.status_code == 503
    assert response.json()["detail"] == "No camera or projector is available."


def test_desk_sense_never_imports_the_ai_layer() -> None:
    result = subprocess.run(
        ["grep", "-rn", "-E", r"^\s*(from|import)\s+(ai|providers)\b", "core/desk_sense"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout == "", f"Desk Sense imports the AI layer:\n{result.stdout}"


def test_every_camera_inference_goes_through_normalization() -> None:
    """Spec §4.4: no module may difference raw camera frames."""
    result = subprocess.run(
        ["grep", "-rln", "cv2.absdiff", "core/desk_sense"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout == "", "raw frame differencing found in Desk Sense; use ProjectorNormalizer"
