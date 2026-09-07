"""Stage 11 Task 2: a screen has a place on the desk, and a basis for believing it.

Two traps this file is written against.

The first is the round trip. `px → mm → px` returning the point it started from is satisfied
perfectly by two functions that do nothing at all, and by any symmetric wrong transform if the
only point tested is the centre. So every round trip below asserts that the intermediate
millimetre point is a long way from the pixel point it came from — the transform really moved
something — and it runs over four corners plus an off-centre interior point, against a pose
whose quadrilateral is rotated rather than axis-aligned.

The second is the accuracy. A pose fitted through exactly four correspondences passes through
all four by construction and reports 0.0 mm, which reads as a perfect calibration. So the
measured adapter refuses fewer than five sightings, floors what it claims, and the simulation
test below asserts the residual from **both** sides.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from core.calibration.models import PlanarCalibration
from core.config import Settings
from core.do.untrusted import UntrustedSource, UntrustedText
from core.fusion.display import (
    DISPLAY_CORNERS,
    MAX_PROXIMITY_MM,
    MIN_CREDIBLE_ACCURACY_MM,
    MIN_MEASURED_SIGHTINGS,
    ConfiguredDisplays,
    DisplayPose,
    MalformedDisplayPose,
    PoseBasis,
    ScreenElementView,
    configured_displays,
    desk_mm_to_screen_px,
    measured_pose,
    proximity_link,
    screen_px_to_desk_mm,
)
from core.fusion.models import BASIS_CEILING, LinkBasis, UnlinkedReason
from core.geometry.frames import CoordinateFrame
from core.geometry.homography import PlanarHomography, Point2D
from core.simulation.desk import PrintedPatch, VirtualDesk
from tests.test_stage5_markers import (
    MARKER_MM,
    PATCH_MM,
    calibration_for,
    normalized,
    printed_marker,
    white,
)

REPO = Path(__file__).resolve().parent.parent
FUSION = REPO / "core" / "fusion"

DESK_M = (1.2, 0.7)
CAMERA = (1280, 960)
PROJECTOR = (1280, 720)

DISPLAY_ID = "display-1"
SIZE_PX = (1920, 1080)

#: A monitor lying on the desk, turned a few degrees. Not axis-aligned, deliberately: an
#: axis-aligned quad is recovered correctly by a plain scale, which is the wrong answer this
#: module must not be allowed to give.
TURNED_CORNERS_MM: tuple[Point2D, ...] = (
    (300.0, 150.0),
    (776.0, 190.0),
    (753.0, 456.0),
    (277.0, 416.0),
)

DESK_LABEL = UntrustedText(value="bracket", source=UntrustedSource.vision_model)
SCREEN_LABEL = UntrustedText(value="Row 12: BRK-4471", source=UntrustedSource.host_screen)

#: Where the fiducials are drawn on the screen, in that screen's own pixels. Five, so the
#: residual the fit reports is a residual.
FIDUCIAL_PX: tuple[Point2D, ...] = (
    (240.0, 240.0),
    (1680.0, 240.0),
    (1680.0, 840.0),
    (240.0, 840.0),
    (960.0, 540.0),
)
FIDUCIAL_IDS = (10, 11, 12, 13, 14)

#: The simulated screen, as a rectangle of desk: 480 x 270 mm at 4 px/mm, axis-aligned,
#: because the *camera* trapezoid is what makes the recovery projective here and the desk
#: simulator paints ink in desk metres.
SCREEN_ORIGIN_MM = (300.0, 180.0)
SCREEN_SIZE_MM = (480.0, 270.0)

#: What the simulated fit is allowed to be wrong by. Above `MIN_CREDIBLE_ACCURACY_MM` so the
#: floor is not what is being asserted, and below a marker's own ink width so a residual the
#: size of the fiducial cannot pass.
SIMULATED_ACCURACY_LIMIT_MM = MARKER_MM / 4


def a_pose(**overrides: object) -> DisplayPose:
    fields: dict[str, object] = {
        "display_id": DISPLAY_ID,
        "size_px": SIZE_PX,
        "corners_mm": TURNED_CORNERS_MM,
        "basis": PoseBasis.configured,
    }
    fields.update(overrides)
    return DisplayPose.model_validate(fields)


def python_files() -> list[Path]:
    return sorted(FUSION.rglob("*.py"))


def an_element(centre_px: Point2D, *, display_id: str = DISPLAY_ID) -> ScreenElementView:
    return ScreenElementView(
        handle="element-handle-3",
        display_id=display_id,
        centre_px=centre_px,
        label=SCREEN_LABEL,
    )


# --- The basis ----------------------------------------------------------------------------


def test_a_configured_pose_carries_no_accuracy() -> None:
    """`None` means unmeasured, and the measured branch is what proves that is not vacuous."""
    configured = a_pose()
    assert configured.basis is PoseBasis.configured
    assert configured.accuracy_mm is None
    assert configured.frame is CoordinateFrame.desk

    # A configured pose that claims an accuracy is refused: nobody measured it.
    with pytest.raises(ValidationError):
        a_pose(accuracy_mm=1.5)
    # And a measured pose with no accuracy is refused too, so neither direction can drift.
    with pytest.raises(ValidationError):
        a_pose(basis=PoseBasis.measured)

    # The paired positive: a measured pose reports a number, and the number is bounded above
    # zero and below a stated limit rather than merely present.
    measured = a_pose(basis=PoseBasis.measured, accuracy_mm=2.25)
    assert measured.accuracy_mm is not None
    assert 0.0 < measured.accuracy_mm < SIMULATED_ACCURACY_LIMIT_MM

    # An accuracy of exactly zero cannot be stated at all, whatever the basis.
    with pytest.raises(ValidationError):
        a_pose(basis=PoseBasis.measured, accuracy_mm=0.0)

    # Two bases, and neither of them is an absence: an unknown pose is `None`, not a third
    # member here.
    assert {member.value for member in PoseBasis} == {"configured", "measured"}


def test_a_pose_refuses_to_be_half_built() -> None:
    """Corner count, resolution and frame are all checked, and the good pose still builds."""
    with pytest.raises(ValidationError):
        a_pose(corners_mm=TURNED_CORNERS_MM[:3])
    with pytest.raises(ValidationError):
        a_pose(corners_mm=(*TURNED_CORNERS_MM, (400.0, 400.0)))
    with pytest.raises(ValidationError):
        a_pose(size_px=(0, 1080))
    with pytest.raises(ValidationError):
        a_pose(frame=CoordinateFrame.camera)
    assert len(a_pose().corners_mm) == DISPLAY_CORNERS

    # The two settings become poses here, and a display named in one and not the other is a
    # mistake somebody hears about rather than a station with silently missing geometry.
    flat = [value for corner in TURNED_CORNERS_MM for value in corner]
    adapter = configured_displays(
        sizes_px={DISPLAY_ID: list(SIZE_PX)}, corners_mm={DISPLAY_ID: flat}
    )
    built = adapter.pose_for(DISPLAY_ID)
    assert built is not None
    assert built.corners_mm == TURNED_CORNERS_MM
    assert built.basis is PoseBasis.configured
    assert adapter.pose_for("display-2") is None

    with pytest.raises(MalformedDisplayPose):
        configured_displays(sizes_px={DISPLAY_ID: list(SIZE_PX)}, corners_mm={})
    with pytest.raises(MalformedDisplayPose):
        configured_displays(sizes_px={}, corners_mm={DISPLAY_ID: flat})
    with pytest.raises(MalformedDisplayPose):
        configured_displays(sizes_px={DISPLAY_ID: [1920]}, corners_mm={DISPLAY_ID: flat})
    with pytest.raises(MalformedDisplayPose):
        configured_displays(sizes_px={DISPLAY_ID: list(SIZE_PX)}, corners_mm={DISPLAY_ID: flat[:6]})

    # And the settings that feed it default to nothing, so an unconfigured station has no pose
    # rather than a plausible one.
    settings = Settings()
    assert settings.fusion_enabled is False
    assert settings.fusion_display_size_px == {}
    assert settings.fusion_display_corners_mm == {}


# --- The geometry -------------------------------------------------------------------------


def test_a_round_trip_returns_the_point_it_started_from() -> None:
    """Four corners and an off-centre interior point, and the transform really moves them."""
    pose = a_pose()
    width_px, height_px = SIZE_PX
    probes: tuple[Point2D, ...] = (
        (0.0, 0.0),
        (float(width_px), 0.0),
        (float(width_px), float(height_px)),
        (0.0, float(height_px)),
        (float(width_px) * 0.31, float(height_px) * 0.73),
    )
    for point_px in probes:
        point_mm = screen_px_to_desk_mm(point_px, pose)
        # The paired positive that stops two no-op functions from passing this: a screen pixel
        # and a desk millimetre are nowhere near each other numerically on this display.
        assert np.hypot(point_mm[0] - point_px[0], point_mm[1] - point_px[1]) > 100.0
        # And the millimetre point is on the desk, not off in a frame of its own.
        assert 200.0 < point_mm[0] < 900.0, point_mm
        assert 100.0 < point_mm[1] < 500.0, point_mm

        returned = desk_mm_to_screen_px(point_mm, pose)
        error_px = float(np.hypot(returned[0] - point_px[0], returned[1] - point_px[1]))
        assert error_px < 1e-6, (point_px, returned)

    # The corners map to the stated corners, in order — so the pose is the quadrilateral the
    # operator described and not its bounding box.
    for corner_px, corner_mm in zip(probes[:DISPLAY_CORNERS], pose.corners_mm, strict=True):
        mapped = screen_px_to_desk_mm(corner_px, pose)
        assert np.hypot(mapped[0] - corner_mm[0], mapped[1] - corner_mm[1]) < 1e-6

    # `rect_mm` is the bounds and is bigger than the turned quad's own edge lengths imply, so
    # nothing is tempted to use it as the pose.
    bounds = pose.rect_mm
    assert bounds.w_mm > 476.0
    assert bounds.h_mm > 265.0


def test_no_second_homography_solver() -> None:
    """The one solver, read off the source: nothing here fits a transform on its own."""
    forbidden = ("findHomography", "getPerspectiveTransform", "lstsq", "pinv", "solve")
    offences: list[str] = []
    solver_uses: list[str] = []
    for path in python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                offences.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
            if isinstance(node, ast.Name) and node.id == "PlanarHomography":
                solver_uses.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = {alias.name for alias in node.names}
                module = getattr(node, "module", None) or ""
                assert "cv2" not in names and not module.startswith("cv2"), path.name
    assert offences == [], offences
    # The paired positive over the same walk: the package does fit homographies, through the
    # one solver, at more than one site.
    assert len(solver_uses) >= 2, solver_uses


def test_a_display_with_no_pose_produces_no_spatial_link() -> None:
    """Zero links and an enumerated reason, against a control that produces exactly one."""
    flat = [value for corner in TURNED_CORNERS_MM for value in corner]
    known = configured_displays(sizes_px={DISPLAY_ID: list(SIZE_PX)}, corners_mm={DISPLAY_ID: flat})
    nothing = ConfiguredDisplays({})

    # Where the element sits on the desk, so the control's object can be put beside it.
    pose = known.pose_for(DISPLAY_ID)
    assert pose is not None
    element_mm = screen_px_to_desk_mm((960.0, 540.0), pose)
    near_mm = (element_mm[0] + 40.0, element_mm[1] - 30.0)

    result = proximity_link(
        link_id="link-1",
        desk_object_id="object-7",
        desk_centre_mm=near_mm,
        desk_label=DESK_LABEL,
        element=an_element((960.0, 540.0)),
        geometry=nothing,
        now_s=12.0,
    )
    assert result.reason is UnlinkedReason.no_display_pose
    assert len(result.links) == 0

    # The control: the same object, the same element, a station that knows where its screen is.
    control = proximity_link(
        link_id="link-1",
        desk_object_id="object-7",
        desk_centre_mm=near_mm,
        desk_label=DESK_LABEL,
        element=an_element((960.0, 540.0)),
        geometry=known,
        now_s=12.0,
    )
    assert len(control.links) == 1
    made = control.links[0]
    assert made.basis is LinkBasis.spatial_proximity
    assert made.screen_element == "element-handle-3"
    assert made.observed_at_s == pytest.approx(12.0)
    # 50 mm apart out of 250 mm, scaled into the `spatial_proximity` band: the confidence is the
    # measured fall-off inside its ceiling and not a constant, and it cannot reach a serial's.
    assert 0.45 < made.confidence < 0.51
    assert made.confidence < BASIS_CEILING[LinkBasis.serial_match]

    # And an object right across the desk from the screen is `no_candidate`, which is a
    # different absence from `no_display_pose`: the geometry was there and said no.
    far = proximity_link(
        link_id="link-1",
        desk_object_id="object-7",
        desk_centre_mm=(element_mm[0] + MAX_PROXIMITY_MM + 10.0, element_mm[1]),
        desk_label=DESK_LABEL,
        element=an_element((960.0, 540.0)),
        geometry=known,
        now_s=12.0,
    )
    assert far.reason is UnlinkedReason.no_candidate
    assert len(far.links) == 0

    # A pose for another display does not answer for this one.
    other = proximity_link(
        link_id="link-1",
        desk_object_id="object-7",
        desk_centre_mm=near_mm,
        desk_label=DESK_LABEL,
        element=an_element((960.0, 540.0), display_id="display-2"),
        geometry=known,
        now_s=12.0,
    )
    assert other.reason is UnlinkedReason.no_display_pose


# --- The measured adapter, in simulation --------------------------------------------------


def screen_to_desk_truth() -> PlanarHomography:
    """Where the simulated screen's pixels land on the simulated desk, in millimetres."""
    width_px, height_px = SIZE_PX
    origin_x, origin_y = SCREEN_ORIGIN_MM
    width_mm, height_mm = SCREEN_SIZE_MM
    return PlanarHomography.from_correspondences(
        [
            (0.0, 0.0),
            (float(width_px), 0.0),
            (float(width_px), float(height_px)),
            (0.0, float(height_px)),
        ],
        [
            (origin_x, origin_y),
            (origin_x + width_mm, origin_y),
            (origin_x + width_mm, origin_y + height_mm),
            (origin_x, origin_y + height_mm),
        ],
        f"SCREEN_PIXEL:{DISPLAY_ID}",
        "DESK_MM",
    )


def truth_corners(truth: PlanarHomography) -> list[Point2D]:
    """The simulated screen's four corners, in desk millimetres, from the truth transform."""
    mapped = truth.apply_many(
        np.asarray(
            [
                (0.0, 0.0),
                (float(SIZE_PX[0]), 0.0),
                (float(SIZE_PX[0]), float(SIZE_PX[1])),
                (0.0, float(SIZE_PX[1])),
            ],
            dtype=np.float64,
        )
    )
    return [(float(x), float(y)) for x, y in mapped]


def fiducial_patches(truth: PlanarHomography) -> list[PrintedPatch]:
    """The five on-screen fiducials, as ink the simulated camera can actually see."""
    patches: list[PrintedPatch] = []
    for centre_px, marker_id in zip(FIDUCIAL_PX, FIDUCIAL_IDS, strict=True):
        centre_mm = truth.apply(centre_px)
        origin_m = (
            (centre_mm[0] - PATCH_MM / 2) / 1000.0,
            (centre_mm[1] - PATCH_MM / 2) / 1000.0,
        )
        size_m = PATCH_MM / 1000.0
        patches.append(((origin_m[0], origin_m[1], size_m, size_m), printed_marker(marker_id)))
    return patches


def sighted(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    projector_image: NDArray[np.uint8],
    patches: Sequence[PrintedPatch],
) -> list[tuple[Point2D, Point2D]]:
    """Detect the on-screen fiducials and pair each with the screen pixel it was drawn at."""
    from core.guidance.markers import MarkerDetector

    frame = normalized(virtual, calibration, projector_image, printed=list(patches))
    detections = {item.marker_id: item.centre_mm for item in MarkerDetector(calibration).detect(frame)}
    return [
        (centre_px, detections[marker_id])
        for centre_px, marker_id in zip(FIDUCIAL_PX, FIDUCIAL_IDS, strict=True)
        if marker_id in detections
    ]


def test_the_measured_adapter_is_exercised_in_simulation() -> None:
    """The fiducial path runs end to end here, and this is not an accuracy measurement.

    A simulator agreeing with itself proves the code runs and the arithmetic composes; it says
    nothing about how well a real camera reads a real monitor. The residual asserted below is
    the residual of a synthetic camera whose noise this file chose. Only a bench can say what
    the number is on hardware, and `docs/STATUS.md` says so.
    """
    virtual = VirtualDesk(DESK_M, CAMERA, PROJECTOR, noise_sigma=1.0)
    calibration = calibration_for(virtual, calibration_id="cal-display")
    truth = screen_to_desk_truth()
    sightings = sighted(virtual, calibration, white(PROJECTOR), fiducial_patches(truth))
    assert len(sightings) == len(FIDUCIAL_PX), len(sightings)

    pose = measured_pose(display_id=DISPLAY_ID, size_px=SIZE_PX, sightings=sightings)
    assert pose.basis is PoseBasis.measured
    assert pose.accuracy_mm is not None
    # And here is the floor doing its job, which is the most honest thing this test can say:
    # the fit's own residual against a simulated camera is *below* half a millimetre, so the
    # number reported is `MIN_CREDIBLE_ACCURACY_MM` rather than a measurement. A simulator
    # agreeing with itself does not earn a sub-millimetre claim about a monitor.
    assert pose.accuracy_mm == pytest.approx(MIN_CREDIBLE_ACCURACY_MM)

    # So the both-sided bound is asserted where a residual is real: one fiducial half under a
    # cable, sighted 8 mm from where it was drawn. The fit reports that disagreement, bounded
    # above the floor and below the fiducial's own ink.
    disturbed = list(sightings)
    centre_px, centre_mm = disturbed[-1]
    disturbed[-1] = (centre_px, (centre_mm[0] + 8.0, centre_mm[1] - 8.0))
    strained = measured_pose(display_id=DISPLAY_ID, size_px=SIZE_PX, sightings=disturbed)
    assert strained.accuracy_mm is not None
    assert MIN_CREDIBLE_ACCURACY_MM < strained.accuracy_mm < SIMULATED_ACCURACY_LIMIT_MM

    # And the recovered corners are the screen's real corners on the desk, within the same
    # order of error. The lower bound is what stops this reading as an assertion about zero.
    errors = [
        float(np.hypot(recovered[0] - expected[0], recovered[1] - expected[1]))
        for recovered, expected in zip(
            pose.corners_mm,
            truth_corners(truth),
            strict=True,
        )
    ]
    assert max(errors) < SIMULATED_ACCURACY_LIMIT_MM, errors
    assert max(errors) > 0.0, errors

    # Fewer than five sightings is refused rather than fitted: four would report 0.0 mm.
    with pytest.raises(MalformedDisplayPose):
        measured_pose(
            display_id=DISPLAY_ID, size_px=SIZE_PX, sightings=sightings[: MIN_MEASURED_SIGHTINGS - 1]
        )

    # The floor is real: a fit through exactly the points it was given still claims nothing
    # better than `MIN_CREDIBLE_ACCURACY_MM`.
    exact = measured_pose(
        display_id=DISPLAY_ID,
        size_px=SIZE_PX,
        sightings=[(point_px, truth.apply(point_px)) for point_px in FIDUCIAL_PX],
    )
    assert exact.accuracy_mm == pytest.approx(MIN_CREDIBLE_ACCURACY_MM)
