"""Stage 5.5 Task 4: a length in millimetres, a step no machine may pass, and no default.

The measured thing here is a bar printed on the virtual desk rather than a block sitting on
it, because a printed patch can be rotated and a simulated object cannot — and rotation is
the point. Four claims carry the file:

- **The number is millimetres of desk, not pixels.** The same pixels under a calibration
  that believes the desk is half its size read half as long, and the test asserts the ratio.
- **The number is the part's own length.** A 60 x 10 mm bar at 45° measures 60 mm, not the
  49 mm its camera-aligned bounding box would give.
- **A tolerance the desk cannot resolve is not judged.** 1 mm against a 2 mm p95 is
  `UNCERTAIN(insufficient_calibration_accuracy)`, and the same frame with a 4 mm tolerance
  is judged — so it is the tolerance, not the picture, that caused the refusal.
- **`operator_confirm` never machine-passes**, and an unregistered kind raises instead of
  falling back to something that would record a `PASS` for a check that never ran.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import get_args

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.guidance.catalogue import PartCatalogue
from core.guidance.models import ExpectedObservation, ObservationKind
from core.simulation.desk import DESK_ALBEDO, PrintedPatch, VirtualDesk
from core.surface.scene import RectMM
from core.verify.base import Verifier
from core.verify.confirm import OperatorConfirmVerifier
from core.verify.imaging import NOISE_FRACTION, component_areas_mm2, observe_region
from core.verify.measurement import MeasurementVerifier
from core.verify.models import MachineDecider, Outcome, UncertainReason
from core.verify.registry import (
    PENDING_KINDS,
    VERIFIERS,
    UnknownObservationKind,
    verifier_for,
)
from tests.test_stage5_5_presence import NOW_S, context, desk_state, render
from tests.test_stage5_markers import CAMERA, DESK, PROJECTOR, calibration_for

# The bar, and the square of desk it is printed on. The region is the whole patch, so the
# measurement has room to be wrong in either direction.
BAR_LONG_MM = 60.0
BAR_SHORT_MM = 10.0
PATCH_MM = 100.0
PATCH_ORIGIN_M = (0.30, 0.40)
BAR_REGION = RectMM(
    x_mm=PATCH_ORIGIN_M[0] * 1000.0,
    y_mm=PATCH_ORIGIN_M[1] * 1000.0,
    w_mm=PATCH_MM,
    h_mm=PATCH_MM,
)
PIXELS_PER_MM = 4.0

# A smudge, printed near the patch's top-left corner: smaller than the bar, and labelled
# before it. Below `NOISE_FRACTION` of the 60 mm target, so it is not a thing to measure.
SPECK_MM = 8.0
SPECK_ORIGIN_MM = 10.0

# How far a measurement of a printed edge may sit from the truth: the printed patch is
# resampled twice (into the camera, then into the normalized frame) and the deviation mask
# has a soft edge, so a millimetre or two is physics rather than a bug. Small enough that a
# bounding-box measurement of the 45° bar (about 49 mm) is nowhere near passing.
MEASUREMENT_SLACK_MM = 2.5

# A tolerance the desk can resolve, and one it cannot: `CalibrationAccuracy.is_sufficient_for`
# wants at least twice the 1.5 mm p95 this desk reports.
RESOLVABLE_MM = 4.0
UNRESOLVABLE_MM = 1.0


def printed_bar(
    *,
    long_mm: float | None = BAR_LONG_MM,
    short_mm: float = BAR_SHORT_MM,
    angle_deg: float = 0.0,
    speck: bool = False,
) -> PrintedPatch:
    """A dark bar of known size and angle, printed on desk-coloured paper.

    The background is `DESK_ALBEDO` exactly, so the patch itself does not deviate from the
    empty desk — only the ink does. A white label would make the whole 100 mm square the
    thing being measured, which is a real hazard and not the one under test here.

    `speck` adds an 8 mm smudge near the patch's top-left corner. It matters because
    connected components are labelled in raster order, so the smudge is label 1 and the bar
    is label 2: a verifier that measured "the first component" instead of the biggest one
    would report the smudge. `long_mm=None` prints the smudge alone.
    """
    side = round(PATCH_MM * PIXELS_PER_MM)
    image = np.full((side, side), DESK_ALBEDO, dtype=np.uint8)
    if speck:
        start = round(SPECK_ORIGIN_MM * PIXELS_PER_MM)
        end = start + round(SPECK_MM * PIXELS_PER_MM)
        image[start:end, start:end] = 0
    if long_mm is not None:
        centre = (side / 2.0, side / 2.0)
        box = cv2.boxPoints(
            (centre, (long_mm * PIXELS_PER_MM, short_mm * PIXELS_PER_MM), angle_deg)
        )
        cv2.fillPoly(image, [box.round().astype(np.int32)], 0)
    patch: PrintedPatch = (
        (PATCH_ORIGIN_M[0], PATCH_ORIGIN_M[1], PATCH_MM / 1000.0, PATCH_MM / 1000.0),
        image,
    )
    return patch


def expect_measurement(
    *, target: float = BAR_LONG_MM, tolerance_mm: float = RESOLVABLE_MM
) -> ExpectedObservation:
    return ExpectedObservation(
        kind="measurement",
        target=target,
        tolerance_mm=tolerance_mm,
        region_mm=BAR_REGION,
    )


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    return calibration_for(virtual, calibration_id="cal-verify")


@pytest.fixture
def catalogue() -> PartCatalogue:
    return PartCatalogue({})


def measure(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    catalogue: PartCatalogue,
    *,
    printed: Sequence[PrintedPatch] = (),
    expected: ExpectedObservation | None = None,
) -> tuple[Outcome, float | None]:
    verdict = MeasurementVerifier().verify(
        expected if expected is not None else expect_measurement(),
        context(virtual, calibration, catalogue, printed=printed),
    )
    return (
        verdict.outcome,
        None if verdict.measurement is None else verdict.measurement.value,
    )


def test_measurement_inside_tolerance_passes(virtual, calibration, catalogue) -> None:
    outcome, value = measure(virtual, calibration, catalogue, printed=[printed_bar()])
    assert outcome is Outcome.PASS
    assert value is not None
    assert abs(value - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM


def test_measurement_outside_tolerance_fails(virtual, calibration, catalogue) -> None:
    """A bar 15 mm longer than the drawing, against a 4 mm tolerance."""
    longer = BAR_LONG_MM + 15.0
    outcome, value = measure(
        virtual, calibration, catalogue, printed=[printed_bar(long_mm=longer)]
    )
    assert outcome is Outcome.FAIL
    assert value is not None
    # The length it actually saw, not merely "not 60": a verifier reporting 0 mm would also
    # be a FAIL here and would be reporting an empty desk.
    assert abs(value - longer) <= MEASUREMENT_SLACK_MM


def test_measurement_records_the_value_even_on_a_pass(
    virtual, calibration, catalogue
) -> None:
    """"How close was it?" must be answerable from the record alone."""
    verdict = MeasurementVerifier().verify(
        expect_measurement(),
        context(virtual, calibration, catalogue, printed=[printed_bar()]),
    )
    assert verdict.outcome is Outcome.PASS
    assert verdict.measurement is not None
    assert verdict.measurement.unit == "mm"
    assert verdict.measurement.target == BAR_LONG_MM
    assert verdict.measurement.tolerance == RESOLVABLE_MM
    assert verdict.measurement.within_tolerance is True
    assert 0.0 < abs(verdict.measurement.value - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM
    assert isinstance(verdict.decider, MachineDecider)
    assert verdict.decider.verifier == "measurement"
    assert verdict.decided_at_s == NOW_S


def test_measurement_is_the_parts_own_length_not_its_bounding_box(
    virtual, calibration, catalogue
) -> None:
    """The same bar at 0° and at 45° must measure the same length.

    A camera-aligned bounding box of the rotated bar is about
    `(60 + 10) / sqrt(2)` = 49 mm on its long side, so a bounding-box measurement fails the
    tolerance while claiming a number — the worst of the available answers.
    """
    bounding_box_would_read = (BAR_LONG_MM + BAR_SHORT_MM) / math.sqrt(2.0)
    assert bounding_box_would_read < BAR_LONG_MM - 4.0 * MEASUREMENT_SLACK_MM

    lengths = {}
    for angle in (0.0, 45.0):
        outcome, value = measure(
            virtual, calibration, catalogue, printed=[printed_bar(angle_deg=angle)]
        )
        assert outcome is Outcome.PASS, angle
        assert value is not None
        lengths[angle] = value
    assert abs(lengths[0.0] - lengths[45.0]) <= MEASUREMENT_SLACK_MM
    assert abs(lengths[45.0] - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM


def test_measurement_just_outside_the_calibration_limit_is_uncertain_not_a_fail(
    virtual, calibration, catalogue
) -> None:
    """A FAIL we cannot substantiate is as damaging as a false PASS.

    Target 50 mm against a 60 mm bar: comfortably outside a 1 mm tolerance, and a desk with
    1.5 mm p95 error has no business saying so. With the tolerance widened on the identical
    frame it is judged — so the refusal came from the tolerance, not from the picture.
    """
    printed = [printed_bar()]
    refused, refused_value = measure(
        virtual,
        calibration,
        catalogue,
        printed=printed,
        expected=expect_measurement(target=50.0, tolerance_mm=UNRESOLVABLE_MM),
    )
    assert refused is Outcome.UNCERTAIN
    assert refused_value is None  # nothing was measured, so nothing is reported

    verdict = MeasurementVerifier().verify(
        expect_measurement(target=50.0, tolerance_mm=UNRESOLVABLE_MM),
        context(virtual, calibration, catalogue, printed=printed),
    )
    assert verdict.reason is UncertainReason.insufficient_calibration_accuracy

    judged, judged_value = measure(
        virtual,
        calibration,
        catalogue,
        printed=printed,
        expected=expect_measurement(target=50.0, tolerance_mm=RESOLVABLE_MM),
    )
    assert judged is Outcome.FAIL
    assert judged_value is not None
    assert abs(judged_value - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM
    # The rule itself, so this test cannot pass because both tolerances were resolvable.
    accuracy = desk_state().accuracy
    assert not accuracy.is_sufficient_for(UNRESOLVABLE_MM)
    assert accuracy.is_sufficient_for(RESOLVABLE_MM)


def test_nothing_to_measure_is_uncertain_not_a_zero_length(
    virtual, calibration, catalogue
) -> None:
    """An empty region has no length, and 0 mm is a confident answer about one."""
    outcome, value = measure(virtual, calibration, catalogue)
    assert outcome is Outcome.UNCERTAIN
    assert value is None
    verdict = MeasurementVerifier().verify(
        expect_measurement(), context(virtual, calibration, catalogue)
    )
    assert verdict.reason is UncertainReason.ambiguous_observation
    # A speck of sensor noise is below the floor; the bar is far above it.
    assert 0.0 < NOISE_FRACTION * BAR_LONG_MM < BAR_LONG_MM - MEASUREMENT_SLACK_MM


def test_measurement_uses_desk_millimetres_not_pixels(virtual, catalogue) -> None:
    """The same pixels, two calibrations: the millimetres follow the calibration.

    The second calibration is told the same four camera corners are a desk half the size, so
    every millimetre it reports is half of the first's. A verifier reporting pixel counts, or
    a fixed scale factor, would return the same number twice.
    """
    scale = 0.5
    claimed = [
        (0.0, 0.0),
        (DESK[0] * scale, 0.0),
        (DESK[0] * scale, DESK[1] * scale),
        (0.0, DESK[1] * scale),
    ]
    honest = calibration_for(virtual, calibration_id="cal-verify")
    shrunk = calibration_for(virtual, claimed, calibration_id="cal-verify")

    printed = [printed_bar()]
    values = []
    for calibration, factor in ((honest, 1.0), (shrunk, scale)):
        region = RectMM(
            x_mm=BAR_REGION.x_mm * factor,
            y_mm=BAR_REGION.y_mm * factor,
            w_mm=BAR_REGION.w_mm * factor,
            h_mm=BAR_REGION.h_mm * factor,
        )
        expected = ExpectedObservation(
            kind="measurement",
            target=BAR_LONG_MM * factor,
            tolerance_mm=RESOLVABLE_MM,
            region_mm=region,
        )
        verdict = MeasurementVerifier().verify(
            expected, context(virtual, calibration, catalogue, printed=printed)
        )
        assert verdict.measurement is not None, factor
        values.append(verdict.measurement.value)

    assert abs(values[0] - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM
    assert abs(values[1] - BAR_LONG_MM * scale) <= MEASUREMENT_SLACK_MM
    assert 0.45 < values[1] / values[0] < 0.55


def test_the_measured_thing_is_the_biggest_one_in_the_region(
    virtual, calibration, catalogue
) -> None:
    """A smudge in the corner is labelled first; the bar is still what gets measured."""
    outcome, value = measure(
        virtual, calibration, catalogue, printed=[printed_bar(speck=True)]
    )
    assert outcome is Outcome.PASS
    assert value is not None
    assert abs(value - BAR_LONG_MM) <= MEASUREMENT_SLACK_MM
    # The smudge really is there and really is smaller, so this is not a test of a frame
    # with one blob in it.
    assert SPECK_MM < BAR_LONG_MM
    areas = component_areas_mm2(
        observe_region(
            render(virtual, calibration, printed=[printed_bar(speck=True)]),
            render(virtual, calibration),
            calibration,
            BAR_REGION,
        )
    )
    assert len(areas) == 2, areas
    assert areas[0] > 4.0 * areas[1]


def test_a_smudge_alone_is_uncertain_not_a_short_measurement(
    virtual, calibration, catalogue
) -> None:
    """Below a fifth of the length being looked for, ink is not the thing being measured.

    Reporting the smudge's 8 mm would be a `FAIL` against a target of 60 — a confident
    number about something nobody asked to measure.
    """
    outcome, value = measure(
        virtual, calibration, catalogue, printed=[printed_bar(long_mm=None, speck=True)]
    )
    assert outcome is Outcome.UNCERTAIN
    assert value is None
    assert SPECK_MM < NOISE_FRACTION * BAR_LONG_MM


def test_operator_confirm_never_machine_passes(virtual, calibration, catalogue) -> None:
    """Including on a perfectly clear frame, and including with a region authored.

    A machine `PASS` here would be code signing a person's name: the only thing that can
    resolve this step is the operator path, which stamps an `OperatorDecider`.
    """
    verifier = OperatorConfirmVerifier()
    cases: list[ExpectedObservation] = [
        ExpectedObservation(kind="operator_confirm"),
        ExpectedObservation(kind="operator_confirm", region_mm=BAR_REGION),
        ExpectedObservation(kind="operator_confirm", part_id="stem"),
    ]
    frames: list[Sequence[PrintedPatch]] = [(), (printed_bar(),)]
    for expected in cases:
        for printed in frames:
            verdict = verifier.verify(
                expected, context(virtual, calibration, catalogue, printed=printed)
            )
            assert verdict.outcome is Outcome.UNCERTAIN, (expected, printed)
            assert verdict.reason is UncertainReason.not_yet_observed, expected
            # Still evidenced: a person resolving this needs to see what the desk saw.
            assert len(verdict.evidence_hash or "") == 64
            assert isinstance(verdict.decider, MachineDecider)
    assert verifier.requires_region is False


def test_registry_is_exhaustive_over_expected_observation_kinds() -> None:
    """Every kind a procedure may author is judged, or is named as not yet judged."""
    kinds = set(get_args(ObservationKind))
    assert len(kinds) == 7
    assert set(VERIFIERS) | PENDING_KINDS == kinds
    assert not set(VERIFIERS) & PENDING_KINDS
    # Task 8 closed `symbol_present` and Task 10 closed `state_transition`, so nothing a
    # procedure can author is left unjudged. This is the Stage 5.5 → 6A gate.
    assert PENDING_KINDS == frozenset()
    for kind, verifier in VERIFIERS.items():
        assert verifier.kind == kind
        # Stateless, which is what makes a module-level mapping of instances a constant
        # rather than shared mutable state.
        assert not vars(verifier), kind
    assert len({verifier.name for verifier in VERIFIERS.values()}) == len(VERIFIERS) == 7


def test_unknown_kind_raises_rather_than_defaulting() -> None:
    """A kind nobody judges must stop the step, not record a pass for a check never run."""
    for kind in ("torque_check", "", "PART_PRESENT", *sorted(PENDING_KINDS)):
        with pytest.raises(UnknownObservationKind):
            verifier_for(kind)
    # The positive half: every registered kind resolves, and to the right verifier.
    for kind in sorted(VERIFIERS):
        resolved: Verifier = verifier_for(kind)
        assert resolved.kind == kind


def test_a_measurement_frame_is_not_hand_built(virtual, calibration) -> None:
    """The bar really is on the rendered desk, so the tests above measure pixels.

    Without this, a normalization that returned an empty frame would make the `UNCERTAIN`
    cases above pass for the wrong reason.
    """
    empty = render(virtual, calibration)
    marked = render(virtual, calibration, printed=[printed_bar()])
    difference: NDArray[np.float64] = np.abs(marked.albedo - empty.albedo)
    changed = int((difference > 0.18).sum())
    # 600 mm² of bar over a 1.2 x 0.7 m desk seen by 1280 x 960 pixels is about 850 pixels.
    assert 400 < changed < 2000, changed
