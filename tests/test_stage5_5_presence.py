"""Stage 5.5 Task 3: presence, absence and counting, on a rendered desk.

Every frame here comes from `VirtualDesk` through `ProjectorNormalizer`, so the verifiers are
exercised against real pixels with a real trapezoid rather than against arrays hand-built to
agree with them. Three claims are worth more than the rest:

- **Area is not identity.** A 15 x 60 mm part covers exactly the same 900 mm² as the 30 x 30
  gasket that belongs there, and it must not pass.
- **Absence is not the negation of presence.** The two verifiers are run over the same three
  frames and their outcomes are compared as a pair: in the middle band both refuse.
- **Two touching bolts are not a count of one.** The blob is twice a bolt's area, and the
  honest answer is `UNCERTAIN` — the one that would be a silent, confident lie.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.normalize import NormalizedFrame, ProjectorNormalizer
from core.desk_sense.occupancy import OccupancyGrid
from core.guidance.catalogue import PartCatalogue
from core.guidance.markers import MarkerDetection, MarkerDetector
from core.guidance.models import ExpectedObservation, Part
from core.interaction.models import REQUIRED_HAND_JOINTS, HandState
from core.simulation.desk import BoundsM, PrintedPatch, VirtualDesk
from core.surface.scene import RectMM
from core.verify.base import EvidenceRecorder, VerificationContext, Verifier
from core.verify.counting import SINGLE_HIGH, SINGLE_LOW, CountVerifier
from core.verify.imaging import NOISE_FRACTION
from core.verify.models import MachineDecider, Outcome, ScanResult, UncertainReason
from core.verify.presence import (
    ABSENT_COVERAGE,
    EXTENT_TOLERANCE,
    PRESENT_COVERAGE,
    AbsenceVerifier,
    PresenceVerifier,
)
from tests.test_stage5_5_base import RecordingEvidence
from tests.test_stage5_markers import (
    CAMERA,
    DESK,
    MARKER_ID,
    MARKER_PART,
    PLAIN_PART,
    PROJECTOR,
    calibration_for,
    patch_at,
    white,
)

BOLT = Part(
    id="bolt",
    number="A-3",
    name="M6 bolt",
    outline_mm=((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)),
    nominal_size_mm=(20.0, 20.0),
)

NOW_S = 500.0
P95_MM = 1.5

# The stem's own footprint, in millimetres of desk and in metres of the same desk. Written
# once and derived, so a frame and the region it is judged against cannot drift apart.
STEM_REGION = RectMM(x_mm=300.0, y_mm=250.0, w_mm=40.0, h_mm=25.0)

# Deliberately larger than the gasket, so a part of the wrong shape but the right area fits
# inside it and the extent check is the only thing that can refuse.
GASKET_REGION = RectMM(x_mm=500.0, y_mm=300.0, w_mm=70.0, h_mm=70.0)
GASKET_RIGHT: BoundsM = (0.520, 0.320, 0.030, 0.030)
GASKET_WRONG: BoundsM = (0.5225, 0.305, 0.015, 0.060)

MARKER_REGION = RectMM(x_mm=200.0, y_mm=400.0, w_mm=100.0, h_mm=100.0)
MARKER_PATCH_ORIGIN = (0.208, 0.408)

BOLT_REGION = RectMM(x_mm=600.0, y_mm=150.0, w_mm=180.0, h_mm=40.0)
BOLT_XS = (0.610, 0.650, 0.690, 0.730)


def rect_to_bounds(region: RectMM) -> BoundsM:
    return (
        region.x_mm / 1000.0,
        region.y_mm / 1000.0,
        region.w_mm / 1000.0,
        region.h_mm / 1000.0,
    )


def bolts(count: int, *, touching: bool = False) -> tuple[BoundsM, ...]:
    step = 0.020 if touching else 0.040
    return tuple(
        (0.610 + index * step, 0.160, 0.020, 0.020) for index in range(count)
    )


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    return calibration_for(virtual, calibration_id="cal-verify")


@pytest.fixture
def catalogue() -> PartCatalogue:
    return PartCatalogue(
        {MARKER_PART.id: MARKER_PART, PLAIN_PART.id: PLAIN_PART, BOLT.id: BOLT}
    )


def render(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    *,
    objects: Sequence[BoundsM] = (),
    hands: Sequence[BoundsM] = (),
    printed: Sequence[PrintedPatch] = (),
) -> NormalizedFrame:
    lit: NDArray[np.uint8] = white(PROJECTOR)
    camera_frame = virtual.render_camera(lit, objects=objects, hands=hands, printed=printed)
    return ProjectorNormalizer(calibration, CAMERA).normalize(camera_frame, lit)


def desk_state(
    *,
    regions: Sequence[SurfaceRegion] | None = None,
    p95_mm: float = P95_MM,
) -> DeskSenseState:
    whole = SurfaceRegion(
        id="whole-desk",
        bounds_m=(0.0, 0.0, DESK[0], DESK[1]),
        occupancy=Occupancy.free,
        legibility=0.9,
    )
    return DeskSenseState(
        desk_id="virtual",
        calibration_id="cal-verify",
        accuracy=CalibrationAccuracy(
            rms_mm=p95_mm / 2.0, p95_mm=p95_mm, inlier_count=40, sample_count=44
        ),
        scale_source=ScaleSource.charuco,
        regions=(whole,) if regions is None else tuple(regions),
    )


def context(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    catalogue: PartCatalogue,
    *,
    objects: Sequence[BoundsM] = (),
    hands: Sequence[BoundsM] = (),
    printed: Sequence[PrintedPatch] = (),
    detections: tuple[MarkerDetection, ...] = (),
    with_reference: bool = True,
    regions: Sequence[SurfaceRegion] | None = None,
    evidence: EvidenceRecorder | None = None,
    symbols: tuple[ScanResult, ...] = (),
) -> VerificationContext:
    reference = render(virtual, calibration)
    return VerificationContext(
        frame=render(virtual, calibration, objects=objects, hands=hands, printed=printed),
        reference=reference if with_reference else None,
        desk_state=desk_state(regions=regions),
        calibration=calibration,
        detections=detections,
        catalogue=catalogue,
        evidence=RecordingEvidence() if evidence is None else evidence,
        now_s=NOW_S,
        symbols=symbols,
    )


def expect_present(part_id: str, region: RectMM) -> ExpectedObservation:
    return ExpectedObservation(kind="part_present", part_id=part_id, region_mm=region)


def expect_absent(part_id: str, region: RectMM) -> ExpectedObservation:
    return ExpectedObservation(kind="part_absent", part_id=part_id, region_mm=region)


def expect_count(part_id: str, region: RectMM, target: float) -> ExpectedObservation:
    return ExpectedObservation(
        kind="count", part_id=part_id, region_mm=region, target=target
    )


def test_part_present_passes(virtual, calibration, catalogue) -> None:
    """The stem is exactly where the step said, so its own extent confirms it."""
    ctx = context(
        virtual, calibration, catalogue, objects=[rect_to_bounds(STEM_REGION)]
    )
    verdict = PresenceVerifier().verify(expect_present("stem", STEM_REGION), ctx)
    assert verdict.outcome is Outcome.PASS
    assert verdict.reason is None
    assert verdict.measurement is not None
    # A real measurement of coverage, not an initialiser: bounded above too, because a
    # coverage over about 1.6 would mean the region mask, not the part, was being measured.
    assert PRESENT_COVERAGE <= verdict.measurement.value < 1.6
    assert verdict.measurement.unit == "count"
    assert verdict.calibration_p95_mm == P95_MM
    assert verdict.decided_at_s == NOW_S


def test_part_absent_when_expected_present_fails(virtual, calibration, catalogue) -> None:
    """An empty region where the stem should be is a failure, and says how empty."""
    ctx = context(virtual, calibration, catalogue)
    verdict = PresenceVerifier().verify(expect_present("stem", STEM_REGION), ctx)
    assert verdict.outcome is Outcome.FAIL
    assert verdict.measurement is not None
    assert 0.0 <= verdict.measurement.value <= ABSENT_COVERAGE
    # A FAIL still names the picture it was read from.
    assert len(verdict.evidence_hash or "") == 64


def test_absence_is_not_the_negation_of_presence(virtual, calibration, catalogue) -> None:
    """`not PASS` must never become `the part is missing`.

    The two verifiers are run over the same three frames and compared as a pair. In the
    middle — a third of the footprint showing — both refuse, which is the case a single
    boolean verifier cannot represent at all.
    """
    partial: BoundsM = (0.300, 0.250, 0.012, 0.025)  # 300 mm² of a 1000 mm² footprint
    frames: dict[str, Sequence[BoundsM]] = {
        "empty": (),
        "partial": (partial,),
        "full": (rect_to_bounds(STEM_REGION),),
    }
    outcomes: dict[str, tuple[Outcome, Outcome]] = {}
    for label, objects in frames.items():
        present = PresenceVerifier().verify(
            expect_present("stem", STEM_REGION),
            context(virtual, calibration, catalogue, objects=objects),
        )
        absent = AbsenceVerifier().verify(
            expect_absent("stem", STEM_REGION),
            context(virtual, calibration, catalogue, objects=objects),
        )
        outcomes[label] = (present.outcome, absent.outcome)

    assert outcomes["empty"] == (Outcome.FAIL, Outcome.PASS)
    assert outcomes["full"] == (Outcome.PASS, Outcome.FAIL)
    # The one that matters: neither verifier is the other's inverse.
    assert outcomes["partial"] == (Outcome.UNCERTAIN, Outcome.UNCERTAIN)
    assert ABSENT_COVERAGE < PRESENT_COVERAGE


def test_wrong_part_of_a_similar_size_is_not_a_pass(virtual, calibration, catalogue) -> None:
    """900 mm² of the wrong shape, in the right place, with no fiducial to name it."""
    wrong = PresenceVerifier().verify(
        expect_present("gasket", GASKET_REGION),
        context(virtual, calibration, catalogue, objects=[GASKET_WRONG]),
    )
    assert wrong.outcome is Outcome.UNCERTAIN
    assert wrong.reason is UncertainReason.ambiguous_observation
    # It really did see something of the right size — this is not a coverage failure in
    # disguise, which is the only way this assertion could pass for the wrong reason.
    assert wrong.measurement is not None
    assert wrong.measurement.value >= PRESENT_COVERAGE

    right = PresenceVerifier().verify(
        expect_present("gasket", GASKET_REGION),
        context(virtual, calibration, catalogue, objects=[GASKET_RIGHT]),
    )
    assert right.outcome is Outcome.PASS
    assert 0.0 < EXTENT_TOLERANCE < 1.0


def test_marker_confirmation_upgrades_a_borderline_presence(
    virtual, calibration, catalogue
) -> None:
    """The fiducial is the one signal on this desk that names a part.

    The printed patch is 84 mm square where the stem is 40 x 25, so nothing about its shape
    says "stem". Detected, it passes; with the detection withheld from an otherwise identical
    frame, it is `UNCERTAIN` — so the marker, and not the pixels, did the upgrading.
    """
    printed = [patch_at(MARKER_PATCH_ORIGIN)]
    frame = render(virtual, calibration, printed=printed)
    detections = MarkerDetector(calibration).detect(frame)
    assert [item.marker_id for item in detections] == [MARKER_ID]
    centre = detections[0].centre_mm
    assert MARKER_REGION.x_mm < centre[0] < MARKER_REGION.x_mm + MARKER_REGION.w_mm
    assert MARKER_REGION.y_mm < centre[1] < MARKER_REGION.y_mm + MARKER_REGION.h_mm

    confirmed = PresenceVerifier().verify(
        expect_present("stem", MARKER_REGION),
        context(
            virtual, calibration, catalogue, printed=printed, detections=tuple(detections)
        ),
    )
    assert confirmed.outcome is Outcome.PASS

    unconfirmed = PresenceVerifier().verify(
        expect_present("stem", MARKER_REGION),
        context(virtual, calibration, catalogue, printed=printed, detections=()),
    )
    assert unconfirmed.outcome is Outcome.UNCERTAIN
    assert unconfirmed.reason is UncertainReason.ambiguous_observation

    # And two things that must not confirm: another system's tag lying in the region, and
    # the part's own tag seen somewhere else on the desk entirely.
    stray = MarkerDetection(
        marker_id=MARKER_ID + 100,
        centre_mm=centre,
        corners_mm=detections[0].corners_mm,
        confidence=detections[0].confidence,
    )
    elsewhere = MarkerDetection(
        marker_id=MARKER_ID,
        centre_mm=(900.0, 600.0),
        corners_mm=((890.0, 590.0), (910.0, 590.0), (910.0, 610.0), (890.0, 610.0)),
        confidence=detections[0].confidence,
    )
    assert not (
        MARKER_REGION.x_mm <= elsewhere.centre_mm[0] <= MARKER_REGION.x_mm + MARKER_REGION.w_mm
    )
    for unhelpful in (stray, elsewhere):
        assert (
            PresenceVerifier()
            .verify(
                expect_present("stem", MARKER_REGION),
                context(
                    virtual,
                    calibration,
                    catalogue,
                    printed=printed,
                    detections=(unhelpful,),
                ),
            )
            .outcome
            is Outcome.UNCERTAIN
        ), unhelpful.marker_id


def hand_over(virtual: VirtualDesk, centre_m: tuple[float, float]) -> HandState:
    """A hand whose every joint sits on one spot of the desk, in camera-normalized units."""
    pixel_x, pixel_y = virtual.truth_camera_to_desk.inverse().apply(centre_m)
    normalized = (pixel_x / CAMERA[0], pixel_y / CAMERA[1])
    return HandState(
        id="hand-1",
        landmarks_2d={joint: normalized for joint in REQUIRED_HAND_JOINTS},
        palm_position_2d=normalized,
        confidence=0.9,
    )


def occupancy_regions(
    virtual: VirtualDesk,
    calibration: PlanarCalibration,
    *,
    objects: Sequence[BoundsM],
    hands: Sequence[BoundsM],
) -> tuple[SurfaceRegion, ...]:
    """Desk Sense's own answer about the desk, produced by the production grid."""
    grid = OccupancyGrid(calibration, DESK)
    grid.set_reference(render(virtual, calibration))
    hand_states = [
        hand_over(virtual, (x + w / 2.0, y + h / 2.0)) for x, y, w, h in hands
    ]
    frame = render(virtual, calibration, objects=objects, hands=hands)
    return grid.update(frame, hand_states, CAMERA, t_s=0.0)


def test_hand_in_the_region_returns_uncertain(virtual, calibration, catalogue) -> None:
    """A hand needs no verifier of its own: Desk Sense already froze those cells to unknown.

    So the refusal comes from the base class's `region_unknown` invariant over the state the
    real `OccupancyGrid` produced, not from a second hand mask inside `core/verify/`.
    """
    stem: BoundsM = rect_to_bounds(STEM_REGION)
    hand: BoundsM = (0.290, 0.240, 0.060, 0.050)
    regions = occupancy_regions(virtual, calibration, objects=[stem], hands=[hand])
    covering = [
        region
        for region in regions
        if region.overlaps((STEM_REGION.x_mm / 1000.0, STEM_REGION.y_mm / 1000.0, 0.04, 0.025))
    ]
    assert covering, "the grid produced no cell over the stem"
    assert all(region.occupancy is Occupancy.unknown for region in covering)

    verdict = PresenceVerifier().verify(
        expect_present("stem", STEM_REGION),
        context(
            virtual, calibration, catalogue, objects=[stem], hands=[hand], regions=regions
        ),
    )
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.region_unknown

    # The positive half: the same desk with the hand withdrawn is judged, and passes.
    clear = occupancy_regions(virtual, calibration, objects=[stem], hands=[])
    clear_covering = [
        region
        for region in clear
        if region.overlaps((STEM_REGION.x_mm / 1000.0, STEM_REGION.y_mm / 1000.0, 0.04, 0.025))
    ]
    assert clear_covering
    assert all(region.occupancy is not Occupancy.unknown for region in clear_covering)
    assert (
        PresenceVerifier()
        .verify(
            expect_present("stem", STEM_REGION),
            context(virtual, calibration, catalogue, objects=[stem], regions=clear),
        )
        .outcome
        is Outcome.PASS
    )


def test_count_of_four_bolts_passes(virtual, calibration, catalogue) -> None:
    ctx = context(virtual, calibration, catalogue, objects=bolts(4))
    verdict = CountVerifier().verify(expect_count("bolt", BOLT_REGION, 4.0), ctx)
    assert verdict.outcome is Outcome.PASS
    assert verdict.measurement is not None
    assert verdict.measurement.value == 4.0
    assert verdict.measurement.target == 4.0
    assert verdict.measurement.unit == "count"


def test_count_of_three_when_four_expected_fails(virtual, calibration, catalogue) -> None:
    ctx = context(virtual, calibration, catalogue, objects=bolts(3))
    verdict = CountVerifier().verify(expect_count("bolt", BOLT_REGION, 4.0), ctx)
    assert verdict.outcome is Outcome.FAIL
    assert verdict.measurement is not None
    # The count it actually reached, not merely "not four": a verifier that returned 0 here
    # would be reporting an empty desk and would still be a FAIL.
    assert verdict.measurement.value == 3.0


def test_two_touching_bolts_return_uncertain_not_a_count_of_one(
    virtual, calibration, catalogue
) -> None:
    """The silent failure this verifier exists to refuse.

    Two bolts against each other are one connected blob of twice a bolt's area. Counting it
    as one would be a confident wrong number; the honest answer is that we cannot say.
    """
    verdict = CountVerifier().verify(
        expect_count("bolt", BOLT_REGION, 2.0),
        context(virtual, calibration, catalogue, objects=bolts(2, touching=True)),
    )
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.ambiguous_observation
    assert verdict.measurement is not None
    assert verdict.measurement.value < 2.0  # it never claimed to have counted them

    # The positive half: the same two bolts, apart, are counted and pass.
    separated = CountVerifier().verify(
        expect_count("bolt", BOLT_REGION, 2.0),
        context(virtual, calibration, catalogue, objects=bolts(2)),
    )
    assert separated.outcome is Outcome.PASS
    assert separated.measurement is not None
    assert separated.measurement.value == 2.0
    assert 0.0 < NOISE_FRACTION < SINGLE_LOW < 1.0 < SINGLE_HIGH


def test_nothing_is_judged_without_a_clear_desk_reference(
    virtual, calibration, catalogue
) -> None:
    """Before the first observation there is nothing to compare against, so we say so."""
    cases: list[tuple[Verifier, ExpectedObservation]] = [
        (PresenceVerifier(), expect_present("stem", STEM_REGION)),
        (AbsenceVerifier(), expect_absent("stem", STEM_REGION)),
        (CountVerifier(), expect_count("bolt", BOLT_REGION, 4.0)),
    ]
    for verifier, expected in cases:
        verdict = verifier.verify(
            expected,
            context(
                virtual, calibration, catalogue, objects=bolts(4), with_reference=False
            ),
        )
        assert verdict.outcome is Outcome.UNCERTAIN, verifier.name
        assert verdict.reason is UncertainReason.sensor_unavailable, verifier.name


def test_every_verdict_names_the_evidence_hash(virtual, calibration, catalogue) -> None:
    """Including the ones a person will have to resolve."""
    recorder = RecordingEvidence()
    cases: list[tuple[Verifier, ExpectedObservation, Sequence[BoundsM]]] = [
        (PresenceVerifier(), expect_present("stem", STEM_REGION), [rect_to_bounds(STEM_REGION)]),
        (PresenceVerifier(), expect_present("stem", STEM_REGION), []),
        (AbsenceVerifier(), expect_absent("stem", STEM_REGION), []),
        (CountVerifier(), expect_count("bolt", BOLT_REGION, 4.0), bolts(4)),
        (CountVerifier(), expect_count("bolt", BOLT_REGION, 2.0), bolts(2, touching=True)),
    ]
    hashes = []
    for verifier, expected, objects in cases:
        verdict = verifier.verify(
            expected,
            context(
                virtual, calibration, catalogue, objects=objects, evidence=recorder
            ),
        )
        assert verdict.evidence_hash is not None
        assert re.fullmatch(r"[0-9a-f]{64}", verdict.evidence_hash), verdict.evidence_hash
        hashes.append(verdict.evidence_hash)

    assert len(recorder.calls) == len(cases) == 5
    # Different frames produce different evidence, so the hash is of what was seen rather
    # than of the region alone.
    assert len(set(hashes)) >= 3
    assert all(region is not None for region, _, _ in recorder.calls)
    assert {at_s for _, _, at_s in recorder.calls} == {NOW_S}


def test_verifier_versions_are_declared(virtual, calibration, catalogue) -> None:
    """A record made today must still name the logic that made it in a year.

    Each of the three declares its own name, version and kind — inheriting any of them from
    the base class would make two verifiers indistinguishable in a sealed record — and the
    verdict carries the *verifier's* name rather than a constant the base class chose, which
    is why the three names in the three verdicts have to be three different strings.
    """
    classes: list[type[Verifier]] = [PresenceVerifier, AbsenceVerifier, CountVerifier]
    assert len({klass.name for klass in classes}) == len(classes) == 3
    for klass in classes:
        for attribute in ("name", "version", "kind"):
            assert attribute in vars(klass), (klass, attribute)
        assert re.fullmatch(r"\d+\.\d+", klass.version), klass
        assert klass.kind in {"part_present", "part_absent", "count"}

    cases: list[tuple[Verifier, ExpectedObservation, Sequence[BoundsM]]] = [
        (PresenceVerifier(), expect_present("stem", STEM_REGION), [rect_to_bounds(STEM_REGION)]),
        (AbsenceVerifier(), expect_absent("stem", STEM_REGION), []),
        (CountVerifier(), expect_count("bolt", BOLT_REGION, 4.0), bolts(4)),
    ]
    named = []
    for verifier, expected, objects in cases:
        verdict = verifier.verify(
            expected, context(virtual, calibration, catalogue, objects=objects)
        )
        assert isinstance(verdict.decider, MachineDecider)
        assert verdict.decider.verifier == verifier.name, verifier
        assert verdict.decider.version == verifier.version, verifier
        named.append(verdict.decider.verifier)
    assert len(set(named)) == 3, named
