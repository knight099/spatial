"""Stage 5.5 Task 2: the four questions asked before any verifier looks at a frame.

The single most important test here is the first one: a tolerance tighter than the desk's
stated accuracy returns `UNCERTAIN(insufficient_calibration_accuracy)` **without the
observation code running at all**. Every `_observe` below raises, so a verdict that came back
at all proves the short-circuit rather than merely agreeing with it.

The builders in this module are the fixtures for the rest of Stage 5.5, which is why they are
here rather than duplicated per task: one desk, one calibration in which a camera pixel is a
desk millimetre, and one recorder that hashes what it was handed.
"""

from __future__ import annotations

import hashlib
import typing
from dataclasses import dataclass, field

import numpy as np
import pytest
from pydantic import ValidationError

from core.calibration.models import PlanarCalibration
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.normalize import NormalizedFrame
from core.do.identity import Role
from core.do.untrusted import UntrustedSource, UntrustedText
from core.guidance.catalogue import PartCatalogue
from core.guidance.markers import MarkerDetection
from core.guidance.models import ExpectedObservation, ObservationKind, Part
from core.surface.scene import RectMM
from core.verify.base import (
    RELIABLE_FRACTION_FLOOR,
    EvidenceRecorder,
    VerificationContext,
    Verifier,
    region_reliable_fraction,
)
from core.verify.evidence import canonical_window_bytes
from core.verify.models import (
    MachineDecider,
    Measurement,
    ObservationResult,
    OperatorDecider,
    Outcome,
    ScanResult,
    SymbolKind,
    UncertainReason,
    Verdict,
)
from core.world.timeline import Timeline, TimelineEvent

# One camera pixel is one desk millimetre, so a region in millimetres is the same rectangle
# in pixels and every assertion below can be read without doing arithmetic.
CAMERA_PX = (640, 480)
DESK_M = (0.640, 0.480)
MM_PER_PX = 1.0
P95_MM = 2.0
NOW_S = 100.0

PART = Part(
    id="stem",
    number="A-1",
    name="Valve stem",
    outline_mm=((0.0, 0.0), (40.0, 0.0), (40.0, 25.0), (0.0, 25.0)),
    nominal_size_mm=(40.0, 25.0),
    marker_id=7,
)
PLAIN_PART = Part(
    id="gasket",
    number="A-2",
    name="Gasket",
    outline_mm=((0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)),
    nominal_size_mm=(30.0, 30.0),
)
REGION = RectMM(x_mm=100.0, y_mm=100.0, w_mm=40.0, h_mm=25.0)


def calibration(desk_id: str = "desk-1", calibration_id: str = "cal-1") -> PlanarCalibration:
    """Camera pixels to desk metres at 1 mm per pixel, and an identity to the projector."""
    scale = MM_PER_PX / 1000.0
    return PlanarCalibration(
        id=calibration_id,
        camera_id="cam-1",
        desk_id=desk_id,
        projector_id="proj-1",
        camera_to_desk_matrix=[[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.001,
        desk_to_projector_error_px=0.5,
    )


def frame(*, reliable: bool = True, albedo: float = 0.4) -> NormalizedFrame:
    shape = (CAMERA_PX[1], CAMERA_PX[0])
    return NormalizedFrame(
        albedo=np.full(shape, albedo, dtype=np.float64),
        reliable=np.full(shape, reliable, dtype=np.bool_),
        illumination=np.full(shape, 0.5, dtype=np.float64),
    )


def desk_state(
    *,
    p95_mm: float = P95_MM,
    occupancy: Occupancy = Occupancy.free,
    calibration_id: str = "cal-1",
) -> DeskSenseState:
    """One region covering the whole desk, so `overlaps` is always exercised."""
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id=calibration_id,
        accuracy=CalibrationAccuracy(
            rms_mm=p95_mm / 2.0, p95_mm=p95_mm, inlier_count=40, sample_count=48
        ),
        scale_source=ScaleSource.charuco,
        regions=(
            SurfaceRegion(
                id="whole-desk",
                bounds_m=(0.0, 0.0, DESK_M[0], DESK_M[1]),
                occupancy=occupancy,
                legibility=0.9,
            ),
        ),
    )


class RecordingEvidence:
    """An `EvidenceRecorder` that hashes what it was handed and remembers being asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[RectMM | None, int, float]] = []
        #: One entry per temporal window recorded. Empty is a meaningful state: a refusal the
        #: base class reached first never read the timeline at all.
        self.windows: list[tuple[tuple[TimelineEvent, ...], float]] = []

    def record_timeline_window(self, events: tuple[TimelineEvent, ...], at_s: float) -> str:
        self.windows.append((events, at_s))
        return hashlib.sha256(canonical_window_bytes(events)).hexdigest()

    def record_observation(
        self,
        frame: NormalizedFrame,
        calibration: PlanarCalibration,
        region_mm: RectMM | None,
        outline_mm: tuple[tuple[float, float], ...],
        at_s: float,
    ) -> str:
        self.calls.append((region_mm, len(outline_mm), at_s))
        payload = f"{region_mm}|{outline_mm}|{at_s}|{float(frame.albedo.mean())}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def catalogue(*parts: Part) -> PartCatalogue:
    chosen = parts or (PART, PLAIN_PART)
    return PartCatalogue({item.id: item for item in chosen})


def context(
    *,
    p95_mm: float = P95_MM,
    occupancy: Occupancy = Occupancy.free,
    reliable: bool = True,
    detections: tuple[MarkerDetection, ...] = (),
    evidence: EvidenceRecorder | None = None,
    timeline: Timeline | None = None,
    step_started_at_s: float = 0.0,
) -> VerificationContext:
    return VerificationContext(
        frame=frame(reliable=reliable),
        reference=frame(),
        desk_state=desk_state(p95_mm=p95_mm, occupancy=occupancy),
        calibration=calibration(),
        detections=detections,
        catalogue=catalogue(),
        evidence=RecordingEvidence() if evidence is None else evidence,
        now_s=NOW_S,
        timeline=timeline,
        step_started_at_s=step_started_at_s,
    )


def detection(centre_mm: tuple[float, float], *, marker_id: int = 7) -> MarkerDetection:
    half = 5.0
    x, y = centre_mm
    return MarkerDetection(
        marker_id=marker_id,
        centre_mm=centre_mm,
        corners_mm=(
            (x - half, y - half),
            (x + half, y - half),
            (x + half, y + half),
            (x - half, y + half),
        ),
        confidence=0.95,
    )


@dataclass
class ExplodingVerifier(Verifier):
    """`_observe` raises, so any verdict at all proves the base class short-circuited."""

    name: str = "exploding"
    version: str = "1.0"
    kind: ObservationKind = "part_present"

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        raise AssertionError("the base class should never have reached _observe")


@dataclass
class PassingVerifier(Verifier):
    """The happy path, and a record of what region it was handed."""

    name: str = "passing"
    version: str = "2.5"
    kind: ObservationKind = "part_present"
    seen: list[RectMM | None] = field(default_factory=list)

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        self.seen.append(region_mm)
        return ObservationResult(
            outcome=Outcome.PASS,
            measurement=Measurement(value=1.0, unit="count", target=1.0, tolerance=0.5),
        )


def present(**overrides: object) -> ExpectedObservation:
    fields: dict[str, object] = {"kind": "part_present", "region_mm": REGION}
    fields.update(overrides)
    return ExpectedObservation.model_validate(fields)


def test_tight_tolerance_returns_uncertain_without_calling_observe() -> None:
    """Spec §7's central honesty rule, and the most important test in this stage.

    A 0.5 mm tolerance on a desk whose p95 error is 2 mm is not a measurement we can make.
    `_observe` raises, so reaching a verdict at all proves it was never called.
    """
    verdict = ExplodingVerifier().verify(present(tolerance_mm=0.5), context(p95_mm=P95_MM))
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.insufficient_calibration_accuracy
    assert verdict.calibration_p95_mm == P95_MM

    # The positive half: the rule is about the ratio, not about tolerances in general. Twice
    # the p95 is the shipped threshold, so 4 mm gets through and 3.9 mm does not.
    generous = PassingVerifier()
    assert generous.verify(present(tolerance_mm=4.0), context()).outcome is Outcome.PASS
    assert (
        ExplodingVerifier().verify(present(tolerance_mm=3.9), context()).reason
        is UncertainReason.insufficient_calibration_accuracy
    )


def test_unknown_region_returns_uncertain_without_calling_observe() -> None:
    """`Occupancy.unknown` is not `free`. We cannot see there, so we do not judge."""
    verdict = ExplodingVerifier().verify(present(), context(occupancy=Occupancy.unknown))
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.region_unknown

    # The positive half: the same region over a free desk reaches `_observe`.
    assert PassingVerifier().verify(present(), context()).outcome is Outcome.PASS


def test_occluded_region_returns_uncertain_without_calling_observe() -> None:
    """Too few trustworthy pixels is a hand, a frame edge, or an unlit patch."""
    verdict = ExplodingVerifier().verify(present(), context(reliable=False))
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.occluded

    # Bounded on both sides of the floor, and the fraction is a real measurement of the
    # region rather than of the whole frame: the region is inside the frame, so a reliable
    # desk reads 1.0 and an unreliable one reads 0.0.
    assert region_reliable_fraction(frame(reliable=True), calibration(), REGION) == 1.0
    assert region_reliable_fraction(frame(reliable=False), calibration(), REGION) == 0.0
    assert 0.0 < RELIABLE_FRACTION_FLOOR < 1.0

    # A region off the edge of the camera is not observed either, and must not average an
    # empty mask into a pass.
    off_frame = RectMM(x_mm=5000.0, y_mm=5000.0, w_mm=40.0, h_mm=25.0)
    assert region_reliable_fraction(frame(), calibration(), off_frame) == 0.0
    assert (
        ExplodingVerifier().verify(present(region_mm=off_frame), context()).reason
        is UncertainReason.occluded
    )


def test_unlocalisable_part_returns_uncertain_without_calling_observe() -> None:
    """A part named with no region and no marker sighting: there is nowhere to look."""
    verdict = ExplodingVerifier().verify(
        present(region_mm=None, part_id="stem"), context(detections=())
    )
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.part_not_localisable

    # A part that carries no marker at all is the same answer for a different reason, and
    # both are unknown rather than absent.
    assert (
        ExplodingVerifier()
        .verify(present(region_mm=None, part_id="gasket"), context(detections=()))
        .reason
        is UncertainReason.part_not_localisable
    )


def test_an_observation_that_authored_nowhere_to_look_is_uncertain() -> None:
    """Neither a region nor a part. Nothing said where, so nothing is judged."""
    verdict = ExplodingVerifier().verify(present(region_mm=None), context())
    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.ambiguous_observation


def test_the_region_comes_from_where_the_part_was_seen_not_the_desk_origin() -> None:
    """A `(0, 0)` default would look at the desk corner and appear to work."""
    verifier = PassingVerifier()
    seen_at = (300.0, 200.0)
    verdict = verifier.verify(
        present(region_mm=None, part_id="stem"),
        context(detections=(detection(seen_at),)),
    )
    assert verdict.outcome is Outcome.PASS
    assert len(verifier.seen) == 1
    resolved = verifier.seen[0]
    assert resolved is not None
    # The part's own 40 x 25 mm outline bounds, centred on the sighting.
    assert resolved.w_mm == 40.0
    assert resolved.h_mm == 25.0
    assert resolved.x_mm == seen_at[0] - 20.0
    assert resolved.y_mm == seen_at[1] - 12.5
    assert resolved.x_mm > 0.0
    assert resolved.y_mm > 0.0


def test_subclass_cannot_forge_a_better_calibration_number() -> None:
    """A verifier has nowhere to write the error its judgement rested on.

    The plan's revision item 3: this is structural rather than an overwrite after the fact,
    so there is no window in which a forged number exists.
    """
    assert "calibration_p95_mm" not in ObservationResult.model_fields
    assert "calibration_id" not in ObservationResult.model_fields
    with pytest.raises(Exception, match="calibration_p95_mm"):
        ObservationResult.model_validate({"outcome": "PASS", "calibration_p95_mm": 0.001})

    verdict = PassingVerifier().verify(present(), context(p95_mm=3.5))
    assert verdict.calibration_p95_mm == 3.5
    assert verdict.calibration_id == "cal-1"


def test_subclass_cannot_claim_an_operator_decider() -> None:
    """Machine code must never be able to sign as a person."""
    assert "decider" not in ObservationResult.model_fields
    with pytest.raises(Exception, match="decider"):
        ObservationResult.model_validate(
            {
                "outcome": "PASS",
                "decider": OperatorDecider(
                    principal_id="ada", role=Role.approver, note="I say so."
                ).model_dump(),
            }
        )

    verdict = PassingVerifier().verify(present(), context())
    assert isinstance(verdict.decider, MachineDecider)
    assert not isinstance(verdict.decider, OperatorDecider)
    assert verdict.decider.verifier == "passing"
    assert verdict.decider.version == "2.5"


def test_verify_is_not_overridable() -> None:
    """`@final`, asserted by the marker the decorator leaves rather than by a mypy run."""
    assert getattr(Verifier.verify, "__final__", False) is True

    # And nothing actually overrides it. This grows teeth as verifiers are added.
    def descendants(classes: list[type[Verifier]]) -> list[type[Verifier]]:
        found = list(classes)
        for child in classes:
            found.extend(descendants(child.__subclasses__()))
        return found

    subclasses = descendants(Verifier.__subclasses__())
    assert len(subclasses) >= 2, subclasses
    for klass in subclasses:
        assert "verify" not in vars(klass), klass
        assert "_observe" in vars(klass), klass


def test_context_carries_no_text() -> None:
    """A verifier that can read a model's explanation is one a model can steer.

    Task 8 put the one exception in: a decoded symbol payload. It is still text a verifier
    reads, so the assertion is not dropped but narrowed — the *only* route to a string is
    through `ScanResult.text`, it is wrapped, and the wrapper refuses any source but a scan.
    Without the last clause a model could hand a verifier its own words in a `ScanResult`.
    """
    hints = typing.get_type_hints(VerificationContext)
    assert len(hints) >= 9
    for name, annotation in hints.items():
        assert annotation is not str, name
        assert "Session" not in str(annotation), name
        if name == "symbols":
            assert "ScanResult" in str(annotation), name
            continue
        assert "UntrustedText" not in str(annotation), name
    assert "evidence" in hints
    assert "frame" in hints
    assert "symbols" in hints

    # The payload inside a `ScanResult` is wrapped, and `str()` on the wrapper raises, so
    # nothing here reaches a verifier as a bare string by accident.
    scanned = typing.get_type_hints(ScanResult)
    assert scanned["text"] is UntrustedText
    for name, annotation in scanned.items():
        assert annotation is not str, name

    # And a scan is the only source it accepts: model-authored text cannot wear this shape.
    for source in UntrustedSource:
        payload = UntrustedText(value="SN-00041", source=source)
        corners = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        if source is UntrustedSource.symbol_scan:
            result = ScanResult(
                kind=SymbolKind.qr, text=payload, corners_mm=corners, read_at_s=NOW_S
            )
            assert result.text.value == "SN-00041"
        else:
            with pytest.raises(ValidationError):
                ScanResult(
                    kind=SymbolKind.qr, text=payload, corners_mm=corners, read_at_s=NOW_S
                )


def test_generous_tolerance_reaches_observe() -> None:
    """The happy path still works, and the verdict names everything an auditor needs."""
    recorder = RecordingEvidence()
    verdict = PassingVerifier().verify(
        present(tolerance_mm=10.0), context(evidence=recorder)
    )
    assert verdict.outcome is Outcome.PASS
    assert verdict.reason is None
    assert verdict.decided_at_s == NOW_S
    assert verdict.measurement is not None
    assert verdict.measurement.within_tolerance is True
    assert len(verdict.evidence_hash or "") == 64
    assert len(recorder.calls) == 1


def test_evidence_is_recorded_for_every_outcome_including_uncertain() -> None:
    """The UNCERTAIN cases are exactly the ones a person will have to look at."""
    cases: list[tuple[Verifier, ExpectedObservation, VerificationContext, Outcome]] = []
    recorder = RecordingEvidence()
    cases.append((PassingVerifier(), present(), context(evidence=recorder), Outcome.PASS))
    for expected, ctx in (
        (present(tolerance_mm=0.5), context(evidence=recorder)),
        (present(), context(occupancy=Occupancy.unknown, evidence=recorder)),
        (present(), context(reliable=False, evidence=recorder)),
        (present(region_mm=None, part_id="stem"), context(evidence=recorder)),
    ):
        cases.append((ExplodingVerifier(), expected, ctx, Outcome.UNCERTAIN))

    for verifier, expected, ctx, outcome in cases:
        verdict = verifier.verify(expected, ctx)
        assert verdict.outcome is outcome
        assert len(verdict.evidence_hash or "") == 64

    assert len(recorder.calls) == len(cases) == 5
    # A verdict that named no region still recorded a full frame rather than nothing.
    assert any(region is None for region, _, _ in recorder.calls)
    assert any(region is not None for region, _, _ in recorder.calls)


def test_a_verifier_refuses_an_observation_of_another_kind() -> None:
    """Dispatch is the registry's job; a mismatch here is a wiring bug, not a verdict."""
    with pytest.raises(ValueError, match="handles 'part_present'"):
        PassingVerifier().verify(
            ExpectedObservation(kind="count", target=4.0, region_mm=REGION), context()
        )


def test_a_machine_verdict_is_minted_only_from_the_context() -> None:
    """Two different desks, the same verifier: every named input tracks the context."""
    first = PassingVerifier().verify(present(), context(p95_mm=1.0))
    assert first.calibration_p95_mm == 1.0

    other = VerificationContext(
        frame=frame(),
        reference=frame(),
        desk_state=desk_state(p95_mm=2.5, calibration_id="cal-2"),
        calibration=calibration(calibration_id="cal-2"),
        detections=(),
        catalogue=catalogue(),
        evidence=RecordingEvidence(),
        now_s=NOW_S + 60.0,
    )
    second = PassingVerifier().verify(present(), other)
    assert second.calibration_id == "cal-2"
    assert second.calibration_p95_mm == 2.5
    assert second.decided_at_s == NOW_S + 60.0
    assert isinstance(second, Verdict)
