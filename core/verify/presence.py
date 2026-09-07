"""Is the part there, and is it the right part?

Without a trained detector, this desk has two honest signals about a part it can see: how
much of the expected footprint differs from the empty desk, and how big that difference is
in millimetres. Neither identifies a part on its own — a fiducial does that — so the rules
below are deliberately unwilling to say `PASS` from area alone.

Three things follow, and each is a test:

- **Area is not identity.** A 20 x 50 mm part and a 40 x 25 mm part cover the same
  1000 mm². Something of the right size in the right place, with no marker and the wrong
  extent, is `UNCERTAIN` — never a pass, and never a failure either.
- **Absence is not the negation of presence.** Both verifiers refuse the same unreadable
  region, and the band between "clearly empty" and "clearly occupied" is `UNCERTAIN` for
  both. `not PASS` must never become `the part is missing`.
- **Nothing is judged against a raw frame or against no reference at all.** Before the
  first clear-desk observation there is nothing to compare against, and the answer is
  `UNCERTAIN(sensor_unavailable)`.
"""

from __future__ import annotations

from core.guidance.models import ExpectedObservation
from core.surface.scene import RectMM
from core.verify.base import VerificationContext, Verifier
from core.verify.imaging import RegionObservation, observe_region, polygon_area_mm2
from core.verify.models import (
    Measurement,
    ObservationResult,
    Outcome,
    UncertainReason,
)

# At least this much of the expected footprint has to differ from the empty desk before we
# will say something is there.
PRESENT_COVERAGE = 0.55

# And no more than this before we will say nothing is there. The band between the two is
# the honest middle: something is in the region, and we cannot say what.
ABSENT_COVERAGE = 0.15

# How far each of the two extents may be from the part's nominal size and still be called
# that part. Wide, because a real footprint is a shadow with a soft edge — but not so wide
# that a part of a clearly different shape fits through.
EXTENT_TOLERANCE = 0.35


def _coverage(observation: RegionObservation, expected_area_mm2: float) -> float:
    if expected_area_mm2 <= 0.0:
        return 0.0
    return observation.deviating_area_mm2 / expected_area_mm2


def _expected_area_mm2(
    expected: ExpectedObservation, context: VerificationContext, region_mm: RectMM
) -> float:
    """The part's own outline area if a part is named, else the whole region."""
    if expected.part_id is not None:
        try:
            outline = context.catalogue.outline_mm(expected.part_id)
        except KeyError:
            return region_mm.w_mm * region_mm.h_mm
        area = polygon_area_mm2(outline)
        if area > 0.0:
            return area
    return region_mm.w_mm * region_mm.h_mm


def _extent_matches(
    expected: ExpectedObservation,
    context: VerificationContext,
    observation: RegionObservation,
) -> bool:
    """Whether what we can see is the right *shape*, not merely the right area.

    The nominal size is the outline's own bounds, not the authored `nominal_size_mm`:
    `PartCatalogue` already treats the outline as authoritative when the two disagree, and
    two answers to "how big is this part" is exactly the duplication that produces a pass
    against a number nobody drew.
    """
    if expected.part_id is None:
        return False
    try:
        bounds = context.catalogue.bounds_mm(expected.part_id)
    except KeyError:
        return False
    seen = observation.bounds_mm()
    if seen is None:
        return False
    return all(
        nominal > 0.0 and abs(measured - nominal) / nominal <= EXTENT_TOLERANCE
        for measured, nominal in zip(seen, (bounds.w_mm, bounds.h_mm), strict=True)
    )


def _marker_inside(
    expected: ExpectedObservation, context: VerificationContext, region_mm: RectMM
) -> bool:
    """Whether the part's own fiducial was seen inside the region.

    The one signal on this desk that names a part rather than describing it. `marker_id`
    must match: another system's tag lying on the bench confirms nothing.
    """
    if expected.part_id is None:
        return False
    for detection in context.detections:
        part = context.catalogue.by_marker(detection.marker_id)
        if part is None or part.id != expected.part_id:
            continue
        x, y = detection.centre_mm
        if (
            region_mm.x_mm <= x <= region_mm.x_mm + region_mm.w_mm
            and region_mm.y_mm <= y <= region_mm.y_mm + region_mm.h_mm
        ):
            return True
    return False


def _coverage_measurement(coverage: float) -> Measurement:
    """The coverage a verdict rested on, as a number an auditor can read.

    A record that says only `FAIL` invites "how sure were you?"; this answers it without
    anyone re-deriving it from stored evidence.
    """
    return Measurement(value=round(coverage, 4), unit="count")


def look(
    context: VerificationContext, region_mm: RectMM | None
) -> RegionObservation | None:
    """The region against the empty desk, or `None` when there is nothing to compare to.

    A function rather than a shared base class: an intermediate `Verifier` subclass with no
    `_observe` of its own would be a class the "every verifier judges" test in
    `tests/test_stage5_5_base.py` has to make an exception for, and that test is worth more
    than the inheritance.
    """
    if context.reference is None or region_mm is None:
        return None
    return observe_region(context.frame, context.reference, context.calibration, region_mm)


class PresenceVerifier(Verifier):
    name = "presence"
    version = "1.0"
    kind = "part_present"

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        observation = look(context, region_mm)
        if observation is None or region_mm is None:
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.sensor_unavailable
            )
        coverage = _coverage(observation, _expected_area_mm2(expected, context, region_mm))
        measurement = _coverage_measurement(coverage)
        if coverage <= ABSENT_COVERAGE:
            # Cleanly observed and empty. This is a real failure and is reported as one.
            return ObservationResult(outcome=Outcome.FAIL, measurement=measurement)
        if coverage < PRESENT_COVERAGE:
            # Something is there and it is not enough of the footprint to be the part. Not a
            # pass, and not a failure either: "the part is missing" is not defensible when a
            # third of it is showing.
            return ObservationResult(
                outcome=Outcome.UNCERTAIN,
                reason=UncertainReason.ambiguous_observation,
                measurement=measurement,
            )
        if _marker_inside(expected, context, region_mm) or _extent_matches(
            expected, context, observation
        ):
            return ObservationResult(outcome=Outcome.PASS, measurement=measurement)
        return ObservationResult(
            outcome=Outcome.UNCERTAIN,
            reason=UncertainReason.ambiguous_observation,
            measurement=measurement,
        )


class AbsenceVerifier(Verifier):
    name = "absence"
    version = "1.0"
    kind = "part_absent"

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        observation = look(context, region_mm)
        if observation is None or region_mm is None:
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.sensor_unavailable
            )
        coverage = _coverage(observation, _expected_area_mm2(expected, context, region_mm))
        measurement = _coverage_measurement(coverage)
        if coverage <= ABSENT_COVERAGE:
            return ObservationResult(outcome=Outcome.PASS, measurement=measurement)
        if coverage >= PRESENT_COVERAGE:
            return ObservationResult(outcome=Outcome.FAIL, measurement=measurement)
        return ObservationResult(
            outcome=Outcome.UNCERTAIN,
            reason=UncertainReason.ambiguous_observation,
            measurement=measurement,
        )


__all__ = [
    "ABSENT_COVERAGE",
    "EXTENT_TOLERANCE",
    "PRESENT_COVERAGE",
    "AbsenceVerifier",
    "PresenceVerifier",
    "look",
]
