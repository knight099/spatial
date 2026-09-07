"""How many of them are there?

Counting is the appearance verifiers' hardest case, because the failure mode is silent: two
bolts touching form one connected blob, and a naive count reports `1` where the truth is
`2`. Reported as a `FAIL` that would be a lie about which bolt is missing; reported as a
`PASS` of `1` against a target of `1` it would be worse still.

So the rule here is about size, not just count. Every blob is measured against the part's
own footprint area:

- below `NOISE_FRACTION` of it — sensor noise, ignored entirely;
- between that and `SINGLE_LOW` — something too small to be the part, and unnameable:
  `UNCERTAIN(ambiguous_observation)`;
- between `SINGLE_LOW` and `SINGLE_HIGH` — one of them;
- above `SINGLE_HIGH` — more than one, touching, and we cannot say how many:
  `UNCERTAIN(ambiguous_observation)`. Never a count of one.

Only when every blob is exactly one part do we compare the total to the target, and only
then can the answer be `PASS` or `FAIL`.
"""

from __future__ import annotations

from core.guidance.models import ExpectedObservation
from core.surface.scene import RectMM
from core.verify.base import VerificationContext, Verifier
from core.verify.imaging import (
    NOISE_FRACTION,
    component_areas_mm2,
    observe_region,
    polygon_area_mm2,
)
from core.verify.models import (
    Measurement,
    ObservationResult,
    Outcome,
    UncertainReason,
)

# A blob this much of the part's area, or more, is at least one of them.
SINGLE_LOW = 0.6

# Above this it is two or more of them touching. Counting the blob as one would understate
# the total while looking exactly like a confident answer.
SINGLE_HIGH = 1.4


class CountVerifier(Verifier):
    name = "count"
    version = "1.0"
    kind = "count"

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        if context.reference is None or region_mm is None:
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.sensor_unavailable
            )
        unit_area_mm2 = self._unit_area_mm2(expected, context)
        target = expected.target
        if unit_area_mm2 is None or target is None:
            # Nothing says how big one of them is, or how many there should be, so no blob
            # can be resolved into a number. (`ExpectedObservation` validates the target for
            # a count, so the second half is a belt on a brace — but not an assertion, which
            # would raise inside a verifier instead of answering.)
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.ambiguous_observation
            )

        observation = observe_region(
            context.frame, context.reference, context.calibration, region_mm
        )

        count = 0
        for area_mm2 in component_areas_mm2(observation):
            ratio = area_mm2 / unit_area_mm2
            if ratio < NOISE_FRACTION:
                continue
            if ratio < SINGLE_LOW or ratio > SINGLE_HIGH:
                return ObservationResult(
                    outcome=Outcome.UNCERTAIN,
                    reason=UncertainReason.ambiguous_observation,
                    measurement=Measurement(
                        value=float(count), unit="count", target=target
                    ),
                )
            count += 1

        measurement = Measurement(value=float(count), unit="count", target=target)
        outcome = Outcome.PASS if float(count) == target else Outcome.FAIL
        return ObservationResult(outcome=outcome, measurement=measurement)

    @staticmethod
    def _unit_area_mm2(
        expected: ExpectedObservation, context: VerificationContext
    ) -> float | None:
        """The area of one of the things being counted, or `None` if nothing says.

        A count with no part named has no unit, and guessing one from the region would make
        the answer depend on how generously the region was authored.
        """
        if expected.part_id is None:
            return None
        try:
            outline = context.catalogue.outline_mm(expected.part_id)
        except KeyError:
            return None
        area = polygon_area_mm2(outline)
        return area if area > 0.0 else None


__all__ = ["SINGLE_HIGH", "SINGLE_LOW", "CountVerifier"]
