"""How long is it, in millimetres of desk?

The only verifier here that produces a number an engineer would recognise, and therefore the
one where a wrong answer is most easily believed. Three rules keep it honest:

- **Millimetres, never pixels.** The length comes from the region's own millimetre-per-pixel
  scale, so the same blob under a calibration that thinks the desk is half the size reads
  half as long. A pixel count dressed up as a millimetre is the failure this refuses.
- **The part's own axis, not the camera's.** The two lengths come from a minimum-area
  rectangle (`core.verify.imaging.largest_blob`), so a part lying at an angle measures the
  same as one lying square. A bounding-box measurement grows when the operator rotates the
  part, which would make the verdict depend on how the part was set down.
- **A tolerance the desk cannot resolve is not measured at all.** That refusal lives in
  `Verifier._refusal`, which asks `CalibrationAccuracy.is_sufficient_for` before `_observe`
  runs — so a 1 mm tolerance on a desk with 2 mm p95 error is
  `UNCERTAIN(insufficient_calibration_accuracy)` rather than a `FAIL` nobody could defend.

The reported `Measurement` always carries the target and the tolerance alongside the value,
on a `PASS` as much as on a `FAIL`: an auditor asking "how close was it?" must not have to
re-derive it from the procedure and the stored evidence.
"""

from __future__ import annotations

from core.guidance.models import ExpectedObservation
from core.surface.scene import RectMM
from core.verify.base import VerificationContext, Verifier
from core.verify.imaging import NOISE_FRACTION, largest_blob
from core.verify.models import (
    Measurement,
    ObservationResult,
    Outcome,
    UncertainReason,
)
from core.verify.presence import look


class MeasurementVerifier(Verifier):
    name = "measurement"
    version = "1.0"
    kind = "measurement"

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
        target, tolerance = expected.target, expected.tolerance_mm
        if target is None or tolerance is None:
            # `ExpectedObservation` already refuses a measurement without both, so this is a
            # belt on a brace — and a returned answer rather than an assertion, because a
            # verifier that raises takes the perception loop with it.
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.ambiguous_observation
            )

        blob = largest_blob(observation)
        # A thing to measure has to be a fair fraction of the length being looked for. The
        # gate is against the target rather than against the region's area, because a
        # generously authored rectangle would otherwise decide whether a thin part is
        # measurable at all.
        floor_mm = NOISE_FRACTION * target
        if blob is None or blob.long_mm < floor_mm:
            # Nothing there to measure. Reporting 0 mm would be a confident `FAIL` against a
            # length that was never observed, which is the more damaging of the two answers.
            return ObservationResult(
                outcome=Outcome.UNCERTAIN, reason=UncertainReason.ambiguous_observation
            )

        measurement = Measurement(
            value=round(blob.long_mm, 3), unit="mm", target=target, tolerance=tolerance
        )
        within = measurement.within_tolerance
        # `within_tolerance` is `None` only when the target or the tolerance is missing, and
        # both were checked above; `is True` rather than truthiness so a future `None` here
        # cannot quietly become a failure.
        return ObservationResult(
            outcome=Outcome.PASS if within is True else Outcome.FAIL,
            measurement=measurement,
        )


__all__ = ["MeasurementVerifier"]
