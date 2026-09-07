"""What every verifier is, and the four questions asked before any of them looks at a frame.

A verifier is small and deterministic: an `ExpectedObservation` and a `VerificationContext`
in, an `ObservationResult` out. It never mints a `Verdict` — `verify` does that, from the
result plus the context — so a verifier has nowhere to sign as a person and nowhere to
understate the calibration error its judgement rested on.

`verify` is `@final`. Everything below it runs before `_observe` is ever called, and a
subclass cannot skip it:

1. **A tolerance the desk cannot resolve is `UNCERTAIN`, not a guess.**
   `CalibrationAccuracy.is_sufficient_for` (Stage 2) wants the tolerance to be at least
   twice the desk's p95 error. Below that the measurement is dominated by our own error, and
   both a false `PASS` and an unsubstantiable `FAIL` are damaging. This is spec §7's central
   honesty rule.
2. **There has to be somewhere to look.** The region comes from `expected.region_mm`, or from
   where the part was actually localised, and nowhere else. A part that is named but not
   localisable is `UNCERTAIN(part_not_localisable)`; an observation that authored neither a
   region nor a part is `UNCERTAIN(ambiguous_observation)`, because nothing said where.
3. **A region we cannot see reliably is `UNCERTAIN`.** `Occupancy.unknown` anywhere in it is
   `region_unknown`; too few trustworthy pixels is `occluded`. Neither collapses to `free`.

The order matters and is not the plan's: a region has to be resolved before it can be asked
about, so resolution comes second. Recorded as the plan's revision item 24.

**Evidence is not optional.** `VerificationContext.evidence` is a required recorder, so
every verdict — `PASS`, `FAIL` and `UNCERTAIN` alike — names bytes an auditor can look at.
The `UNCERTAIN` ones are precisely the cases a human will have to resolve, so leaving them
unevidenced would be the worst of the three.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, final

from core.calibration.models import PlanarCalibration
from core.desk_sense.models import DeskSenseState, Occupancy
from core.desk_sense.normalize import NormalizedFrame, reliable_coverage
from core.guidance.catalogue import PartCatalogue
from core.guidance.markers import MarkerDetection, localise_parts
from core.guidance.models import ExpectedObservation, ObservationKind, Point
from core.surface.scene import RectMM
from core.surface.units import bounds_m_from_rect
from core.verify.imaging import region_corners_px
from core.verify.models import (
    MachineDecider,
    ObservationResult,
    Outcome,
    ScanResult,
    UncertainReason,
    Verdict,
)
from core.world.timeline import Timeline, TimelineEvent

# Below this fraction of trustworthy pixels inside the region, we are looking at a hand, the
# edge of the frame, or a patch the projector could not illuminate. Any of those is unknown.
RELIABLE_FRACTION_FLOOR = 0.5


class EvidenceRecorder(Protocol):
    """Stores the picture a verdict rests on and returns its content hash.

    A Protocol rather than `EvidenceStore` itself so `base.py` does not depend on the
    storage task, and so a test can record into memory without a store at all.
    """

    def record_observation(
        self,
        frame: NormalizedFrame,
        calibration: PlanarCalibration,
        region_mm: RectMM | None,
        outline_mm: tuple[Point, ...],
        at_s: float,
    ) -> str: ...

    def record_timeline_window(self, events: tuple[TimelineEvent, ...], at_s: float) -> str:
        """Stores the transitions a temporal verdict rested on, and returns their hash.

        A crop is a snapshot, and a snapshot is exactly what cannot justify a statement about
        a sequence: the fastener that was held in place for the camera and then removed looks
        correct in every frame it was in. So `core.verify.temporal` names the window instead,
        and the buffer that is allowed to forget (spec §2.5) hands its bytes to a record
        that is not.
        """
        ...


@dataclass(frozen=True)
class VerificationContext:
    """Everything a verifier may look at, and nothing else.

    There is no session here and no model output — not because a verifier would misuse them,
    but because a verifier that *can* read a model's explanation is a verifier a model can
    steer. `tests/test_stage5_5_base.py` asserts the absence by annotation.

    The only text that reaches a verifier is a decoded symbol payload, and it arrives wrapped:
    `ScanResult.text` is `UntrustedText` whose source must be `symbol_scan`, and the one thing
    a verifier may do with it is ask `ScanResult.matches`.
    """

    frame: NormalizedFrame
    #: The clear-desk reference (`DeskSenseService.reference_frame`), or `None` before the
    #: first observation recorded one. Without it there is nothing to compare against, and
    #: an appearance verifier says `UNCERTAIN(sensor_unavailable)` rather than guessing.
    reference: NormalizedFrame | None
    desk_state: DeskSenseState
    calibration: PlanarCalibration
    detections: tuple[MarkerDetection, ...]
    catalogue: PartCatalogue
    evidence: EvidenceRecorder
    now_s: float
    #: Symbols read off this frame. Empty by default — a desk with no scanner, or a frame in
    #: which nothing decoded, is `UNCERTAIN(not_yet_observed)` for a `symbol_present` step
    #: rather than a `FAIL`. This is the one field carrying text, and `ScanResult` refuses any
    #: source but `symbol_scan`, so what arrives here is what the camera decoded and never
    #: what a model wrote.
    symbols: tuple[ScanResult, ...] = ()
    #: The world's bounded transition buffer (spec §2.5), or `None` on a desk that has none.
    #: Read-only by construction: `Timeline.append` exists, and no verifier calls it —
    #: `tests/test_stage5_5_temporal.py` and Task 11 both assert that by reading the source.
    #: A verifier that can write the history it judges can manufacture its own evidence.
    timeline: Timeline | None = None
    #: When the operator began the step being judged, on the same monotonic clock as `now_s`.
    #: The `0.0` default means "since the process started", which is honest on a young process
    #: and a refusal on an old one: once `now_s` exceeds the buffer's `max_age_s`, a window
    #: reaching back to zero is one the buffer cannot still hold, and `window_incomplete`
    #: returns `UNCERTAIN(ambiguous_observation)` rather than judging the surviving part of it.
    #: A caller with a real step start should pass it; leaving it at the default never widens
    #: what a temporal verdict may claim.
    step_started_at_s: float = 0.0


class Verifier(ABC):
    """One `ObservationKind`, judged deterministically."""

    name: str
    version: str
    kind: ObservationKind

    #: `False` for an observation that is not about a patch of desk — `operator_confirm`.
    requires_region: bool = True

    @final
    def verify(self, expected: ExpectedObservation, context: VerificationContext) -> Verdict:
        """The invariants, then the observation, then the verdict. Not overridable."""
        if expected.kind != self.kind:
            raise ValueError(
                f"{self.name} handles {self.kind!r} observations, not {expected.kind!r}"
            )

        region, reason = self._resolve_region(expected, context)
        outline = self._outline(expected, context)
        evidence_hash = context.evidence.record_observation(
            context.frame, context.calibration, region, outline, context.now_s
        )

        refusal = self._refusal(expected, context, region, reason)
        if refusal is not None:
            return self._mint(
                ObservationResult(
                    outcome=Outcome.UNCERTAIN, reason=refusal, evidence_hash=evidence_hash
                ),
                context,
            )

        result = self._observe(expected, context, region)
        if result.evidence_hash is None:
            result = result.model_copy(update={"evidence_hash": evidence_hash})
        return self._mint(result, context)

    @abstractmethod
    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        """Judge. The region has already been resolved and found readable."""

    def evidence_target(
        self, expected: ExpectedObservation, context: VerificationContext
    ) -> tuple[RectMM | None, tuple[Point, ...]]:
        """Where an evidence crop looks, and the expected geometry drawn on it.

        The same two answers `verify` uses, exposed so `core.verify.evidence.crop_for` can
        render what the desk is about to judge without resolving a region a second way.
        """
        region, _reason = self._resolve_region(expected, context)
        return (region, self._outline(expected, context))

    def _refusal(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region: RectMM | None,
        reason: UncertainReason | None,
    ) -> UncertainReason | None:
        """The first invariant that says we must not judge, or `None`."""
        accuracy = context.desk_state.accuracy
        if expected.tolerance_mm is not None and not accuracy.is_sufficient_for(
            expected.tolerance_mm
        ):
            return UncertainReason.insufficient_calibration_accuracy
        if reason is not None:
            return reason
        if region is None:
            return None
        if self._touches_unknown(context.desk_state, region):
            return UncertainReason.region_unknown
        if region_reliable_fraction(context.frame, context.calibration, region) < (
            RELIABLE_FRACTION_FLOOR
        ):
            return UncertainReason.occluded
        return None

    def _resolve_region(
        self, expected: ExpectedObservation, context: VerificationContext
    ) -> tuple[RectMM | None, UncertainReason | None]:
        """Where to look, or why we do not know.

        An authored rectangle wins. Failing that, the part's own outline bounds centred on
        where its marker was actually seen — never on the desk origin, which is what a
        `(0, 0)` default would look at while appearing to work.
        """
        if not self.requires_region:
            return (None, None)
        if expected.region_mm is not None:
            return (expected.region_mm, None)
        if expected.part_id is None:
            return (None, UncertainReason.ambiguous_observation)
        localisation = localise_parts(
            context.detections, context.catalogue, part_ids=(expected.part_id,)
        )
        position = localisation.position(expected.part_id)
        if position is None:
            return (None, UncertainReason.part_not_localisable)
        bounds = context.catalogue.bounds_mm(expected.part_id)
        return (
            RectMM(
                x_mm=position[0] - bounds.w_mm / 2.0,
                y_mm=position[1] - bounds.h_mm / 2.0,
                w_mm=bounds.w_mm,
                h_mm=bounds.h_mm,
            ),
            None,
        )

    def _outline(
        self, expected: ExpectedObservation, context: VerificationContext
    ) -> tuple[Point, ...]:
        """The part's outline, for the evidence crop to draw. `()` when no part is named."""
        if expected.part_id is None:
            return ()
        try:
            return context.catalogue.outline_mm(expected.part_id)
        except KeyError:
            return ()

    @staticmethod
    def _touches_unknown(desk_state: DeskSenseState, region: RectMM) -> bool:
        bounds_m = bounds_m_from_rect(region)
        return any(
            item.occupancy is Occupancy.unknown
            for item in desk_state.regions
            if item.overlaps(bounds_m)
        )

    def _mint(self, result: ObservationResult, context: VerificationContext) -> Verdict:
        """The one place a machine verdict is constructed."""
        return Verdict(
            outcome=result.outcome,
            decider=MachineDecider(verifier=self.name, version=self.version),
            reason=result.reason,
            measurement=result.measurement,
            calibration_id=context.desk_state.calibration_id,
            calibration_p95_mm=context.desk_state.accuracy.p95_mm,
            evidence_hash=result.evidence_hash,
            decided_at_s=context.now_s,
        )


def region_reliable_fraction(
    frame: NormalizedFrame, calibration: PlanarCalibration, region_mm: RectMM
) -> float:
    """How much of the region normalization could see. `0.0` when it is off-frame."""
    return reliable_coverage(frame, region_corners_px(calibration, region_mm))


__all__ = [
    "RELIABLE_FRACTION_FLOOR",
    "EvidenceRecorder",
    "VerificationContext",
    "Verifier",
    "region_reliable_fraction",
]
