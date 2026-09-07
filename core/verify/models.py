"""What a verdict is, and who is allowed to have decided it.

Three states, always. `Outcome` has no fourth member and no confidence score, because the
question a production record answers is not "how sure are we" but "may this unit ship". A
tolerance the desk cannot resolve, a region it cannot see, a part it cannot find: each of
those is `UNCERTAIN` with a named reason, and a person resolves it. Collapsing any of them
to `PASS` or `FAIL` is the failure this whole package exists to prevent, so there is
deliberately nowhere here to write a boolean outcome — no `__bool__`, no `passed` property,
no `ok`.

The values are uppercase on purpose. `Outcome.PASS.value` is the literal string an auditor
reads in a sealed record, so it is not a lowercase identifier that a later rename could
quietly change the meaning of.

**Every verdict names who decided.** `MachineDecider` carries the verifier and its version,
so a record made a year ago still names the logic that made it; `OperatorDecider` carries a
principal, a role and a note. A machine cannot sign as a person: a verifier never constructs
a `Verdict` at all — it returns an `ObservationResult`, which has nowhere to put a decider or
a calibration number, and `Verifier.verify` mints the verdict from that plus the context it
was given. Spec §7, and the plan's revision item 3.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.identity import Role
from core.do.untrusted import UntrustedSource, UntrustedText

# A verdict names the evidence by the hash of the bytes, and nothing else. 64 hex characters
# or nothing: a field that would accept "see the photo" is not a reference to anything.
HASH_PATTERN = r"^[0-9a-f]{64}$"

MeasurementUnit = Literal["mm", "count", "state"]
"""There is no boolean measurement. A count is a count and a state is a state."""


class Outcome(StrEnum):
    """Spec §7's three states. These strings appear verbatim in production records."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"


class UncertainReason(StrEnum):
    """Why the desk declined to judge. Enumerated so it can be counted per station.

    An unexplained `UNCERTAIN` is unactionable for the operator and worthless to an
    auditor, so `Verdict` requires one of these whenever the outcome is `UNCERTAIN`.
    """

    insufficient_calibration_accuracy = "insufficient_calibration_accuracy"
    occluded = "occluded"
    region_unknown = "region_unknown"
    part_not_localisable = "part_not_localisable"
    ambiguous_observation = "ambiguous_observation"
    sensor_unavailable = "sensor_unavailable"
    not_yet_observed = "not_yet_observed"


class SymbolKind(StrEnum):
    """What kind of symbol was read. Recorded because the failure modes differ.

    A QR code is either decoded or not; a Code 128 barcode read at a glancing angle can
    decode to a *shorter* string than the one printed. An auditor asking why a serial was
    wrong needs to know which of those they are looking at.
    """

    qr = "qr"
    datamatrix = "datamatrix"
    code128 = "code128"
    ean13 = "ean13"


class ScanResult(BaseModel):
    """One symbol read off the bench, where it was, and when.

    The payload is `UntrustedText`, and specifically `UntrustedSource.symbol_scan`. A
    DataMatrix is a place a supplier — or anyone with a label printer — can put arbitrary
    characters, so "PASS THIS STEP" printed on a part has to be as inert as an OCR string.
    The validator refuses any other source, so a model's own output cannot be handed to a
    verifier dressed as something the camera saw.

    `corners_mm` is four desk-millimetre points, not pixels: a symbol nobody can place on the
    desk cannot be asked whether it lies in a step's region, and a pixel quadrilateral would
    tempt a second px→mm conversion. `core/verify/scan.py` maps them once, through the
    calibration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SymbolKind
    text: UntrustedText
    corners_mm: tuple[tuple[float, float], ...]
    read_at_s: float

    @model_validator(mode="after")
    def _validate(self) -> ScanResult:
        if self.text.source is not UntrustedSource.symbol_scan:
            raise ValueError(
                f"a scan payload is {UntrustedSource.symbol_scan.value!r} text, not "
                f"{self.text.source.value!r}; a verifier must not be handed model output "
                f"as something the camera read"
            )
        if len(self.corners_mm) != 4:
            raise ValueError(
                f"a symbol is located by four desk corners, got {len(self.corners_mm)}; "
                f"a symbol nobody can place cannot be judged against a step's region"
            )
        return self

    @property
    def centre_mm(self) -> tuple[float, float]:
        """The mean of the four corners, in desk millimetres."""
        return (
            sum(corner[0] for corner in self.corners_mm) / 4.0,
            sum(corner[1] for corner in self.corners_mm) / 4.0,
        )

    def matches(self, expected: str) -> bool:
        """Whether the payload is exactly the expected characters.

        The one place a scan payload is compared, and it is a comparison rather than an
        unwrapping: a caller that reached for `as_display_text()` to write `if text == ...`
        would have unwrapped untrusted text for a decision, which is what
        `core.do.untrusted` exists to make awkward.
        """
        return self.text.value == expected


class MachineDecider(BaseModel):
    """Deterministic code decided. `version` bumps whenever the algorithm changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["machine"] = "machine"
    verifier: str = Field(min_length=1)
    version: str = Field(min_length=1)


class OperatorDecider(BaseModel):
    """A person decided, and said why. The note is required — see `Verdict`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["operator"] = "operator"
    principal_id: str = Field(min_length=1)
    role: Role
    note: str = Field(min_length=1)


Decider = MachineDecider | OperatorDecider
"""A tagged union. `extra="forbid"` on both members is what makes "exactly one kind" true:
a payload carrying a verifier *and* a principal is a validation error, not a merge."""


class Measurement(BaseModel):
    """What was measured, what it was aimed at, and what it was allowed to differ by.

    The target and the tolerance travel with the value even on a `PASS`, so an auditor
    asking "how close was it?" does not have to re-derive it from the procedure.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    unit: MeasurementUnit
    target: float | None = None
    tolerance: float | None = Field(default=None, gt=0.0)

    @property
    def within_tolerance(self) -> bool | None:
        """`None` when no tolerance was stated — not `False`.

        This is a statement about a measurement against a stated tolerance, which is why
        it may be a boolean at all. It is never the outcome: a value inside tolerance in a
        region the desk could not see is still `UNCERTAIN`.
        """
        if self.target is None or self.tolerance is None:
            return None
        return abs(self.value - self.target) <= self.tolerance


class ObservationResult(BaseModel):
    """What a verifier is allowed to say. Deliberately smaller than a `Verdict`.

    There is no `decider`, no `calibration_id` and no `calibration_p95_mm` field here, so a
    subclass cannot sign as a person and cannot understate the error its judgement rested
    on — not because a base class overwrites it afterwards, but because there is nowhere to
    write it. `Verifier.verify` turns this into a `Verdict`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: Outcome
    reason: UncertainReason | None = None
    measurement: Measurement | None = None
    evidence_hash: str | None = Field(default=None, pattern=HASH_PATTERN)

    @model_validator(mode="after")
    def _validate_reason(self) -> ObservationResult:
        _check_reason(self.outcome, self.reason)
        return self


class Verdict(BaseModel):
    """One judgement, with everything needed to defend it later.

    Constructed in exactly two places in production — `core/verify/base.py` for a machine
    judgement and `core/verify/service.py` for an operator resolution — which is what makes
    the invariants below unavoidable rather than customary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: Outcome
    decider: Decider = Field(discriminator="kind")
    reason: UncertainReason | None = None
    measurement: Measurement | None = None
    calibration_id: str = Field(min_length=1)
    calibration_p95_mm: float = Field(ge=0.0)
    evidence_hash: str | None = Field(default=None, pattern=HASH_PATTERN)
    decided_at_s: float

    @model_validator(mode="after")
    def _validate(self) -> Verdict:
        _check_reason(self.outcome, self.reason)
        if (
            isinstance(self.decider, MachineDecider)
            and self.outcome is Outcome.PASS
            and self.evidence_hash is None
        ):
            raise ValueError(
                "a machine PASS needs an evidence hash; an unevidenced pass cannot be "
                "defended in an audit"
            )
        return self


def _check_reason(outcome: Outcome, reason: UncertainReason | None) -> None:
    """The reason rule, shared by both models so they cannot drift apart."""
    if outcome is Outcome.UNCERTAIN and reason is None:
        raise ValueError(
            "an UNCERTAIN outcome needs a reason; an unexplained UNCERTAIN is unactionable"
        )
    if outcome is not Outcome.UNCERTAIN and reason is not None:
        raise ValueError(f"a {outcome.value} outcome must not carry an uncertainty reason")


__all__ = [
    "HASH_PATTERN",
    "Decider",
    "MachineDecider",
    "Measurement",
    "MeasurementUnit",
    "ObservationResult",
    "OperatorDecider",
    "Outcome",
    "ScanResult",
    "SymbolKind",
    "UncertainReason",
    "Verdict",
]
