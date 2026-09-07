"""Which unit is on the bench, and how we came to believe that.

Every task before this one takes a serial as a given string. This is where one comes from, and
the whole module is about the two ways of getting it wrong.

**Reading the wrong label.** A serial is accepted only after `confirm_reads` consecutive
frames decode the *same* payload, and a differing read restarts the count rather than voting.
One frame of a DataMatrix half-covered by a hand is how a record gets written against the unit
that was on the bench before this one. Two frames showing two serials is not a tie to be
broken — it is a bench with two labels on it, so nothing is returned at all.

**Accepting a label that is not a serial.** The pattern comes from configuration
(`verify_serial_pattern`) and has no default. Every customer's serials look different, so a
permissive default would happily accept a scan of the carton's shipping barcode, or of the
tool's own asset tag, and open a record for a unit that does not exist. A serial that does not
match is refused with the pattern in the message, so the operator rescans rather than the
station inventing a unit.

`IdentityResolver` therefore requires a pattern — there is no `None` to pass. A station that
was never told what its serials look like cannot scan for one, so it is not given a resolver at
all. `VerificationService` is the looser half deliberately: an *entered* serial has a person
behind it who meant that unit, so an unconfigured station still records against one. A camera
picking characters off whatever is lying on the bench is the risk this pattern exists for.

`SerialSource` is recorded because the three ways differ in what they prove. A `scanned` serial
carries the frame it was read from; a `spoken` one carries a person's word for it; an `entered`
one carries whoever typed it. A report comparing stations needs to see which.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.verify.evidence import EvidenceRef
from core.verify.models import ScanResult
from core.verify.scan import SCAN_CONFIRM_READS, SymbolScanner

SERIAL_REFUSED = (
    "{serial!r} is not a serial this station recognises: it does not match {pattern}. "
    "Scan the unit's label again rather than recording against a serial nobody configured."
)

class SerialRefused(ValueError):
    """The characters read are not a serial. Never a silently accepted unit."""


class SerialSource(StrEnum):
    """How the serial reached the record. Not interchangeable in an audit."""

    scanned = "scanned"
    spoken = "spoken"
    entered = "entered"


class FrameEvidence(Protocol):
    """Keeps the frame a serial was read from. `EvidenceStore.record_frame` satisfies this.

    A Protocol for the reason `base.EvidenceRecorder` is one: this module holds no storage and
    no path, and a test can record into memory without a store.
    """

    def record_frame(
        self, frame: NormalizedFrame, calibration: PlanarCalibration, at_s: float
    ) -> EvidenceRef: ...


class UnitIdentity(BaseModel):
    """Which unit, how we know, and the picture that says so.

    `evidence` is `None` for a spoken or entered serial, and that is the honest answer: there
    is no frame to point at. It is not defaulted for a scan — `IdentityResolver` records one
    whenever it was given somewhere to record it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit_serial: str = Field(min_length=1)
    source: SerialSource
    evidence: EvidenceRef | None = None
    at_s: float


def validate_serial(serial: str, pattern: re.Pattern[str]) -> str:
    """The stripped serial, or `SerialRefused` naming the pattern it failed.

    `fullmatch`, not `match`: a pattern for five digits after `SN-` would otherwise accept
    `SN-00041-RETURNED-TO-STORES`, which is a label about a unit rather than a unit.
    """
    cleaned = serial.strip()
    if not cleaned or pattern.fullmatch(cleaned) is None:
        raise SerialRefused(SERIAL_REFUSED.format(serial=serial, pattern=pattern.pattern))
    return cleaned


class IdentityResolver:
    """Turns frames into a confirmed serial, or a spoken one into the same shape.

    Stateful on purpose, and the state is only the confirmation counter: which payload has
    been seen and how many times in a row. `reset` is called when a unit leaves the bench.
    """

    def __init__(
        self,
        scanner: SymbolScanner,
        *,
        pattern: re.Pattern[str],
        evidence: FrameEvidence | None = None,
        confirm_reads: int = SCAN_CONFIRM_READS,
    ) -> None:
        if confirm_reads < 2:
            raise ValueError(
                "a serial confirmed by one read is a serial read once; "
                f"confirm_reads must be at least 2, got {confirm_reads}"
            )
        self._scanner = scanner
        self._pattern: re.Pattern[str] = pattern
        self._evidence = evidence
        self._confirm_reads = confirm_reads
        self._candidate: str | None = None
        self._count = 0
        self._confirmed: UnitIdentity | None = None

    @property
    def confirmed(self) -> UnitIdentity | None:
        """The identity this resolver has settled on, or `None` before it has."""
        return self._confirmed

    def reset(self) -> None:
        """Forget the count and the identity. A new unit is a new set of reads."""
        self._candidate = None
        self._count = 0
        self._confirmed = None

    def observe(
        self, frame: NormalizedFrame, calibration: PlanarCalibration, now_s: float
    ) -> UnitIdentity | None:
        """One frame's worth of looking. An identity only once the reads agree.

        Returns `None` while unconfirmed, and keeps returning the confirmed identity once it
        has one: a caller that polls every cycle must not lose the answer by asking twice.
        """
        candidates = self._serials(self._scanner.scan(frame, calibration, now_s))
        if len(candidates) != 1:
            # Nothing readable, or two labels on one bench. Neither is a vote.
            self._candidate = None
            self._count = 0
            return self._confirmed
        serial = candidates[0]
        if serial != self._candidate:
            self._candidate = serial
            self._count = 0
        self._count += 1
        if self._confirmed is not None and self._confirmed.unit_serial == serial:
            return self._confirmed
        if self._count < self._confirm_reads:
            return None
        reference = (
            None if self._evidence is None else self._evidence.record_frame(frame, calibration, now_s)
        )
        self._confirmed = UnitIdentity(
            unit_serial=serial, source=SerialSource.scanned, evidence=reference, at_s=now_s
        )
        return self._confirmed

    def from_spoken(self, text: str, now_s: float) -> UnitIdentity:
        """A dictated serial. Validated against the same pattern, with no frame to show."""
        return UnitIdentity(
            unit_serial=validate_serial(text, self._pattern),
            source=SerialSource.spoken,
            evidence=None,
            at_s=now_s,
        )

    def _serials(self, results: tuple[ScanResult, ...]) -> tuple[str, ...]:
        """The distinct payloads in this frame that look like serials."""
        serials: list[str] = []
        for result in results:
            try:
                serial = validate_serial(result.text.value, self._pattern)
            except SerialRefused:
                # A barcode that is not a serial is not an error — a bench has shipping
                # labels and asset tags on it. It is simply not this unit.
                continue
            if serial not in serials:
                serials.append(serial)
        return tuple(serials)


__all__ = [
    "SERIAL_REFUSED",
    "FrameEvidence",
    "IdentityResolver",
    "SerialRefused",
    "SerialSource",
    "UnitIdentity",
    "validate_serial",
]
