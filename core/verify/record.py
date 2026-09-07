"""The per-unit production record: append-only while it is open, sealed when it is finished.

This is the artefact the product is sold on. A unit's record answers, a year later and without
the desk that made it, four questions: which document was followed, what was judged at every
step, who or what decided, and has anything changed since. Each of those is a field rather than
a convention.

- **Append-only, then sealed.** `append` returns a new record and raises `RecordSealed` once a
  seal exists. There is no method that edits or removes an entry, and `seal` refuses a record
  that already has one. Rework is expressed by appending another entry for the same step, not
  by replacing the one that failed — an auditor asking "was this reworked?" has to be able to
  see that it was.
- **The seal covers everything except itself.** `canonical_bytes` is deterministic JSON with
  sorted keys over every field but `seal`, so the HMAC binds the entries, their order, the
  procedure digest and the moment of sealing. Entry order is *not* sorted: two records with the
  same steps in a different order are different records.
- **A record with nothing in it has not passed.** `summary().overall` is `UNCERTAIN` for an
  empty record. The alternative — a vacuous `PASS` — is exactly the shape of a check that reads
  as success because nothing ran.
- **An operator resolution is counted apart from a machine pass.** Spec §7: an auditor
  comparing two stations needs to see how often the desk deferred to a person, and a summary
  that merged them would hide it.

The bytes live outside `core/`: `core/verify/persistence.py` holds the `RecordBackend` port.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.guidance.models import StepId
from core.verify.defects import Defect, DefectLog, DefectSeverity
from core.verify.evidence import EvidenceRef
from core.verify.identity import UnitIdentity
from core.verify.models import OperatorDecider, Outcome, Verdict

# The seal is a hex HMAC-SHA256, like every other digest in this codebase.
SEAL_PATTERN = r"^[0-9a-f]{64}$"

_ID_BYTES = 12


class RecordSealed(RuntimeError):
    """Someone tried to change a record that has been signed off."""


def _new_id() -> str:
    return secrets.token_urlsafe(_ID_BYTES)


class RecordEntry(BaseModel):
    """One step, judged once. `id` is what a defect refers to (Task 9).

    A `Verdict` carries no id of its own, deliberately: a verdict is a value, and giving it
    one would invite treating two identical judgements of two different units as one record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default_factory=_new_id, min_length=1)
    step_id: StepId = Field(min_length=1)
    step_ordinal: int = Field(ge=1)
    verdict: Verdict
    evidence: tuple[EvidenceRef, ...] = ()
    started_at_s: float
    completed_at_s: float
    operator_id: str = Field(min_length=1)
    #: Set only when a step required a second signature. Never derived from the operator.
    approver_id: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.completed_at_s < self.started_at_s:
            raise ValueError(
                f"entry {self.id!r}: completed_at_s {self.completed_at_s} is before "
                f"started_at_s {self.started_at_s}"
            )
        if self.approver_id is not None and self.approver_id == self.operator_id:
            raise ValueError(
                f"entry {self.id!r}: {self.operator_id!r} cannot approve their own work"
            )
        return self

    @property
    def decided_by_operator(self) -> bool:
        return isinstance(self.verdict.decider, OperatorDecider)


@dataclass(frozen=True)
class RecordSummary:
    """Counts by who decided what, and the one answer that gates shipping.

    `machine_pass` and `operator_resolved` are separate because they mean different things
    about the station, not because they mean different things about the unit.
    """

    total: int
    machine_pass: int
    operator_resolved: int
    fail: int
    uncertain: int
    overall: Outcome
    #: Defects are counted apart from verdicts and never folded into `overall`: a unit whose
    #: every step passed can still carry a cosmetic defect, and a summary that turned that
    #: into a `FAIL` would make the log something an operator learns not to use.
    defects_open: int = 0
    defects_by_severity: Mapping[DefectSeverity, int] = field(
        default_factory=lambda: MappingProxyType(dict.fromkeys(DefectSeverity, 0))
    )


class ProductionRecord(BaseModel):
    """Everything one unit's build is defensible by."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default_factory=_new_id, min_length=1)
    unit_serial: str = Field(min_length=1)
    procedure_id: str = Field(min_length=1)
    procedure_revision: str = Field(min_length=1)
    #: The digest of the exact document followed (`core.guidance.loader.procedure_digest`).
    #: An id and a revision name a document; only the digest names *this* document.
    procedure_digest: str = Field(pattern=SEAL_PATTERN)
    station_id: str = Field(min_length=1)
    #: How this unit was identified, when anything said. `None` rather than a defaulted
    #: `SerialSource.entered`: a record that claims a serial was typed when nobody recorded
    #: how it arrived is asserting something nobody observed. Covered by the seal, so a
    #: sealed record still says whether the serial was scanned or dictated.
    identity: UnitIdentity | None = None
    entries: tuple[RecordEntry, ...] = ()
    #: Every revision of every defect raised against this unit, in the order they happened.
    #: Inside the seal, because a defect log a station can deny is not a log. Not a separate
    #: store: two places holding the same defect can disagree, and the one holding the
    #: signature would lose.
    defects: tuple[Defect, ...] = ()
    started_at_s: float
    sealed_at_s: float | None = None
    seal: str | None = Field(default=None, pattern=SEAL_PATTERN)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if (self.seal is None) != (self.sealed_at_s is None):
            raise ValueError(
                "a sealed record carries both a seal and the moment it was sealed, or neither"
            )
        seen: set[str] = set()
        for entry in self.entries:
            if entry.id in seen:
                raise ValueError(f"record {self.id!r}: duplicate entry id {entry.id!r}")
            seen.add(entry.id)
        highest: dict[str, int] = {}
        for defect in self.defects:
            _check_revision(self.id, defect, highest.get(defect.id))
            highest[defect.id] = defect.revision
        return self

    @property
    def sealed(self) -> bool:
        return self.seal is not None

    def append(self, entry: RecordEntry) -> ProductionRecord:
        """A new record with one more entry. Rework appends; it does not replace."""
        if self.sealed:
            raise RecordSealed(
                f"record {self.id!r} was sealed at {self.sealed_at_s}; it cannot gain an entry"
            )
        # `model_copy` does not re-validate, so the uniqueness rule is asked here as well as in
        # the validator. Two entries with one id would make a defect ambiguous about what it
        # refers to.
        if any(existing.id == entry.id for existing in self.entries):
            raise ValueError(f"record {self.id!r}: duplicate entry id {entry.id!r}")
        return self.model_copy(update={"entries": (*self.entries, entry)})

    def log_defect(self, defect: Defect) -> ProductionRecord:
        """A new record with one more defect revision. Nothing is replaced.

        The same shape as `append`, and refused for the same two reasons: a sealed record
        cannot gain anything, and `model_copy` does not re-validate, so the revision rule is
        asked here as well as in the validator.
        """
        if self.sealed:
            raise RecordSealed(
                f"record {self.id!r} was sealed at {self.sealed_at_s}; it cannot gain a defect"
            )
        held = [existing.revision for existing in self.defects if existing.id == defect.id]
        _check_revision(self.id, defect, max(held) if held else None)
        return self.model_copy(update={"defects": (*self.defects, defect)})

    @property
    def defect_log(self) -> DefectLog:
        """The read-only view over this record's defects."""
        return DefectLog(self.defects)

    def entries_for(self, step_id: StepId) -> tuple[RecordEntry, ...]:
        """Every judgement of one step, in the order they were made."""
        return tuple(entry for entry in self.entries if entry.step_id == step_id)

    def summary(self) -> RecordSummary:
        """Counts, and the outcome that decides whether the unit may ship."""
        machine_pass = 0
        operator_resolved = 0
        fail = 0
        uncertain = 0
        for entry in self.entries:
            outcome = entry.verdict.outcome
            if outcome is Outcome.FAIL:
                fail += 1
            elif outcome is Outcome.UNCERTAIN:
                uncertain += 1
            elif entry.decided_by_operator:
                operator_resolved += 1
            else:
                machine_pass += 1
        if fail:
            overall = Outcome.FAIL
        elif uncertain or not self.entries:
            # An empty record has not passed anything. A vacuous PASS here is the exact shape
            # of a check that reads as success because nothing ran.
            overall = Outcome.UNCERTAIN
        else:
            overall = Outcome.PASS
        log = self.defect_log
        return RecordSummary(
            total=len(self.entries),
            machine_pass=machine_pass,
            operator_resolved=operator_resolved,
            fail=fail,
            uncertain=uncertain,
            overall=overall,
            defects_open=len(log.open_defects()),
            defects_by_severity=log.counts_by_severity(),
        )

    def canonical_bytes(self) -> bytes:
        """Deterministic JSON over every field but the seal.

        Same options as `core.guidance.loader.procedure_digest`, so a digest of a document and
        a seal of a record are the same kind of thing. Keys are sorted; entries are **not**,
        because their order is part of what is being attested.
        """
        payload = self.model_dump(mode="json", exclude={"seal"})
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")


def seal(record: ProductionRecord, secret: bytes, now_s: float) -> ProductionRecord:
    """Sign a finished record. Raises `RecordSealed` if it already has a seal."""
    if record.sealed:
        raise RecordSealed(f"record {record.id!r} was already sealed at {record.sealed_at_s}")
    if not secret:
        raise ValueError("an empty seal secret would sign every record identically")
    dated = record.model_copy(update={"sealed_at_s": now_s, "seal": None})
    return dated.model_copy(update={"seal": _mac(dated, secret)})


def verify_seal(record: ProductionRecord, secret: bytes) -> bool:
    """Whether the seal still matches the record. `False` for an unsealed one.

    Not an exception: "this record is not signed" and "this record has been altered" are both
    answers to the same question, and a caller that must not ship either should not have to
    catch one and test the other.
    """
    if record.seal is None:
        return False
    return hmac.compare_digest(record.seal, _mac(record, secret))


def _check_revision(record_id: str, defect: Defect, held: int | None) -> None:
    """One defect's revisions run 1, 2, 3 … in the order they are recorded.

    Without this, a record could hold revision 3 of a defect whose 1 and 2 nobody ever wrote,
    and the transition history — the reason revisions exist — would have a hole in it that
    reads exactly like a defect that was raised already dispositioned.
    """
    expected = 1 if held is None else held + 1
    if defect.revision != expected:
        raise ValueError(
            f"record {record_id!r}: defect {defect.id!r} revision {defect.revision} follows "
            f"{'nothing' if held is None else held}; expected {expected}"
        )


def _mac(record: ProductionRecord, secret: bytes) -> str:
    return hmac.new(secret, record.canonical_bytes(), hashlib.sha256).hexdigest()


__all__ = [
    "SEAL_PATTERN",
    "ProductionRecord",
    "RecordEntry",
    "RecordSealed",
    "RecordSummary",
    "seal",
    "verify_seal",
]
