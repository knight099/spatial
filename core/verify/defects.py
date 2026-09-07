"""What was wrong with the unit, in a code somebody can count.

A `FAIL` says a step did not pass. It does not say what was wrong, and it does not say what
happened to the unit afterwards — and those two are the whole manufacturing question. Spec
§11.3's defect log is where an operator's knowledge of a failure stops being lost the moment
they move on.

Five decisions, each of which is a test in `tests/test_stage5_5_defects.py`:

- **A defect is coded, not written.** `code` comes from the customer's own `DefectCodeBook`,
  and an unknown code raises `UnknownDefectCode`. Free text alone cannot be counted, and a
  defect log that cannot be counted is a diary. The note is still there, beside the code,
  for everything a taxonomy cannot hold.
- **The code book's digest travels on every defect.** The digest is computed from the codes
  rather than handed in beside them (plan revision item 66): a digest a caller supplies can
  disagree with the list it claims to describe, which is exactly the silence it exists to
  prevent. A defect raised under an older book still reports that book's digest, so changing
  the list later cannot rewrite what a past record meant.
- **Nothing is ever removed, or edited.** A defect changes by *revision*: a new `Defect`
  value with the same `id`, one higher `revision`, and whoever decided it. There is no
  `delete`, no `remove`, no `purge`, and no setter — the transition history is the record.
- **A defect is inside the seal.** It lives on `ProductionRecord.defects`, which
  `canonical_bytes()` covers, so a defect log cannot be denied later. It is deliberately not
  a second store: two places holding the same defect can disagree, and the one holding the
  signature would lose.
- **The only authority a defect has over the flow is the seal.** An open or `undecided`
  *safety* defect refuses the seal (`DefectLog.blocking`). Nothing here holds a step, changes
  a verdict, or advances a procedure.

Who may set which disposition is decided in `core/verify/service.py`, beside every other
question about authority. This module is values and counting.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedSource, UntrustedText
from core.guidance.models import StepId
from core.verify.evidence import EvidenceRef
from core.verify.models import HASH_PATTERN, Decider

_ID_BYTES = 12


class DefectSeverity(StrEnum):
    """How much the defect matters. Ordered by how it is treated, not by a number.

    Only `safety` has authority over the seal. A severity scored 1 to 5 invites arithmetic —
    a mean severity across a shift is not a fact about any unit.
    """

    cosmetic = "cosmetic"
    functional = "functional"
    safety = "safety"


class Disposition(StrEnum):
    """What happened to the unit. `undecided` is the honest starting state.

    A defect raised the moment it is seen has no disposition yet, and defaulting to `rework`
    would record a decision nobody made.
    """

    undecided = "undecided"
    rework = "rework"
    scrap = "scrap"
    use_as_is = "use_as_is"
    quarantine = "quarantine"


#: The two dispositions that decide whether the unit ships as it stands or does not ship at
#: all. Both need an approver; `rework` and `quarantine` are within an operator's authority
#: because neither one ends the unit's story.
APPROVER_DISPOSITIONS = frozenset({Disposition.scrap, Disposition.use_as_is})


class UnknownDefectCode(ValueError):
    """A code that is not in this station's code book."""


class DefectNotFound(KeyError):
    """Nothing in this record has that defect id."""


def _new_id() -> str:
    return secrets.token_urlsafe(_ID_BYTES)


class DefectCodeBook:
    """The customer's defect codes, and a digest of exactly this list.

    Immutable: `codes` is a read-only view, so a caller cannot add a code after a defect has
    been raised under the digest that did not include it.
    """

    def __init__(self, codes: Mapping[str, str]) -> None:
        if not codes:
            raise ValueError(
                "a defect code book with no codes would refuse every defect; there is no "
                "default list, because a shipped taxonomy is somebody else's"
            )
        for code, description in codes.items():
            if not code.strip():
                raise ValueError("a defect code is a name, not blank")
            if not description.strip():
                raise ValueError(f"defect code {code!r} has no description")
        self._codes: dict[str, str] = dict(codes)
        self._digest = hashlib.sha256(
            json.dumps(
                self._codes, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("utf-8")
        ).hexdigest()

    @property
    def codes(self) -> Mapping[str, str]:
        return MappingProxyType(self._codes)

    @property
    def digest(self) -> str:
        """SHA-256 of this exact list of codes and descriptions."""
        return self._digest

    def describe(self, code: str) -> str:
        """The customer's own words for one code. Raises `UnknownDefectCode`."""
        try:
            return self._codes[code]
        except KeyError as missing:
            raise UnknownDefectCode(
                f"{code!r} is not a defect code at this station. The code book "
                f"({self._digest[:12]}…) has: " + ", ".join(sorted(self._codes)) + "."
            ) from missing


class Defect(BaseModel):
    """One thing wrong with one unit, at one revision of its own history.

    A defect is a *sequence* of these sharing an `id`: revision 1 is the raise, and every
    later revision is a disposition or a closure. Nothing is edited, so an auditor reading
    the record sees what was decided, when, and by whom, in the order it happened.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default_factory=_new_id, min_length=1)
    revision: int = Field(default=1, ge=1)
    unit_serial: str = Field(min_length=1)
    step_id: StepId = Field(min_length=1)
    code: str = Field(min_length=1)
    #: The digest of the code book `code` was read from, so a later change to the list cannot
    #: silently rewrite what a past defect meant.
    codebook_digest: str = Field(pattern=HASH_PATTERN)
    severity: DefectSeverity
    disposition: Disposition = Disposition.undecided
    #: An operator's own words. `UntrustedText`, so it is shown and stored and never read by
    #: a decision — `str()` on it raises.
    note: UntrustedText | None = None
    #: The `RecordEntry` this defect came out of, when it came out of one. `None` for a defect
    #: an operator noticed on a step that passed, which is most of the useful ones.
    entry_id: str | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    raised_by: Decider = Field(discriminator="kind")
    raised_at_s: float
    #: Who made *this* revision. `None` on the raise, required after it: a transition nobody
    #: signed is a transition nobody made.
    decided_by: Decider | None = Field(default=None, discriminator="kind")
    decided_at_s: float | None = None
    closed_at_s: float | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.note is not None and self.note.source is not UntrustedSource.operator_note:
            raise ValueError(
                f"a defect note is {UntrustedSource.operator_note.value!r} text, not "
                f"{self.note.source.value!r}; a model's own words must not arrive as an "
                f"operator's account of what was wrong"
            )
        first = self.revision == 1
        if first and (self.decided_by is not None or self.decided_at_s is not None):
            raise ValueError(
                f"defect {self.id!r} revision 1 is the raise; `raised_by` is who made it"
            )
        if not first and (self.decided_by is None or self.decided_at_s is None):
            raise ValueError(
                f"defect {self.id!r} revision {self.revision} changed something and names "
                f"nobody who decided it"
            )
        if self.closed_at_s is not None and self.closed_at_s < self.raised_at_s:
            raise ValueError(
                f"defect {self.id!r} was closed at {self.closed_at_s}, before it was raised "
                f"at {self.raised_at_s}"
            )
        return self

    @property
    def is_open(self) -> bool:
        """Whether anyone still owes this defect an answer."""
        return self.closed_at_s is None

    @property
    def blocks_seal(self) -> bool:
        """Whether this defect refuses the seal: a safety defect nobody has answered.

        Closing is deliberately not enough. Otherwise the way to seal a unit with a safety
        defect would be to close the defect, which is the shape of every laundering path in
        this package: the record would still be signed with `undecided` in it.
        """
        return self.severity is DefectSeverity.safety and (
            self.is_open or self.disposition is Disposition.undecided
        )


class DefectLog:
    """A read-only view over the defect revisions a record holds.

    Constructed from a tuple and holding no state of its own, so there is exactly one place a
    defect lives — inside the record, inside the seal. Every question below is asked of the
    *latest* revision of each defect, except `history`, which is the point of keeping them.
    """

    def __init__(self, defects: tuple[Defect, ...] = ()) -> None:
        self._defects = defects

    @property
    def revisions(self) -> tuple[Defect, ...]:
        """Every revision of every defect, in the order they were recorded."""
        return self._defects

    def latest(self) -> tuple[Defect, ...]:
        """One `Defect` per id — the newest revision — in the order they were first raised."""
        newest: dict[str, Defect] = {}
        for defect in self._defects:
            held = newest.get(defect.id)
            if held is None or defect.revision > held.revision:
                newest[defect.id] = defect
        return tuple(newest.values())

    def history(self, defect_id: str) -> tuple[Defect, ...]:
        """Every revision of one defect, oldest first. Raises `DefectNotFound`."""
        found = tuple(
            sorted(
                (defect for defect in self._defects if defect.id == defect_id),
                key=lambda defect: defect.revision,
            )
        )
        if not found:
            raise DefectNotFound(f"no defect {defect_id!r} in this record")
        return found

    def current(self, defect_id: str) -> Defect:
        """The revision that stands for one defect. Raises `DefectNotFound`."""
        return self.history(defect_id)[-1]

    def open_defects(self) -> tuple[Defect, ...]:
        return tuple(defect for defect in self.latest() if defect.is_open)

    def blocking(self) -> tuple[Defect, ...]:
        """The defects that refuse the seal. Empty is the only sealable answer."""
        return tuple(defect for defect in self.latest() if defect.blocks_seal)

    def for_step(self, step_id: StepId) -> tuple[Defect, ...]:
        return tuple(defect for defect in self.latest() if defect.step_id == step_id)

    def counts_by_severity(self) -> Mapping[DefectSeverity, int]:
        """Every severity, including the ones at zero: a missing key reads as unasked."""
        counts = dict.fromkeys(DefectSeverity, 0)
        for defect in self.latest():
            counts[defect.severity] += 1
        return MappingProxyType(counts)

    def counts_by_code(self) -> Mapping[str, int]:
        """Only the codes that occurred. This is what a Pareto chart is built from."""
        counts: dict[str, int] = {}
        for defect in self.latest():
            counts[defect.code] = counts.get(defect.code, 0) + 1
        return MappingProxyType(dict(sorted(counts.items())))

    def counts_by_disposition(self) -> Mapping[Disposition, int]:
        counts = dict.fromkeys(Disposition, 0)
        for defect in self.latest():
            counts[defect.disposition] += 1
        return MappingProxyType(counts)


__all__ = [
    "APPROVER_DISPOSITIONS",
    "Defect",
    "DefectCodeBook",
    "DefectLog",
    "DefectNotFound",
    "DefectSeverity",
    "Disposition",
    "UnknownDefectCode",
]
