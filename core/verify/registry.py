"""Which verifier judges which kind of expected observation.

One mapping, and no default. `verifier_for` raises `UnknownObservationKind` rather than
falling back to something plausible: a kind nobody wrote a verifier for must stop the step,
because the alternative is a procedure that silently records a `PASS` for a check that never
ran. That is the whole reason this is a registry and not a `getattr`.

`PENDING_KINDS` is the honest half of the same idea: a kind this stage cannot judge yet is
named here rather than left to be discovered, and `tests/test_stage5_5_measurement.py` asserts
that every member of `ObservationKind` is either registered or listed. A kind that is neither
fails the suite the moment it is added. All seven are now registered, so the set is empty —
which is the Stage 5.5 → 6A gate and not merely tidiness.

Keyed by `str`, not by `ObservationKind`: the point of `verifier_for` is to be handed a
kind that may not be one, so the lookup has to accept anything a document can say.

The values are instances rather than classes because a verifier is stateless — no
`__init__`, nothing assigned to `self`, nothing accumulated between steps — which the tests
assert directly. That is what makes a module-level mapping of them a constant rather than
shared mutable state.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from core.verify.base import Verifier
from core.verify.confirm import OperatorConfirmVerifier
from core.verify.counting import CountVerifier
from core.verify.measurement import MeasurementVerifier
from core.verify.presence import AbsenceVerifier, PresenceVerifier
from core.verify.scan import SymbolVerifier
from core.verify.temporal import TemporalVerifier


class UnknownObservationKind(LookupError):
    """No verifier judges this kind of observation, so the step cannot be judged."""


VERIFIERS: Mapping[str, Verifier] = MappingProxyType(
    {
        "part_present": PresenceVerifier(),
        "part_absent": AbsenceVerifier(),
        "count": CountVerifier(),
        "measurement": MeasurementVerifier(),
        "operator_confirm": OperatorConfirmVerifier(),
        "symbol_present": SymbolVerifier(),
        "state_transition": TemporalVerifier(),
    }
)

#: Kinds `ObservationKind` declares that nothing here judges yet. Empty since Task 10 closed
#: `state_transition`, which is the Stage 5.5 → 6A gate: every kind a procedure can author is
#: now judged by something deterministic, so no step can be recorded as `PASS` by default.
#: Task 11 asserts the emptiness, so a seventh kind added later cannot arrive unjudged.
PENDING_KINDS: frozenset[str] = frozenset()


def verifier_for(kind: str) -> Verifier:
    """The verifier for one observation kind, or a refusal to guess."""
    verifier = VERIFIERS.get(kind)
    if verifier is None:
        raise UnknownObservationKind(
            f"no verifier judges {kind!r} observations; "
            f"registered: {sorted(VERIFIERS)}, pending: {sorted(PENDING_KINDS)}"
        )
    return verifier


__all__ = ["PENDING_KINDS", "VERIFIERS", "UnknownObservationKind", "verifier_for"]
