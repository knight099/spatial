"""Stage 5.5 Task 1: the verdict models, and the four things they refuse to represent.

An unexplained `UNCERTAIN`, an unevidenced machine `PASS`, an operator resolution with no
note, and a boolean outcome. Each is a validation error rather than a review guideline,
because each is one line of plausible code away in the stages that follow.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.do.identity import Role
from core.verify.models import (
    MachineDecider,
    Measurement,
    ObservationResult,
    OperatorDecider,
    Outcome,
    UncertainReason,
    Verdict,
)

HASH = "a" * 64
MACHINE = MachineDecider(verifier="presence", version="1.0")


def operator(note: str = "Inspected by hand; the seat is clean.") -> OperatorDecider:
    return OperatorDecider(principal_id="ada", role=Role.approver, note=note)


def verdict(**overrides: object) -> Verdict:
    """A valid machine PASS, so each test can invalidate exactly one thing."""
    fields: dict[str, object] = {
        "outcome": Outcome.PASS,
        "decider": MACHINE,
        "calibration_id": "cal-1",
        "calibration_p95_mm": 1.5,
        "evidence_hash": HASH,
        "decided_at_s": 12.5,
    }
    fields.update(overrides)
    return Verdict.model_validate(fields)


def test_uncertain_requires_a_reason() -> None:
    """An UNCERTAIN with no reason tells the operator nothing to do about it."""
    with pytest.raises(ValidationError, match="needs a reason"):
        verdict(outcome=Outcome.UNCERTAIN, evidence_hash=None)

    # The positive half: with a reason it constructs, so the rule is about the reason and
    # not about UNCERTAIN being unrepresentable.
    explained = verdict(
        outcome=Outcome.UNCERTAIN,
        reason=UncertainReason.occluded,
        evidence_hash=None,
    )
    assert explained.outcome is Outcome.UNCERTAIN
    assert explained.reason is UncertainReason.occluded


def test_pass_may_not_carry_a_reason() -> None:
    """A reason on a decided outcome would read as a hedge on a judgement."""
    with pytest.raises(ValidationError, match="must not carry an uncertainty reason"):
        verdict(reason=UncertainReason.occluded)
    with pytest.raises(ValidationError, match="must not carry an uncertainty reason"):
        verdict(outcome=Outcome.FAIL, reason=UncertainReason.occluded, evidence_hash=None)


def test_machine_pass_requires_evidence() -> None:
    """An unevidenced pass cannot be defended in an audit."""
    with pytest.raises(ValidationError, match="needs an evidence hash"):
        verdict(evidence_hash=None)

    # A machine FAIL and an operator PASS are both allowed without one: the fail is
    # evidenced by the service in practice, and a person's resolution rests on their note.
    assert verdict(outcome=Outcome.FAIL, evidence_hash=None).evidence_hash is None
    assert verdict(decider=operator(), evidence_hash=None).evidence_hash is None


def test_operator_resolution_requires_a_note() -> None:
    with pytest.raises(ValidationError):
        OperatorDecider(principal_id="ada", role=Role.approver, note="")
    with pytest.raises(ValidationError):
        OperatorDecider(principal_id="", role=Role.approver, note="Looks right.")

    signed = verdict(decider=operator())
    assert isinstance(signed.decider, OperatorDecider)
    assert signed.decider.principal_id == "ada"
    assert signed.decider.role is Role.approver
    assert len(signed.decider.note) > 0


def test_outcome_values_are_the_literal_audit_strings() -> None:
    """These strings are read by people, out of a sealed record, years later."""
    assert Outcome.PASS.value == "PASS"
    assert Outcome.FAIL.value == "FAIL"
    assert Outcome.UNCERTAIN.value == "UNCERTAIN"
    assert len(tuple(Outcome)) == 3
    assert verdict().model_dump()["outcome"] == "PASS"


def test_no_boolean_coercion() -> None:
    """`if verdict:` must not be a truth test on a three-state value.

    Nothing in the class hierarchy may define `__bool__`, `__len__` or a `passed`-shaped
    property: each would let an UNCERTAIN read as truthy at a call site that looks correct.
    """
    hierarchy = [klass for klass in type(verdict()).__mro__ if klass is not object]
    for klass in hierarchy:
        assert "__bool__" not in vars(klass), klass
        assert "__len__" not in vars(klass), klass

    names = {name for klass in hierarchy for name in vars(klass)}
    for forbidden in ("passed", "ok", "is_pass", "succeeded"):
        assert forbidden not in names, forbidden

    # The positive half: the hierarchy really was walked, and the fields are on it.
    assert len(hierarchy) >= 2
    assert "outcome" in Verdict.model_fields


def test_decider_is_exactly_one_kind() -> None:
    """A payload naming a verifier *and* a principal is an error, not a merge."""
    with pytest.raises(ValidationError):
        verdict(
            decider={
                "kind": "machine",
                "verifier": "presence",
                "version": "1.0",
                "principal_id": "ada",
            }
        )
    with pytest.raises(ValidationError):
        verdict(decider={"kind": "operator", "principal_id": "ada", "role": "approver"})

    assert isinstance(verdict().decider, MachineDecider)
    assert isinstance(verdict(decider=operator()).decider, OperatorDecider)


def test_verdict_is_frozen() -> None:
    decided = verdict()
    with pytest.raises(ValidationError):
        decided.outcome = Outcome.FAIL  # type: ignore[misc]  # asserts the runtime guard
    assert decided.outcome is Outcome.PASS


def test_an_evidence_hash_is_a_sha256_or_nothing() -> None:
    """A field that would accept "see the photograph" is not a reference to anything."""
    for rejected in ("", "see the photograph", "A" * 64, "a" * 63, "a" * 65):
        with pytest.raises(ValidationError):
            verdict(evidence_hash=rejected)
    assert len(verdict(evidence_hash=HASH).evidence_hash or "") == 64


def test_an_observation_result_cannot_name_a_decider_or_a_calibration() -> None:
    """A verifier has nowhere to sign, and nowhere to understate its own error.

    This is the plan's revision item 3: the base class does not overwrite these fields
    after the fact, it mints the verdict from a value that never had them.
    """
    fields = set(ObservationResult.model_fields)
    assert fields == {"outcome", "reason", "measurement", "evidence_hash"}
    for absent in ("decider", "calibration_id", "calibration_p95_mm", "decided_at_s"):
        assert absent not in fields
        with pytest.raises(ValidationError):
            ObservationResult.model_validate({"outcome": "PASS", absent: "anything"})


def test_an_observation_result_obeys_the_same_reason_rule() -> None:
    """One rule, one implementation, so the two models cannot drift apart."""
    with pytest.raises(ValidationError, match="needs a reason"):
        ObservationResult(outcome=Outcome.UNCERTAIN)
    with pytest.raises(ValidationError, match="must not carry an uncertainty reason"):
        ObservationResult(outcome=Outcome.FAIL, reason=UncertainReason.occluded)
    assert ObservationResult(
        outcome=Outcome.UNCERTAIN, reason=UncertainReason.sensor_unavailable
    ).reason is UncertainReason.sensor_unavailable


def test_a_measurement_carries_its_target_and_tolerance() -> None:
    """Bounded on both sides of the tolerance, and `None` when none was stated."""
    inside = Measurement(value=50.4, unit="mm", target=50.0, tolerance=0.5)
    outside = Measurement(value=50.6, unit="mm", target=50.0, tolerance=0.5)
    unstated = Measurement(value=50.4, unit="mm")

    assert inside.within_tolerance is True
    assert outside.within_tolerance is False
    assert unstated.within_tolerance is None
    # The edge is inclusive, and stated as a number rather than left to a comparison.
    assert Measurement(value=50.5, unit="mm", target=50.0, tolerance=0.5).within_tolerance is True

    with pytest.raises(ValidationError):
        Measurement(value=1.0, unit="mm", target=1.0, tolerance=0.0)


def test_a_measurement_has_no_boolean_unit() -> None:
    """There is no boolean measurement — the plan's revision item 18."""
    for unit in ("mm", "count", "state"):
        assert Measurement(value=1.0, unit=unit).unit == unit  # type: ignore[arg-type]
    for rejected in ("bool", "boolean", "px", "m"):
        with pytest.raises(ValidationError):
            Measurement.model_validate({"value": 1.0, "unit": rejected})


def test_every_uncertain_reason_is_namable_in_a_record() -> None:
    """Counted per station, so each must be a stable string an auditor can group by."""
    values = tuple(reason.value for reason in UncertainReason)
    assert len(values) == 7
    assert len(set(values)) == 7
    assert "insufficient_calibration_accuracy" in values
    assert all(value == value.lower() and " " not in value for value in values)
