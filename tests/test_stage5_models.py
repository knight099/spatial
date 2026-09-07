"""Stage 5 Task 1: the authored document, and what it refuses to be.

Every rejection here is paired with the acceptance it is the negative of — a validator that
rejected everything would otherwise satisfy half this file.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from core.guidance.models import (
    Callout,
    ExpectedObservation,
    Part,
    PartState,
    Procedure,
    ProcedureStep,
    polygon_is_simple,
)
from core.world.timeline import Presence

SQUARE = ((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0))
BOWTIE = ((0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0))


def part(part_id: str = "body", *, marker_id: int | None = None) -> Part:
    return Part(
        id=part_id,
        number=f"PN-{part_id}",
        name=part_id.replace("_", " "),
        outline_mm=SQUARE,
        nominal_size_mm=(20.0, 20.0),
        marker_id=marker_id,
    )


def step(
    ordinal: int,
    *,
    step_id: str | None = None,
    parts: tuple[str, ...] = ("body",),
    observation: ExpectedObservation | None = None,
) -> ProcedureStep:
    return ProcedureStep(
        id=step_id or f"step-{ordinal}",
        ordinal=ordinal,
        title=f"Step {ordinal}",
        instruction=f"Do the {ordinal}th thing.",
        parts=parts,
        expected_observation=observation
        or ExpectedObservation(kind="part_present", part_id=parts[0] if parts else None),
    )


def procedure(*steps: ProcedureStep, revision: str = "A", parts: tuple[Part, ...] = ()) -> Procedure:
    return Procedure(
        id="valve",
        revision=revision,
        title="Valve assembly",
        product="V-100",
        steps=steps or (step(1),),
        parts=parts or (part(),),
    )


def test_a_well_formed_procedure_loads_and_answers_its_own_questions() -> None:
    doc = procedure(step(1), step(2), step(3))
    assert doc.total_steps == 3
    assert doc.step(2).id == "step-2"
    assert doc.part("body").number == "PN-body"
    with pytest.raises(KeyError, match="ordinal 4"):
        doc.step(4)
    with pytest.raises(KeyError, match="no part 'seat'"):
        doc.part("seat")


def test_procedure_rejects_a_gap_in_ordinals() -> None:
    """A skipped ordinal in a production record is unauditable."""
    with pytest.raises(ValidationError, match="ordinals must run 1..3"):
        procedure(step(1), step(2), step(4))


def test_procedure_rejects_a_repeated_ordinal() -> None:
    with pytest.raises(ValidationError, match="ordinals must run 1..2"):
        procedure(step(1, step_id="step-a"), step(1, step_id="step-b"))


def test_procedure_rejects_a_step_referencing_an_unknown_part() -> None:
    # The observation is deliberately part-free: otherwise the observation check below
    # would raise first, and deleting this one would leave the test green.
    confirm = ExpectedObservation(kind="operator_confirm")
    with pytest.raises(ValidationError, match="names unknown part 'seat'"):
        procedure(step(1, parts=("seat",), observation=confirm))


def test_procedure_rejects_an_observation_about_an_unknown_part() -> None:
    """An observation naming a part the document does not define cannot be verified."""
    stray = ExpectedObservation(kind="part_present", part_id="seat")
    with pytest.raises(ValidationError, match="expects unknown part 'seat'"):
        procedure(step(1, observation=stray))


def test_procedure_rejects_duplicate_step_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate step id 'step-x'"):
        procedure(step(1, step_id="step-x"), step(2, step_id="step-x"))


def test_procedure_rejects_duplicate_part_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate part id 'body'"):
        procedure(step(1), parts=(part(), part()))


def test_procedure_rejects_no_steps() -> None:
    with pytest.raises(ValidationError, match="at least one step"):
        Procedure(
            id="valve", revision="A", title="Valve", product="V-100", steps=(), parts=(part(),)
        )


def test_revision_is_required() -> None:
    """An unversioned procedure cannot produce an auditable record."""
    with pytest.raises(ValidationError):
        procedure(step(1), revision="")
    with pytest.raises(ValidationError):
        Procedure(  # type: ignore[call-arg]  # asserts the field has no default
            id="valve",
            title="Valve",
            product="V-100",
            steps=(step(1),),
            parts=(part(),),
        )
    assert procedure(step(1), revision="C").revision == "C"


def test_measurement_observation_requires_a_tolerance() -> None:
    """Stage 5.5 cannot judge a tolerance that was never stated."""
    with pytest.raises(ValidationError, match="tolerance_mm"):
        ExpectedObservation(kind="measurement", target=12.0)
    with pytest.raises(ValidationError, match="target"):
        ExpectedObservation(kind="measurement", tolerance_mm=0.5)
    accepted = ExpectedObservation(kind="measurement", target=12.0, tolerance_mm=0.5)
    assert accepted.target == 12.0
    assert accepted.tolerance_mm == 0.5


def test_a_tolerance_of_zero_is_refused() -> None:
    """Nothing measures to zero tolerance, so a step demanding it can never pass."""
    with pytest.raises(ValidationError):
        ExpectedObservation(kind="measurement", target=12.0, tolerance_mm=0.0)


def test_count_requires_a_target() -> None:
    with pytest.raises(ValidationError, match="count observation needs target"):
        ExpectedObservation(kind="count")
    assert ExpectedObservation(kind="count", target=4.0).target == 4.0


def test_state_transition_requires_both_ends() -> None:
    with pytest.raises(ValidationError, match="from_state and to_state"):
        ExpectedObservation(kind="state_transition", from_state=Presence.absent)
    both = ExpectedObservation(
        kind="state_transition", from_state=Presence.absent, to_state=Presence.present
    )
    assert (both.from_state, both.to_state) == (Presence.absent, Presence.present)


def test_symbol_present_requires_a_payload() -> None:
    with pytest.raises(ValidationError, match="expected_payload"):
        ExpectedObservation(kind="symbol_present")
    assert ExpectedObservation(kind="symbol_present", expected_payload="SN-7").expected_payload == (
        "SN-7"
    )


def test_operator_confirm_needs_nothing_else() -> None:
    """The one kind with no evidence: a person said so, and the record says who."""
    assert ExpectedObservation(kind="operator_confirm").part_id is None


def test_part_rejects_a_self_intersecting_outline() -> None:
    with pytest.raises(ValidationError, match="not a simple polygon"):
        Part(
            id="bowtie",
            number="PN-1",
            name="bowtie",
            outline_mm=BOWTIE,
            nominal_size_mm=(10.0, 10.0),
        )
    assert len(part().outline_mm) == 4


def test_part_rejects_fewer_than_three_points() -> None:
    with pytest.raises(ValidationError, match="at least 3 points"):
        Part(
            id="line",
            number="PN-2",
            name="line",
            outline_mm=((0.0, 0.0), (10.0, 0.0)),
            nominal_size_mm=(10.0, 1.0),
        )


def test_part_rejects_a_repeated_vertex() -> None:
    """A doubled vertex is a fold, and simplification would delete it silently."""
    with pytest.raises(ValidationError, match="not a simple polygon"):
        Part(
            id="folded",
            number="PN-3",
            name="folded",
            outline_mm=((0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (0.0, 10.0)),
            nominal_size_mm=(10.0, 10.0),
        )


def test_part_rejects_a_non_positive_nominal_size() -> None:
    with pytest.raises(ValidationError, match="nominal_size_mm must be positive"):
        Part(
            id="flat", number="PN-4", name="flat", outline_mm=SQUARE, nominal_size_mm=(20.0, 0.0)
        )


def test_polygon_is_simple_accepts_a_concave_outline_and_rejects_a_crossing_one() -> None:
    """Real parts are concave; the check must not be a convexity check in disguise."""
    ell = ((0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (10.0, 10.0), (10.0, 30.0), (0.0, 30.0))
    assert polygon_is_simple(ell) is True
    assert polygon_is_simple(BOWTIE) is False
    assert polygon_is_simple(((0.0, 0.0), (1.0, 1.0))) is False


def test_part_states_are_the_five_the_stage_promises() -> None:
    assert [state.value for state in PartState] == [
        "not_started",
        "staged",
        "installed",
        "verified",
        "failed",
    ]


def test_models_are_frozen() -> None:
    """A mid-run mutation would invalidate every record produced before it."""
    doc = procedure(step(1))
    frozen: tuple[tuple[BaseModel, str], ...] = (
        (doc, "title"),
        (doc.steps[0], "instruction"),
        (doc.parts[0], "number"),
        (doc.steps[0].expected_observation, "kind"),
        (Callout(text="Torque to 12 Nm", anchor_mm=(10.0, 10.0), kind="warning"), "text"),
    )
    for model, field in frozen:
        with pytest.raises(ValidationError):
            setattr(model, field, "edited")
    assert doc.title == "Valve assembly"
    assert doc.steps[0].instruction.endswith("thing.")
