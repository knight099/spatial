"""Stage 11 Task 1: a link is a hypothesis, and the type is what makes that true.

The trap this file is written against: every assertion below is about something a `Link` *cannot*
do, and a test that walks a renamed field finds nothing to complain about and passes. So each
negative is paired with a positive drawn from the same walk — the annotations really do hold
`basis` and `confidence`, the `ast` walk really does find a confidence being carried — and the
industrial assertion scans a **real build** rather than the source tree, because a build that
copied nothing at all would satisfy a source scan perfectly.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.do.untrusted import UntrustedSource, UntrustedText
from core.editions.manifest import INDUSTRIAL, Edition
from core.fusion.models import (
    MAX_DESCRIPTION_CHARS,
    Link,
    LinkBasis,
    LinkResult,
    OperatorConfirmation,
    UnlinkedReason,
    link_description,
)
from scripts.build_edition import build
from tests.test_stage6a_import_graph import STAGE11_PRUNED

REPO = Path(__file__).resolve().parent.parent
FUSION = REPO / "core" / "fusion"

#: A field name that would make a link into a judgement. None of these may exist on `Link`.
JUDGING_NAMES = frozenset({"passed", "ok", "verified", "true", "outcome", "verdict", "result"})

#: The five bases, by value. Exhaustive: a sixth member added later fails this rather than
#: quietly widening what a link may claim about itself.
EVERY_BASIS = frozenset(
    {
        "serial_match",
        "spatial_proximity",
        "temporal_coincidence",
        "operator_confirmed",
        "model_suggested",
    }
)

EVERY_REASON = frozenset(
    {
        "no_display_pose",
        "no_desk_calibration",
        "no_tree",
        "no_candidate",
        "ambiguous_candidates",
    }
)

DESK_LABEL = UntrustedText(value="bracket", source=UntrustedSource.vision_model)
SCREEN_LABEL = UntrustedText(value="Row 12: BRK-4471", source=UntrustedSource.host_screen)


def a_link(**overrides: object) -> Link:
    fields: dict[str, object] = {
        "id": "link-1",
        "desk_object_id": "object-7",
        "screen_element": "element-handle-3",
        "basis": LinkBasis.serial_match,
        "confidence": 0.9,
        "observed_at_s": 12.0,
        "description": link_description(DESK_LABEL, SCREEN_LABEL),
    }
    fields.update(overrides)
    return Link.model_validate(fields)


def python_files() -> list[Path]:
    return sorted(FUSION.rglob("*.py"))


def mentions_confidence(node: ast.stmt | ast.expr | ast.keyword) -> bool:
    """Whether this node carries a confidence around — declared, passed or read."""
    if isinstance(node, ast.keyword):
        return node.arg == "confidence"
    if isinstance(node, ast.AnnAssign):
        return ast.unparse(node.target) == "confidence"
    if isinstance(node, ast.Attribute):
        return node.attr == "confidence"
    return False


# --- The shape ----------------------------------------------------------------------------


def test_a_link_has_nowhere_to_write_an_outcome() -> None:
    """No field on `Link` could hold a judgement, and the walk that says so is not vacuous."""
    fields = Link.model_fields
    names = set(fields)
    assert names & JUDGING_NAMES == set(), sorted(names & JUDGING_NAMES)

    # The paired positive over the same walk: the fields that make a link arguable are there, so a
    # rename has not turned this test into an assertion about an empty mapping.
    assert {"basis", "confidence", "observed_at_s", "confirmed_by"} <= names, sorted(names)
    assert len(names) == 9, sorted(names)

    # And no annotation *is* one of verification's types, whatever the field is called.
    rendered = {name: str(field.annotation) for name, field in fields.items()}
    for name, annotation in rendered.items():
        for forbidden in ("Outcome", "Verdict", "UncertainReason", "ObservationResult"):
            assert forbidden not in annotation, (name, annotation)
    assert "LinkBasis" in rendered["basis"]
    assert "float" in rendered["confidence"]

    # `extra="forbid"`, so a caller cannot bolt an outcome on from outside either.
    with pytest.raises(ValidationError):
        a_link(passed=True)


def test_a_link_cannot_be_born_without_a_basis() -> None:
    """`LinkBasis` has no `unknown`, and a link with no basis does not validate."""
    assert {member.value for member in LinkBasis} == EVERY_BASIS
    assert "unknown" not in {member.value for member in LinkBasis}
    # The paired positive: the *absence* vocabulary does exist, and it is a different type.
    assert {member.value for member in UnlinkedReason} == EVERY_REASON

    with pytest.raises(ValidationError):
        Link.model_validate(
            {
                "id": "link-1",
                "desk_object_id": "object-7",
                "screen_element": "element-handle-3",
                "confidence": 0.9,
                "observed_at_s": 12.0,
                "description": link_description(DESK_LABEL, SCREEN_LABEL),
            }
        )
    # And a basis that is not one of the five is refused rather than coerced.
    with pytest.raises(ValidationError):
        a_link(basis="probably")

    # The paired positive over the same constructor: all five real ones are accepted.
    for basis in LinkBasis:
        if basis is LinkBasis.operator_confirmed:
            continue
        assert a_link(basis=basis).basis is basis


def test_confidence_is_bounded_and_never_collapsed() -> None:
    """Out of range at both ends raises, and no module here compares one against a literal."""
    for bad in (-0.01, 1.01, 2.0, -1.0):
        with pytest.raises(ValidationError):
            a_link(confidence=bad)
    # Both ends are legal values, so the bound is a bound and not an exclusion.
    assert a_link(confidence=0.0).confidence == pytest.approx(0.0)
    assert a_link(confidence=1.0).confidence == pytest.approx(1.0)

    # The `ast` half: nothing in the package compares a confidence with a number.
    compared: list[str] = []
    carried: list[str] = []
    for path in python_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Compare):
                left = ast.unparse(node.left)
                if "confidence" in left and any(
                    isinstance(operand, ast.Constant) and isinstance(operand.value, float | int)
                    for operand in node.comparators
                ):
                    compared.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
            elif isinstance(node, ast.stmt | ast.expr | ast.keyword) and mentions_confidence(
                node
            ):
                carried.append(f"{path.name}:{node.lineno}")
    assert compared == [], compared
    # The paired positive over the same walk: a confidence really is carried around in here, so
    # the absence above is an absence of comparisons and not an absence of the concept.
    assert len(carried) >= 1, carried


def test_a_confirmed_link_still_says_it_was_confirmed_by_a_person() -> None:
    """Both halves: the basis says a person did it, and the confirmation names which person."""
    who = OperatorConfirmation(principal_id="grace", confirmed_at_s=30.0)
    confirmed = a_link(basis=LinkBasis.operator_confirmed, confirmed_by=who)
    assert confirmed.basis is LinkBasis.operator_confirmed
    assert confirmed.confirmed_by is not None
    assert confirmed.confirmed_by.principal_id == "grace"
    assert confirmed.confirmed_by.confirmed_at_s == pytest.approx(30.0)

    # A promotion that dropped either half is refused, in both directions.
    with pytest.raises(ValidationError):
        a_link(basis=LinkBasis.serial_match, confirmed_by=who)
    with pytest.raises(ValidationError):
        a_link(basis=LinkBasis.operator_confirmed)

    # And a confirmation is not a verdict: there is nowhere on it to write one.
    assert set(OperatorConfirmation.model_fields) == {"principal_id", "confirmed_at_s"}


def test_a_links_description_is_untrusted() -> None:
    """Two untrusted endpoints make an untrusted description, with no laundering in the middle."""
    description = link_description(DESK_LABEL, SCREEN_LABEL)
    assert description.source is UntrustedSource.host_screen
    with pytest.raises(TypeError):
        f"{description}"
    rendered = description.as_display_text()
    assert "bracket" in rendered
    assert "BRK-4471" in rendered

    # A page choosing a very long title cannot make a description of any length it likes.
    shouted = UntrustedText(value="x" * 500, source=UntrustedSource.host_screen)
    long = link_description(DESK_LABEL, shouted)
    assert len(long.value) == MAX_DESCRIPTION_CHARS
    assert long.value.endswith("…")

    # And the field on `Link` is the same type, so a plain string cannot be stored there.
    with pytest.raises(ValidationError):
        a_link(description="bracket ↔ Row 12")


def test_a_refusal_carries_no_links_and_a_result_carries_no_refusal() -> None:
    """The `SceneUnderstanding` rule: "we could not tell" is not "there is nothing there"."""
    empty = LinkResult(reason=UnlinkedReason.ambiguous_candidates)
    assert empty.links == ()
    assert empty.reason is UnlinkedReason.ambiguous_candidates

    full = LinkResult(links=(a_link(),))
    assert len(full.links) == 1
    assert full.reason is None

    with pytest.raises(ValidationError):
        LinkResult(links=(a_link(),), reason=UnlinkedReason.no_candidate)
    with pytest.raises(ValidationError):
        LinkResult()


# --- The boundary -------------------------------------------------------------------------


def test_fusion_is_absent_from_the_industrial_artefact(tmp_path: Path) -> None:
    """Scanned off a real build, because a source scan cannot tell a build from a no-op."""
    assert INDUSTRIAL.excludes("core.fusion")
    assert INDUSTRIAL.excludes("core.fusion.models")

    out = tmp_path / "dist"
    artefact, code = build(edition=Edition.industrial, out=out, source=REPO, version="11-models")
    assert code == 0
    assert not (artefact / "core" / "fusion").exists()
    assert not list((artefact / "core").glob("fusion/*.py"))

    # The paired positive over the same artefact: verification *is* there, so this is an
    # assertion about one package and not about a build that copied nothing.
    assert (artefact / "core" / "verify" / "models.py").is_file()
    assert (artefact / "core" / "world" / "understanding.py").is_file()

    # And every Stage 11 test file is pruned, for the reason Stage 10's are. The direction
    # asserted here is the one that matters: nothing this stage wrote reaches the artefact.
    # `tests/test_stage11_architecture.py` asserts the set equality, once every file exists.
    shipped = {str(path.relative_to(artefact)) for path in (artefact / "tests").rglob("test_*.py")}
    assert shipped & STAGE11_PRUNED == set(), sorted(shipped & STAGE11_PRUNED)
    present = {str(path.relative_to(REPO)) for path in (REPO / "tests").glob("test_stage11_*.py")}
    assert present <= STAGE11_PRUNED, sorted(present - STAGE11_PRUNED)
    assert len(present) >= 1, sorted(present)
