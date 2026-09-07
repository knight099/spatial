"""Stage 5 Task 2: loading an authored procedure, and refusing an unauthored one."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from core.do.brokers.files import FileBroker, UnknownHandle
from core.guidance.loader import (
    ProcedureInvalid,
    load_procedure,
    load_procedure_file,
    procedure_digest,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"
LOADER = Path(inspect.getfile(load_procedure))

# The document is genuinely arbitrary JSON at this point: typing it as anything narrower
# would assert the schema the loader exists to check.
Document = dict[str, Any]


def document() -> Document:
    loaded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return copy.deepcopy(loaded)


def test_reference_procedure_loads() -> None:
    procedure = load_procedure(document())
    assert procedure.total_steps == 9
    assert len(procedure.parts) == 6
    assert procedure.revision == "C"
    measurements = [
        step.ordinal for step in procedure.steps if step.expected_observation.kind == "measurement"
    ]
    assert measurements == [3, 8]
    approvals = [step.ordinal for step in procedure.steps if step.requires_approver]
    assert approvals == [8]
    warnings = [
        callout.text
        for step in procedure.steps
        for callout in step.callouts
        if callout.kind == "warning"
    ]
    assert len(warnings) == 1
    assert "24 Nm" in warnings[0]


def test_unknown_top_level_key_is_rejected() -> None:
    """A typo'd field name must never silently disable a safety callout."""
    data = document()
    data["callout"] = "Do not exceed 24 Nm"
    with pytest.raises(ProcedureInvalid, match=r"unknown top-level key\(s\) \['callout'\]"):
        load_procedure(data)


def test_unknown_key_inside_a_step_is_rejected() -> None:
    data = document()
    data["steps"][6]["calouts"] = []
    with pytest.raises(ProcedureInvalid, match="calouts"):
        load_procedure(data)


def test_a_missing_top_level_key_is_named() -> None:
    data = document()
    del data["revision"]
    with pytest.raises(ProcedureInvalid, match=r"missing top-level key\(s\) \['revision'\]"):
        load_procedure(data)


def test_python_expression_in_a_field_is_just_a_string() -> None:
    """Procedures are data. Nothing in a field is ever evaluated, formatted or expanded."""
    data = document()
    hostile = "{{ os.system('rm -rf /') }} {value} %s"
    data["steps"][0]["instruction"] = hostile
    procedure = load_procedure(data)
    assert procedure.step(1).instruction == hostile

    source = LOADER.read_text(encoding="utf-8")
    for forbidden in ("eval(", "exec(", "Template", "format_map", "__import__"):
        assert forbidden not in source, forbidden
    # The positive half: the file this greps is the loader, not an empty read.
    assert "def load_procedure(" in source


def test_error_message_names_the_field_and_the_step() -> None:
    data = document()
    data["steps"][3]["expected_observation"] = {"kind": "measurement", "target": 12.0}
    with pytest.raises(ProcedureInvalid) as caught:
        load_procedure(data)
    message = str(caught.value)
    assert "tolerance" in message
    assert "step 4" in message


def test_error_message_names_the_offending_part() -> None:
    data = document()
    data["parts"][2]["outline_mm"] = [[0.0, 0.0], [8.0, 0.0]]
    with pytest.raises(ProcedureInvalid) as caught:
        load_procedure(data)
    # The loader's own prefix, not just the model's message: `startswith` is what makes
    # this test fail if the part is no longer named before the reason.
    assert str(caught.value).startswith("part 'stem':")
    assert "3 points" in str(caught.value)


def test_a_step_list_that_is_not_a_list_is_refused() -> None:
    data = document()
    data["steps"] = {"1": "stage the body"}
    with pytest.raises(ProcedureInvalid, match="expected a list, got dict"):
        load_procedure(data)


def test_digest_changes_when_any_field_changes() -> None:
    base = load_procedure(document())
    data = document()
    data["steps"][0]["instruction"] = data["steps"][0]["instruction"].replace("left", "leftt")
    changed = load_procedure(data)
    assert procedure_digest(base) != procedure_digest(changed)
    assert len(procedure_digest(base)) == 64


def _canonical(value: object) -> object:
    """Recursively key-sorted, computed here rather than imported: a digest checked with
    the same helper that produced it would only assert that the helper is deterministic."""
    if isinstance(value, dict):
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return value


def test_digest_is_sha256_of_the_key_sorted_document() -> None:
    """Pins the algorithm, so the digest cannot start depending on field declaration order."""
    procedure = load_procedure(document())
    expected = hashlib.sha256(
        json.dumps(
            _canonical(procedure.model_dump(mode="json")), separators=(",", ":"), sort_keys=False
        ).encode("utf-8")
    ).hexdigest()
    assert procedure_digest(procedure) == expected


def test_digest_is_stable_across_key_order() -> None:
    data = document()
    reordered: Document = {key: data[key] for key in reversed(list(data))}
    reordered["steps"] = [
        {key: step[key] for key in reversed(list(step))} for step in data["steps"]
    ]
    assert list(reordered) != list(data)
    assert procedure_digest(load_procedure(reordered)) == procedure_digest(load_procedure(data))


def test_digest_is_stable_across_step_order_in_the_file() -> None:
    """Ordinals carry the order, so a re-sorted file is the same document."""
    data = document()
    data["steps"] = list(reversed(data["steps"]))
    assert data["steps"][0]["ordinal"] == 9
    assert procedure_digest(load_procedure(data)) == procedure_digest(load_procedure(document()))


def test_loading_goes_through_the_broker_not_a_path() -> None:
    """A caller that could name a path could name any path."""
    signature = inspect.signature(load_procedure_file)
    annotations = [str(parameter.annotation) for parameter in signature.parameters.values()]
    assert annotations == ["FileBroker", "str", "str"]
    assert not any("Path" in annotation for annotation in annotations)
    assert "Path" not in str(signature.return_annotation)


def test_loading_through_the_broker_yields_the_same_document(tmp_path: Path) -> None:
    broker = FileBroker(tmp_path)
    handle = broker.create("session-1", "valve-assembly.json", FIXTURE.read_bytes())
    procedure = load_procedure_file(broker, "session-1", handle.id)
    assert procedure_digest(procedure) == procedure_digest(load_procedure(document()))
    with pytest.raises(UnknownHandle):
        load_procedure_file(broker, "session-2", handle.id)


def test_a_non_json_file_is_a_named_document_error(tmp_path: Path) -> None:
    broker = FileBroker(tmp_path)
    handle = broker.create("session-1", "notes.txt", b"stage the body, then the seat")
    with pytest.raises(ProcedureInvalid, match="not a JSON document"):
        load_procedure_file(broker, "session-1", handle.id)


def test_load_procedure_takes_a_mapping_and_performs_no_io() -> None:
    """Pure by signature and by behaviour: the fixture is read by the caller, not here."""
    signature = inspect.signature(load_procedure)
    assert list(signature.parameters) == ["data"]
    # A string, because this module and the loader both postpone annotations.
    assert signature.parameters["data"].annotation == "Mapping[str, object]"
