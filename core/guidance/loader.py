"""Turning an authored document into a `Procedure`, and naming exactly what was wrong.

Two rules shape this module. **A procedure is data**: nothing in a field is ever evaluated,
formatted or interpolated, so a document is safe to accept from a customer's authoring tool
without trusting it. And **an unknown key is an error**: the failure mode this prevents is a
misspelt `callouts` that quietly drops a warning from a step, which no test would notice and
no operator could see.

The digest is what a production record names. Two operators following "valve-assembly rev C"
must be able to prove they followed the same bytes, so the hash is over the parsed document
in canonical form — key order in the file cannot change it, and a single character in an
instruction must.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from core.do.brokers.files import FileBroker
from core.guidance.models import Part, Procedure, ProcedureStep

TOP_LEVEL_KEYS: Final = frozenset({"id", "revision", "title", "product", "steps", "parts"})

# Image bytes in a procedure are refused by name, wherever they appear. `extra="forbid"` would
# already reject an unknown `image_bytes` key, but the message would say "unknown field" and
# an author would helpfully move the blob into a field that does exist — `instruction`, or a
# caption. What has to be said is where the bytes belong instead.
DATA_URI_PREFIX: Final = "data:"
# Long enough that no legitimate instruction, caption or part number reaches it, short enough
# that a thumbnail cannot hide under it.
MAX_TEXT_CHARS: Final = 2048
CONTENT_STORE_ADVICE: Final = (
    "image bytes never travel in a procedure: put them in the content store "
    "(core.guidance.content.ContentStore.put) and name the returned hash"
)


class ProcedureInvalid(ValueError):
    """An authored document that cannot be trusted, with the offending field named."""


def _describe(error: ErrorDetails) -> str:
    location = ".".join(str(part) for part in error["loc"])
    message = error["msg"]
    return f"{location}: {message}" if location else message


def _reasons(exc: ValidationError) -> str:
    return "; ".join(_describe(error) for error in exc.errors())


def _require_mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ProcedureInvalid(f"{where}: expected an object, got {type(value).__name__}")
    return value


def _require_sequence(value: object, where: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ProcedureInvalid(f"{where}: expected a list, got {type(value).__name__}")
    return value


def _load_part(raw: object, index: int) -> Part:
    fields = _require_mapping(raw, f"part {index + 1}")
    try:
        return Part.model_validate(fields)
    except ValidationError as exc:
        name = fields.get("id", index + 1)
        raise ProcedureInvalid(f"part {name!r}: {_reasons(exc)}") from exc


def _load_step(raw: object, index: int) -> ProcedureStep:
    fields = _require_mapping(raw, f"step {index + 1}")
    try:
        return ProcedureStep.model_validate(fields)
    except ValidationError as exc:
        # The ordinal as authored, not the position: an operator reading "step 4" in an
        # error wants the number printed on the paperwork.
        ordinal = fields.get("ordinal", index + 1)
        raise ProcedureInvalid(f"step {ordinal}: {_reasons(exc)}") from exc


def _reject_inline_bytes(value: object, where: str) -> None:
    """Walk the whole document refusing anything that is a payload rather than a field."""
    if isinstance(value, str):
        if value.startswith(DATA_URI_PREFIX):
            raise ProcedureInvalid(f"{where}: a data URI is not a value; {CONTENT_STORE_ADVICE}")
        if len(value) > MAX_TEXT_CHARS:
            raise ProcedureInvalid(
                f"{where}: {len(value)} characters, over the {MAX_TEXT_CHARS}-character limit "
                f"for any authored text; {CONTENT_STORE_ADVICE}"
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_inline_bytes(item, f"{where}.{key}" if where else str(key))
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_inline_bytes(item, f"{where}[{index}]")


def load_procedure(data: Mapping[str, object]) -> Procedure:
    """Validate an authored document. Pure: no I/O, no clock, no evaluation."""
    _reject_inline_bytes(data, "")
    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    if unknown:
        raise ProcedureInvalid(
            f"unknown top-level key(s) {unknown}; allowed keys are {sorted(TOP_LEVEL_KEYS)}"
        )
    missing = sorted(TOP_LEVEL_KEYS - set(data))
    if missing:
        raise ProcedureInvalid(f"missing top-level key(s) {missing}")
    parts = tuple(
        _load_part(raw, index) for index, raw in enumerate(_require_sequence(data["parts"], "parts"))
    )
    steps = tuple(
        _load_step(raw, index) for index, raw in enumerate(_require_sequence(data["steps"], "steps"))
    )
    try:
        return Procedure(
            id=str(data["id"]),
            revision=str(data["revision"]),
            title=str(data["title"]),
            product=str(data["product"]),
            steps=steps,
            parts=parts,
        )
    except ValidationError as exc:
        raise ProcedureInvalid(_reasons(exc)) from exc


def load_procedure_file(broker: FileBroker, session_id: str, handle_id: str) -> Procedure:
    """Read a procedure through the Stage 3 broker — by handle, never by path.

    A caller that could name a path could name any path. The broker already decided which
    files this session may read, and it enforces a size bound, so `UnknownHandle` and
    `FileTooLarge` propagate rather than being re-wrapped as a document problem.
    """
    raw = broker.read(session_id, handle_id)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProcedureInvalid(f"handle {handle_id!r} is not a JSON document: {exc}") from exc
    return load_procedure(_require_mapping(decoded, f"handle {handle_id!r}"))


def procedure_digest(procedure: Procedure) -> str:
    """SHA-256 over the canonical form, so a record can name the document it followed."""
    canonical = json.dumps(
        procedure.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
