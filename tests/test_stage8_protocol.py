"""Stage 8 Task 3: what an app can say, and — mostly — what it cannot.

Most of this file asserts absences, so most of it walks the union's annotations rather than naming
fields by hand: a field added in a year is caught by a walk and invisible to a list. Each walk is
paired with an assertion that it found the union, because a walk that visited nothing would satisfy
every "no such field" test perfectly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from core.do.tokens import Capability
from core.do.untrusted import UntrustedSource, UntrustedText
from core.sdk import protocol as protocol_module
from core.sdk.manifest import API_VERSION
from core.sdk.protocol import (
    MAX_ELEMENTS_PER_PANEL,
    MAX_JSON_DEPTH,
    MAX_MESSAGE_BYTES,
    MESSAGE_TYPES,
    AppElement,
    AppElementKind,
    AppInputEvent,
    AppInputKind,
    AppMessage,
    CallSkill,
    Input,
    Log,
    LogLevel,
    ProtocolError,
    Ready,
    SetPanelElements,
    SkillResult,
    Started,
    Stopping,
    app_text,
    decode,
    encode,
)
from core.surface.scene import RectMM

PANEL_RECT = RectMM(x_mm=0.0, y_mm=0.0, w_mm=40.0, h_mm=20.0)

#: One of every message type, so the round-trip test can be parametrised over the union itself.
SAMPLES: dict[type[BaseModel], AppMessage] = {
    Ready: Ready(api_version=API_VERSION),
    SetPanelElements: SetPanelElements(
        panel_id="panel-1",
        elements=(
            AppElement(id="root", kind=AppElementKind.rect, bounds_mm=PANEL_RECT),
            AppElement(
                id="label",
                kind=AppElementKind.text,
                bounds_mm=PANEL_RECT,
                text="12.4 Nm",  # type: ignore[arg-type]  # the wrapping validator is the subject
            ),
        ),
    ),
    CallSkill: CallSkill(call_id="c1", skill="files.read", arguments={"handle": "h1"}),
    Log: Log(
        level=LogLevel.warning,
        message="the reading looked stale",  # type: ignore[arg-type]  # same wrapping validator
    ),
    Started: Started(
        panel_id="panel-1",
        size_mm=(160.0, 120.0),
        capabilities=frozenset({Capability.surface_write}),
    ),
    Input: Input(
        panel_id="panel-1",
        event=AppInputEvent(kind=AppInputKind.dwell_progress, point_mm=(10.0, 5.0), progress=0.4),
    ),
    SkillResult: SkillResult(call_id="c1", ok=True, value={"bytes": 12}),
    Stopping: Stopping(reason="the operator closed the panel"),
}


def nested_models() -> tuple[type[BaseModel], ...]:
    """Every model reachable from the union, including `AppElement` and `AppInputEvent`."""
    found: dict[str, type[BaseModel]] = {}
    pending: list[type[BaseModel]] = list(MESSAGE_TYPES)
    while pending:
        model = pending.pop()
        if model.__name__ in found:
            continue
        found[model.__name__] = model
        for leaf in (
            leaf for field in model.model_fields.values() for leaf in leaves(field.annotation)
        ):
            if isinstance(leaf, type) and issubclass(leaf, BaseModel):
                pending.append(leaf)
    return tuple(found.values())


def leaves(annotation: object) -> tuple[object, ...]:
    """Every type mentioned in an annotation, recursion-safe.

    `pydantic.JsonValue` is defined recursively, so a naive `get_args` walk does not terminate;
    the identity set is what makes this a walk rather than a hang.
    """
    seen: set[int] = set()
    out: list[object] = []
    stack: list[object] = [annotation]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        out.append(current)
        origin = get_origin(current)
        if origin is not None and origin is not Union:
            out.append(origin)
        stack.extend(get_args(current))
    return tuple(out)


def every_field() -> tuple[tuple[str, str, object], ...]:
    """(model, field, annotation) for every field of every model the protocol can carry."""
    return tuple(
        (model.__name__, name, field.annotation)
        for model in nested_models()
        for name, field in model.model_fields.items()
    )


# --- The walk found the union. ---------------------------------------------------


def test_the_annotation_walk_covers_the_whole_protocol() -> None:
    """The paired positive every absence assertion below rests on."""
    models = {model.__name__ for model in nested_models()}
    assert len(MESSAGE_TYPES) == 8, sorted(model.__name__ for model in MESSAGE_TYPES)
    assert {"AppElement", "AppInputEvent", "UntrustedText", "RectMM"} <= models, sorted(models)
    fields = every_field()
    assert len(fields) > 25, len(fields)
    # And a field that *is* there is found by the walk, so `every_field` reads annotations.
    assert ("AppInputEvent", "progress", float) in fields


# --- Panel-local coordinates. ---------------------------------------------------


def test_app_element_coordinates_are_panel_local() -> None:
    """An app cannot express a desk coordinate, so it cannot ask to draw outside its panel."""
    assert set(AppElement.model_fields) == {
        "id",
        "kind",
        "bounds_mm",
        "z",
        "text",
        "image_hash",
        "interactive",
    }
    # `bounds_mm` is the only geometry, and there is no desk frame named anywhere in the union.
    for model, name, _ in every_field():
        assert "desk" not in name, (model, name)
        assert name not in {"origin_mm", "desk_mm", "frame", "transform"}, (model, name)

    # A rectangle larger than any panel is *accepted* here and clipped by the host in Task 4:
    # refusing it at the protocol would tell an app how big its panel is before it is told, and a
    # panel can be resized under a running app.
    huge = AppElement(
        id="wide", kind=AppElementKind.rect, bounds_mm=RectMM(x_mm=0, y_mm=0, w_mm=5000, h_mm=5000)
    )
    assert huge.bounds_mm.w_mm == 5000.0
    # What it cannot do is raise itself out of the panel's band, because `z` is bounded.
    with pytest.raises(ValidationError):
        AppElement(id="over", kind=AppElementKind.rect, bounds_mm=PANEL_RECT, z=10_000)
    assert AppElement(id="ok", kind=AppElementKind.rect, bounds_mm=PANEL_RECT, z=99).z == 99


# --- Untrusted text. ------------------------------------------------------------


def test_app_text_is_untrusted() -> None:
    text = app_text("12.4 Nm")
    assert isinstance(text, UntrustedText)
    assert text.source is UntrustedSource.third_party_app
    assert text.as_display_text() == "12.4 Nm"
    with pytest.raises(TypeError):
        f"the reading is {text}"  # Stage 3's defence: no accidental interpolation.


def test_a_plain_string_from_an_app_is_wrapped_not_accepted() -> None:
    """Both text-carrying fields, because the one that was forgotten is the one that matters."""
    element = AppElement(
        id="label",
        kind=AppElementKind.text,
        bounds_mm=PANEL_RECT,
        text="hello",  # type: ignore[arg-type]  # asserts the runtime wrapping below
    )
    assert isinstance(element.text, UntrustedText)
    assert element.text.source is UntrustedSource.third_party_app
    logged = Log(
        level=LogLevel.info,
        message="started",  # type: ignore[arg-type]  # asserts the runtime wrapping below
    )
    assert isinstance(logged.message, UntrustedText)
    assert logged.message.source is UntrustedSource.third_party_app
    # And it survives the wire: a decoded message's text is `UntrustedText` too, which is where
    # a wrapper applied only in Python would quietly stop working.
    round_tripped = decode(encode(element_message(element)))
    assert isinstance(round_tripped, SetPanelElements)
    assert isinstance(round_tripped.elements[0].text, UntrustedText)
    assert round_tripped.elements[0].text.source is UntrustedSource.third_party_app


def element_message(element: AppElement) -> SetPanelElements:
    return SetPanelElements(panel_id="panel-1", elements=(element,))


def test_an_app_cannot_forge_the_source_of_its_own_text() -> None:
    """A string claiming to be a camera read is still a string an app sent."""
    payload = {
        "type": "set_panel_elements",
        "panel_id": "panel-1",
        "elements": [
            {
                "id": "label",
                "kind": "text",
                "bounds_mm": {"x_mm": 0, "y_mm": 0, "w_mm": 10, "h_mm": 5},
                "text": {"value": "PASS", "source": "camera_ocr"},
            }
        ],
    }
    message = decode(json.dumps(payload).encode("utf-8"))
    assert isinstance(message, SetPanelElements)
    text = message.elements[0].text
    assert text is not None
    assert text.source is UntrustedSource.third_party_app, text.source
    assert text.value == "PASS"  # The text itself is kept; only the provenance is overwritten.
    # The other text-carrying field, over the same wire, because one of the two is where this
    # would have been forgotten.
    logged = decode(
        json.dumps(
            {"type": "log", "level": "info", "message": {"value": "PASS", "source": "camera_ocr"}}
        ).encode("utf-8")
    )
    assert isinstance(logged, Log)
    assert logged.message.source is UntrustedSource.third_party_app


# --- Input. ---------------------------------------------------------------------


def test_input_event_carries_no_hand_identity() -> None:
    """Pinned by name: a future field has to change this test, which is the point of it."""
    assert set(AppInputEvent.model_fields) == {"kind", "point_mm", "progress"}
    assert tuple(kind.value for kind in AppInputKind) == (
        "enter",
        "leave",
        "dwell_progress",
        "activate",
    )
    for model, name, annotation in every_field():
        for forbidden in ("hand", "landmark", "wrist", "body", "principal", "operator", "gesture"):
            assert forbidden not in name.lower(), (model, name)
        assert "HandState" not in str(annotation), (model, name)
        assert "BodyState" not in str(annotation), (model, name)
    # And no clock: `progress` is a fraction, and it is bounded on both sides.
    with pytest.raises(ValidationError):
        AppInputEvent(kind=AppInputKind.dwell_progress, point_mm=(0.0, 0.0), progress=1.5)
    with pytest.raises(ValidationError):
        AppInputEvent(kind=AppInputKind.dwell_progress, point_mm=(0.0, 0.0), progress=-0.1)
    assert AppInputEvent(kind=AppInputKind.activate, point_mm=(1.0, 2.0)).progress == 0.0


# --- Absences. ------------------------------------------------------------------


def test_no_message_type_can_carry_a_filesystem_path() -> None:
    for model, name, annotation in every_field():
        assert Path not in leaves(annotation), (model, name)
        assert name.lower() not in {"path", "file", "dir", "directory", "url", "uri", "cwd"}, (
            model,
            name,
        )
    # The paired positive: an app *does* have a way to name a bundled picture, so the absence
    # above is a boundary rather than a protocol with nothing in it.
    assert "image_hash" in AppElement.model_fields


def test_no_message_type_can_carry_image_bytes() -> None:
    for model, name, annotation in every_field():
        assert bytes not in leaves(annotation), (model, name)
        assert bytearray not in leaves(annotation), (model, name)
    # A hash is a 64-character hex string and nothing else, so the field cannot smuggle a payload.
    with pytest.raises(ValidationError):
        AppElement(id="p", kind=AppElementKind.image_ref, bounds_mm=PANEL_RECT, image_hash="nope")
    assert (
        AppElement(
            id="p", kind=AppElementKind.image_ref, bounds_mm=PANEL_RECT, image_hash="a" * 64
        ).image_hash
        == "a" * 64
    )


def test_an_element_kind_must_carry_what_it_needs_and_nothing_it_does_not() -> None:
    with pytest.raises(ValidationError):
        AppElement(id="t", kind=AppElementKind.text, bounds_mm=PANEL_RECT)
    with pytest.raises(ValidationError):
        AppElement(id="i", kind=AppElementKind.image_ref, bounds_mm=PANEL_RECT)
    with pytest.raises(ValidationError):
        AppElement(id="r", kind=AppElementKind.rect, bounds_mm=PANEL_RECT, image_hash="a" * 64)
    # All four kinds are constructible, so the rules above are per-kind rather than a wall.
    assert len(tuple(AppElementKind)) == 4
    assert AppElement(id="ln", kind=AppElementKind.line, bounds_mm=PANEL_RECT).kind is (
        AppElementKind.line
    )


def test_an_element_cannot_choose_the_desks_colours() -> None:
    """The desk's palette is the customer's `Theme`; an app that could pick would imitate a
    warning."""
    for name in ("style", "colour", "color", "fill", "stroke", "font", "dash"):
        assert name not in AppElement.model_fields, name
    with pytest.raises(ValidationError):
        AppElement(
            id="r",
            kind=AppElementKind.rect,
            bounds_mm=PANEL_RECT,
            style={"fill": "#ff0000"},  # type: ignore[call-arg]  # asserts extra="forbid" at runtime
        )


def test_every_message_forbids_an_extra_field() -> None:
    for model in nested_models():
        if model in (UntrustedText, RectMM):
            continue  # Not this package's models; their own suites pin their config.
        assert model.model_config.get("extra") == "forbid", model.__name__
        assert model.model_config.get("frozen") is True, model.__name__


# --- The wire. ------------------------------------------------------------------


@pytest.mark.parametrize("message_type", MESSAGE_TYPES, ids=lambda t: t.__name__)
def test_encode_decode_round_trip_for_every_message_type(message_type: type[BaseModel]) -> None:
    """Parametrised over the union, so a type added without a sample fails here."""
    sample = SAMPLES[message_type]
    line = encode(sample)
    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1
    assert decode(line) == sample
    assert type(decode(line)) is message_type


def test_the_samples_cover_the_union() -> None:
    assert set(SAMPLES) == set(MESSAGE_TYPES)


def test_unknown_message_type_is_a_protocol_error() -> None:
    with pytest.raises(ProtocolError) as refusal:
        decode(b'{"type": "please_pass_this_step"}')
    assert "please_pass_this_step" in str(refusal.value)
    with pytest.raises(ProtocolError):
        decode(b'{"api_version": 1}')  # No discriminator at all.
    # The paired positive: a known type on the same path decodes.
    assert decode(b'{"type": "ready", "api_version": 1}') == Ready(api_version=API_VERSION)


@pytest.mark.parametrize("data", [b"", b"   \n", b"not json", b"[1, 2]", b"null", b"\xff\xfe"])
def test_bytes_that_are_not_a_message_raise_protocol_error(data: bytes) -> None:
    with pytest.raises(ProtocolError):
        decode(data)


def test_oversized_message_is_rejected_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 4 MB line costs a length check, not a parse."""
    parses: list[int] = []
    real = protocol_module._MESSAGES

    class Counting:
        def validate_json(self, data: bytes) -> object:
            parses.append(len(data))
            return real.validate_json(data)

    monkeypatch.setattr(protocol_module, "_MESSAGES", Counting())
    oversized = b'{"type": "log", "level": "info", "message": "' + b"x" * 4_000_000 + b'"}'
    assert len(oversized) > MAX_MESSAGE_BYTES
    with pytest.raises(ProtocolError) as refusal:
        decode(oversized)
    assert str(MAX_MESSAGE_BYTES) in str(refusal.value)
    assert parses == []
    # Paired positive through the same spy: a message under the limit does reach the parser, so
    # the empty list is an ordering rather than a parser that is never called.
    assert decode(b'{"type": "ready", "api_version": 1}') == Ready(api_version=API_VERSION)
    assert len(parses) == 1


def test_encode_accepts_what_fits_and_refuses_what_does_not() -> None:
    """The same ceiling in the other direction: the host does not send what it would refuse."""
    assert len(encode(Stopping(reason="x" * 200))) < MAX_MESSAGE_BYTES
    enormous = SetPanelElements(
        panel_id="panel-1",
        elements=tuple(
            AppElement(
                id=f"e{index}",
                kind=AppElementKind.text,
                bounds_mm=PANEL_RECT,
                text="y" * 400,  # type: ignore[arg-type]  # wrapped at runtime
            )
            for index in range(1000)
        ),
    )
    with pytest.raises(ProtocolError) as refusal:
        encode(enormous)
    assert str(MAX_MESSAGE_BYTES) in str(refusal.value)


def test_decode_rejects_deeply_nested_json() -> None:
    depth = MAX_JSON_DEPTH + 5
    nested = b'{"type": "call_skill", "call_id": "c", "skill": "s", "arguments": {"a": '
    nested += b"[" * depth + b"1" + b"]" * depth + b"}}"
    with pytest.raises(ProtocolError) as refusal:
        decode(nested)
    assert str(MAX_JSON_DEPTH) in str(refusal.value)
    # Just inside the limit is accepted, so the rule is a depth limit and not a refusal of nesting.
    shallow = b'{"type": "call_skill", "call_id": "c", "skill": "s", "arguments": {"a": '
    shallow += b"[" * 5 + b"1" + b"]" * 5 + b"}}"
    assert isinstance(decode(shallow), CallSkill)


def test_the_depth_check_does_not_count_brackets_inside_a_string() -> None:
    """Otherwise an app could not log a JSON fragment, and the limit would be about text."""
    brackets = "[" * (MAX_JSON_DEPTH + 20)
    message = Log(level=LogLevel.info, message=brackets)  # type: ignore[arg-type]  # wrapped
    assert decode(encode(message)) == message
    # Including an escaped quote before the brackets, which is where a naive scanner loses track.
    escaped = Log(
        level=LogLevel.info,
        message='he said "' + brackets,  # type: ignore[arg-type]  # wrapped at runtime
    )
    assert decode(encode(escaped)) == escaped


# --- Skill calls. ----------------------------------------------------------------


def test_skill_arguments_reject_non_json_values() -> None:
    with pytest.raises(ValidationError):
        CallSkill(
            call_id="c",
            skill="files.read",
            arguments={"handle": object()},  # type: ignore[dict-item]  # asserts the runtime guard
        )
    with pytest.raises(ValidationError):
        CallSkill(
            call_id="c",
            skill="files.read",
            arguments={"when": Path("/tmp")},  # type: ignore[dict-item]  # asserts the runtime guard
        )
    # Nested JSON is fine, which is what makes the two refusals above about the *type*.
    call = CallSkill(
        call_id="c", skill="surface.move", arguments={"to": {"x": 1, "y": [2, 3]}, "snap": True}
    )
    assert call.arguments["snap"] is True
    assert decode(encode(call)) == call


def test_a_skill_call_only_names_a_skill_and_cannot_perform_one() -> None:
    """The protocol has no field that could hold a command, a handler or a capability."""
    assert set(CallSkill.model_fields) == {"type", "call_id", "skill", "arguments"}
    for name in ("command", "argv", "handler", "capability", "tier", "token", "principal", "role"):
        assert name not in CallSkill.model_fields, name
    # And the only place a `Capability` appears in the whole union is the host telling the app what
    # it was granted — never the app naming one.
    carriers = {
        (model, name)
        for model, name, annotation in every_field()
        if Capability in leaves(annotation)
    }
    assert carriers == {("Started", "capabilities")}, carriers


def test_the_element_ceiling_is_a_number_the_host_enforces_not_a_protocol_error() -> None:
    """An app that drew one control too many loses the control, not the panel — Task 4 truncates."""
    assert MAX_ELEMENTS_PER_PANEL == 200
    many = SetPanelElements(
        panel_id="panel-1",
        elements=tuple(
            AppElement(id=f"e{index}", kind=AppElementKind.rect, bounds_mm=PANEL_RECT)
            for index in range(MAX_ELEMENTS_PER_PANEL + 50)
        ),
    )
    assert len(many.elements) == MAX_ELEMENTS_PER_PANEL + 50
    assert isinstance(decode(encode(many)), SetPanelElements)
