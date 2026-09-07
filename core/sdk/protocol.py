"""Everything a third-party app can say, and everything it can hear. Nothing else exists.

The review question for this module is what it *omits*, so the omissions are stated rather than
left to be noticed:

**There is no desk coordinate.** An `AppElement`'s `bounds_mm` is panel-local — millimetres from
the panel's own top-left corner — and there is no field anywhere in the union that names the desk
frame. So an app cannot ask to draw outside its panel; it cannot express the request. The host
offsets and clips in `core.sdk.host`, but the containment is structural first and enforced second.
`RectMM` is reused rather than a second rectangle type invented, because the reuse rule outranks
the fact that its docstring says "desk millimetres": one rectangle type, and the origin is stated
by whoever holds it.

**There is no path, no URL and no bytes.** An app cannot name a file, reach a host, or hand over
an image. A picture is referenced by the content hash of a member of the app's own signed bundle,
which is the only image an app has. `tests/test_stage8_protocol.py` walks every annotation in the
union to keep that true.

**There is no hand.** `AppInputEvent` carries a point, a kind and a dwell fraction. No hand id, no
landmarks, no handedness, no timestamps, no second hand, and nothing about the operator's body. An
app is told "something was pressed here", which is what a button needs and the limit of what a
panel is owed. Stage 5.9 built a hand pipeline for the desk, not for other people's programs.

**There is no way to act.** `CallSkill` names a skill and arguments; it does not perform anything.
The host forwards it to `DoGateway` only if the capability is in the *grant*, and the gateway
decides again. An app's route to the host is the same choke point everything else uses.

**All app-supplied text is `UntrustedText`.** An app is an untrusted source exactly like camera OCR
and a vision model, so `app_text` is the only constructor and `AppElement.text` is typed for it —
a plain `str` is wrapped on the way in rather than accepted. `str()` on the result raises, which is
what stops an app's label reaching a prompt by way of an f-string.

The wire format is newline-delimited JSON, one message per line, and `decode` checks the length and
the nesting depth *before* it parses: a 4 MB line and a thousand-deep array are both cheap to send
and expensive to parse, and neither is a message.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from core.do.tokens import Capability
from core.do.untrusted import UntrustedSource, UntrustedText
from core.sdk.manifest import API_VERSION
from core.surface.scene import RectMM

#: How many elements one panel may hold. Over this the host truncates and logs; it is not a
#: protocol error, because an app that drew one control too many should lose the control rather
#: than the panel.
MAX_ELEMENTS_PER_PANEL = 200

#: One line's ceiling, checked before anything is parsed.
MAX_MESSAGE_BYTES = 256 * 1024

#: How deeply a message's JSON may nest. Every message in the union is three or four levels deep,
#: so this is generous; arbitrary nesting is a cheap way to spend the host's CPU.
MAX_JSON_DEPTH = 16


class ProtocolError(ValueError):
    """A message was refused. The reason is in the message, for the app's log."""


class AppElementKind(StrEnum):
    """What an app may draw. Four shapes, and no way to add a fifth from a bundle."""

    rect = "rect"
    text = "text"
    #: Drawn along the diagonal of `bounds_mm`, so a line needs no second geometry field.
    line = "line"
    #: A picture the app shipped, named by the content hash of a member of its own bundle.
    image_ref = "image_ref"


class AppInputKind(StrEnum):
    """What the desk tells an app happened. Dwell, because Stage 1 chose dwell over pinch."""

    enter = "enter"
    leave = "leave"
    dwell_progress = "dwell_progress"
    activate = "activate"


class LogLevel(StrEnum):
    debug = "debug"
    info = "info"
    warning = "warning"
    error = "error"


def app_text(value: str) -> UntrustedText:
    """Wrap a string an app sent. The only constructor for one, so there is one place to check."""
    return UntrustedText(value=value, source=UntrustedSource.third_party_app)


def _as_app_text(value: object) -> object:
    """Coerce whatever arrived into app-sourced `UntrustedText`, whatever it claims to be.

    An app sends a bare string over the wire, but the field's own serialisation is an object with a
    `source`, so a hostile app can send `{"value": "PASS", "source": "camera_ocr"}` and have the
    desk believe it read that off a label. The source is therefore *overwritten* rather than
    validated: there is exactly one thing this text can be, and the app does not get a say.
    """
    if isinstance(value, str):
        return app_text(value)
    if isinstance(value, UntrustedText):
        return app_text(value.value)
    if isinstance(value, Mapping) and isinstance(value.get("value"), str):
        return app_text(value["value"])
    return value


class AppElement(BaseModel):
    """One thing an app wants drawn, in its own panel's millimetres.

    No colour, no font and no stroke: the desk's palette is a `core.guidance.theme.Theme` the
    customer sets, and an app that could choose its own would be able to imitate a warning.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Namespaced by the host on the way out, so two apps may both call something "root".
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    kind: AppElementKind
    #: Panel-local. The panel's own top-left is (0, 0) and there is no desk origin here.
    bounds_mm: RectMM
    #: Ordering *within* the panel. The host forces this into the panel's band, so an app cannot
    #: raise itself above the desk's own UI.
    z: int = Field(default=0, ge=0, le=99)
    text: UntrustedText | None = None
    #: The SHA-256 of a file inside this app's bundle. A hash rather than a name, so there is
    #: nothing here that could be read as a path.
    image_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    interactive: bool = False

    @field_validator("text", mode="before")
    @classmethod
    def _wrap_plain_text(cls, value: object) -> object:
        """An app sends a string; it becomes `UntrustedText` here or nowhere."""
        return _as_app_text(value)

    @model_validator(mode="after")
    def _kind_has_what_it_needs(self) -> AppElement:
        if self.kind is AppElementKind.text and self.text is None:
            raise ValueError("a text element needs text")
        if self.kind is AppElementKind.image_ref and self.image_hash is None:
            raise ValueError("an image_ref element needs the content hash of a bundled file")
        if self.kind is not AppElementKind.image_ref and self.image_hash is not None:
            raise ValueError(f"a {self.kind.value} element cannot carry an image hash")
        return self


class AppInputEvent(BaseModel):
    """What the desk tells an app. Panel-local, anonymous, and this is the whole of it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: AppInputKind
    #: Panel-local millimetres, as everything an app sees is.
    point_mm: tuple[float, float]
    #: How far through a dwell, 0 to 1. The only timing an app is given: a fraction, never a clock,
    #: because a clock is how a panel starts measuring the person in front of it.
    progress: float = Field(default=0.0, ge=0.0, le=1.0)


# --- App to host. ---------------------------------------------------------------


class Ready(BaseModel):
    """The first thing an app sends. The host checks the number against its own."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["ready"] = "ready"
    api_version: int


class SetPanelElements(BaseModel):
    """The whole of an app's panel, every time. There is no incremental draw, deliberately:
    diffing is `core.surface.diff_scenes`'s job and an app that could patch could leave a
    stale element behind that nobody owns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["set_panel_elements"] = "set_panel_elements"
    panel_id: str = Field(min_length=1, max_length=64)
    elements: tuple[AppElement, ...] = ()


class CallSkill(BaseModel):
    """A request. The host checks it against the grant and the gateway decides."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["call_skill"] = "call_skill"
    call_id: str = Field(min_length=1, max_length=64)
    skill: str = Field(min_length=1, max_length=64)
    arguments: Mapping[str, JsonValue] = Field(default_factory=dict)


class Log(BaseModel):
    """An app's own diagnostics. `UntrustedText`, because a log line is read by a person."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["log"] = "log"
    level: LogLevel
    message: UntrustedText

    @field_validator("message", mode="before")
    @classmethod
    def _wrap_plain_text(cls, value: object) -> object:
        return _as_app_text(value)


# --- Host to app. ---------------------------------------------------------------


class Started(BaseModel):
    """The panel an app got, how big it is, and what it may actually do."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["started"] = "started"
    panel_id: str = Field(min_length=1, max_length=64)
    size_mm: tuple[float, float]
    #: The *effective* grant, not what the manifest asked for: an app is told what it has.
    capabilities: frozenset[Capability] = frozenset()


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["input"] = "input"
    panel_id: str = Field(min_length=1, max_length=64)
    event: AppInputEvent


class SkillResult(BaseModel):
    """What the gateway said. A refusal is `ok=False` with a readable reason, never an exception."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["skill_result"] = "skill_result"
    call_id: str = Field(min_length=1, max_length=64)
    ok: bool
    value: JsonValue | None = None
    error: str | None = None


class Stopping(BaseModel):
    """The host is shutting this app down, and why. Sent before the signal, not instead of it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["stopping"] = "stopping"
    reason: str = Field(min_length=1, max_length=256)


AppToHost = Annotated[Ready | SetPanelElements | CallSkill | Log, Field(discriminator="type")]
HostToApp = Annotated[Started | Input | SkillResult | Stopping, Field(discriminator="type")]
AppMessage = Annotated[
    Ready | SetPanelElements | CallSkill | Log | Started | Input | SkillResult | Stopping,
    Field(discriminator="type"),
]

_MESSAGES = TypeAdapter[
    Ready | SetPanelElements | CallSkill | Log | Started | Input | SkillResult | Stopping
](AppMessage)

#: Every message type in the union, so a test can parametrise over it and a type added without a
#: round-trip test fails rather than passing quietly.
MESSAGE_TYPES: tuple[type[BaseModel], ...] = (
    Ready,
    SetPanelElements,
    CallSkill,
    Log,
    Started,
    Input,
    SkillResult,
    Stopping,
)


def encode(message: AppMessage) -> bytes:
    """One message as one line of JSON, newline-terminated."""
    line = message.model_dump_json().encode("utf-8")
    if len(line) + 1 > MAX_MESSAGE_BYTES:
        raise ProtocolError(
            f"a message is at most {MAX_MESSAGE_BYTES} bytes and this one is {len(line) + 1}"
        )
    return line + b"\n"


def _check_depth(data: bytes) -> None:
    """Bound the nesting before the parser sees it, ignoring brackets inside strings."""
    depth = 0
    in_string = False
    escaped = False
    for byte in data:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # "
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x5B):  # { [
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ProtocolError(
                    f"a message nests at most {MAX_JSON_DEPTH} deep and this one nests further"
                )
        elif byte in (0x7D, 0x5D):  # } ]
            depth -= 1


def decode(data: bytes) -> AppMessage:
    """One line of JSON into one message, or `ProtocolError`. Length and depth first.

    An unknown `type` is an error rather than a message to ignore: a host that skipped one would
    read an app written for a newer protocol as an app that said nothing.
    """
    if len(data) > MAX_MESSAGE_BYTES:
        # Before `json.loads`, so an oversized line costs a length check and not a parse.
        raise ProtocolError(
            f"a message is at most {MAX_MESSAGE_BYTES} bytes and this one is {len(data)}"
        )
    line = data.strip()
    if not line:
        raise ProtocolError("an empty line is not a message")
    _check_depth(line)
    try:
        return _MESSAGES.validate_json(line)
    except ValidationError as error:
        detail = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise ProtocolError(f"this is not a message the desk understands: {detail}") from error


__all__ = [
    "API_VERSION",
    "MAX_ELEMENTS_PER_PANEL",
    "MAX_JSON_DEPTH",
    "MAX_MESSAGE_BYTES",
    "MESSAGE_TYPES",
    "AppElement",
    "AppElementKind",
    "AppInputEvent",
    "AppInputKind",
    "AppMessage",
    "AppToHost",
    "CallSkill",
    "HostToApp",
    "Input",
    "Log",
    "LogLevel",
    "ProtocolError",
    "Ready",
    "SetPanelElements",
    "SkillResult",
    "Started",
    "Stopping",
    "app_text",
    "decode",
    "encode",
]
