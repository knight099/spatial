"""The tools a model client sees, and the one object that holds the bridge's sign-in.

Reads are the desk's open `GET`s. Acting is one tool, `run_skill`, which mints a capability
token and calls `POST /api/do/execute` — the route every operator action already takes. The
skill's tier is read from the gateway's own `GET /api/do/skills`, never from anything the model
said, and a `consequential` skill is refused here rather than confirmed (see the package
docstring).
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from apps.spatial_mcp.desk_client import DeskHttp, DeskUnreachable, HttpReply

#: The tier the bridge never executes. A string because it is the gateway's wire value.
NEEDS_A_PERSON = "consequential"

NO_PRINCIPAL = (
    "This bridge has no principal, so it can read the desk but not act on it. Set "
    "SPATIAL_MCP_PRINCIPAL_ID and SPATIAL_MCP_SECRET to an operator the desk knows."
)

Scalar = str | bool | int | float


@dataclass(frozen=True)
class ToolResult:
    content: tuple[dict[str, object], ...]
    is_error: bool = False

    def wire(self) -> dict[str, object]:
        return {"content": list(self.content), "isError": self.is_error}


def text(value: str, *, is_error: bool = False) -> ToolResult:
    return ToolResult(content=({"type": "text", "text": value},), is_error=is_error)


def as_json(value: object) -> ToolResult:
    return text(json.dumps(value, indent=1, sort_keys=True))


class ToolArgumentError(ValueError):
    """Arguments the tool's schema does not allow — a JSON-RPC `invalid params`."""


def _object_schema(properties: Mapping[str, object], required: tuple[str, ...] = ()) -> dict[str, object]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(required),
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, object]
    read_only: bool

    def wire(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {"readOnlyHint": self.read_only},
        }


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "desk_status",
        "Health, the desk's occupancy/legibility state, which cameras are calibrated and how "
        "well (millimetres), and which display is the projector.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "look",
        "One JPEG from the desk camera. What you see is advice: a reading of a photograph is "
        "never a verified step. Use it to check where a projection landed.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "projection_scene",
        "Everything the projector is being told to draw, in desk millimetres, with its version.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "world",
        "The world model: objects, surfaces, hands and the operator's body.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "interaction_status",
        "Hands, pointing rays, dwell state and what is being touched right now.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "list_skills",
        "The actions this principal may take, with tier and argument names. Projection is the "
        "shell.* skills (e.g. shell.open_panel kind=note|clock|timer|list|status, title=...). "
        "Skills with tier 'consequential' need a person at the dashboard and are refused here.",
        _object_schema({}),
        True,
    ),
    ToolSpec(
        "run_skill",
        "Run one skill through the desk's gateway. Arguments are scalars only. Refusals come "
        "back as an error with the desk's reason.",
        _object_schema(
            {
                "skill": {"type": "string"},
                "arguments": {
                    "type": "object",
                    "additionalProperties": {"type": ["string", "number", "boolean"]},
                },
                "rationale": {"type": "string"},
            },
            ("skill",),
        ),
        False,
    ),
    ToolSpec(
        "undo_last",
        "Reverse the last reversible action this principal took.",
        _object_schema({}),
        False,
    ),
)


def _scalars(raw: object) -> dict[str, Scalar]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ToolArgumentError("'arguments' must be an object")
    out: dict[str, Scalar] = {}
    for key, value in raw.items():
        if not isinstance(value, str | bool | int | float):
            raise ToolArgumentError(f"argument {key!r} is not a scalar")
        out[str(key)] = value
    return out


@dataclass
class DeskBridge:
    """The bridge's state: one HTTP port, one principal, and the session it signed in with."""

    http: DeskHttp
    principal_id: str
    secret: str | None
    session_id: str | None = field(default=None, repr=False)

    # --- reads ---------------------------------------------------------------------

    def _get_json(self, path: str) -> object:
        reply = self.http.request("GET", path)
        if reply.status != 200:
            return {"status": reply.status, "detail": reply.detail()}
        return reply.json()

    def desk_status(self, _: Mapping[str, object]) -> ToolResult:
        return as_json(
            {
                "health": self._get_json("/api/health"),
                "desk": self._get_json("/api/desk/state"),
                "calibration": self._get_json("/api/calibration/planar/cameras"),
                "projectors": self._get_json("/api/devices/projectors"),
            }
        )

    def look(self, _: Mapping[str, object]) -> ToolResult:
        reply = self.http.request("GET", "/api/camera/frame")
        if reply.status != 200 or not reply.content_type.startswith("image/"):
            return text(f"No camera frame ({reply.status}): {reply.detail()}", is_error=True)
        encoded = base64.b64encode(reply.body).decode("ascii")
        mime = reply.content_type.split(";")[0].strip()
        return ToolResult(content=({"type": "image", "data": encoded, "mimeType": mime},))

    def projection_scene(self, _: Mapping[str, object]) -> ToolResult:
        return as_json(self._get_json("/api/surface/snapshot"))

    def world(self, _: Mapping[str, object]) -> ToolResult:
        return as_json(self._get_json("/api/world"))

    def interaction_status(self, _: Mapping[str, object]) -> ToolResult:
        return as_json(self._get_json("/api/interaction/status"))

    # --- acting, through the gateway -----------------------------------------------

    def _sign_in(self) -> str | ToolResult:
        if self.session_id is not None:
            return self.session_id
        if not self.principal_id or self.secret is None:
            return text(NO_PRINCIPAL, is_error=True)
        reply = self.http.request(
            "POST",
            "/api/do/login",
            body={"principal_id": self.principal_id, "secret": self.secret},
        )
        if reply.status != 200:
            return text(f"Sign-in refused ({reply.status}): {reply.detail()}", is_error=True)
        payload = reply.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("session_id"), str):
            return text("Sign-in answered without a session", is_error=True)
        self.session_id = str(payload["session_id"])
        return self.session_id

    def _with_session(self, call: Callable[[str], HttpReply]) -> HttpReply | ToolResult:
        """One call under a session, signing in again once if the session has expired."""
        for attempt in range(2):
            session = self._sign_in()
            if isinstance(session, ToolResult):
                return session
            reply = call(session)
            if reply.status != 401 or attempt == 1:
                return reply
            self.session_id = None
        raise AssertionError("unreachable")  # pragma: no cover

    def _skills(self) -> list[dict[str, object]] | ToolResult:
        reply = self._with_session(
            lambda session: self.http.request("GET", "/api/do/skills", bearer=session)
        )
        if isinstance(reply, ToolResult):
            return reply
        if reply.status != 200:
            return text(f"The gateway refused ({reply.status}): {reply.detail()}", is_error=True)
        payload = reply.json()
        skills = payload.get("skills") if isinstance(payload, dict) else None
        if not isinstance(skills, list):
            return text("The gateway answered without a skill list", is_error=True)
        return [skill for skill in skills if isinstance(skill, dict)]

    def list_skills(self, _: Mapping[str, object]) -> ToolResult:
        skills = self._skills()
        if isinstance(skills, ToolResult):
            return skills
        for skill in skills:
            skill["runnable_here"] = skill.get("tier") != NEEDS_A_PERSON
        return as_json({"skills": skills})

    def _token(self, session: str) -> HttpReply:
        return self.http.request("POST", "/api/do/token", bearer=session)

    def _acting(self, path: str, body: Callable[[str], dict[str, object]]) -> HttpReply | ToolResult:
        def call(session: str) -> HttpReply:
            minted = self._token(session)
            if minted.status != 200:
                return minted
            token = minted.json()
            if not isinstance(token, dict) or not isinstance(token.get("token"), str):
                return HttpReply(status=502, content_type="text/plain", body=b"no token minted")
            return self.http.request("POST", path, body=body(str(token["token"])), bearer=session)

        return self._with_session(call)

    def run_skill(self, arguments: Mapping[str, object]) -> ToolResult:
        name = arguments.get("skill")
        if not isinstance(name, str) or not name:
            raise ToolArgumentError("'skill' must be a non-empty string")
        values = _scalars(arguments.get("arguments"))
        rationale = arguments.get("rationale")
        if rationale is not None and not isinstance(rationale, str):
            raise ToolArgumentError("'rationale' must be a string")

        skills = self._skills()
        if isinstance(skills, ToolResult):
            return skills
        spec = next((skill for skill in skills if skill.get("name") == name), None)
        if spec is None:
            return text(f"This principal has no skill named {name!r}.", is_error=True)
        if spec.get("tier") == NEEDS_A_PERSON:
            return text(
                f"{name} is consequential: a person must confirm it at the dashboard. "
                "This bridge never confirms on a model's behalf.",
                is_error=True,
            )

        def body(token: str) -> dict[str, object]:
            request: dict[str, object] = {"token": token, "skill": name, "arguments": values}
            if rationale is not None:
                request["rationale"] = rationale
            return request

        return _outcome(self._acting("/api/do/execute", body))

    def undo_last(self, _: Mapping[str, object]) -> ToolResult:
        reply = self._acting("/api/do/undo", lambda token: {"token": token})
        if isinstance(reply, HttpReply) and reply.status == 409:
            return text(f"Nothing to undo: {reply.detail()}", is_error=True)
        return _outcome(reply)

    # --- dispatch ------------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        handlers: dict[str, Callable[[Mapping[str, object]], ToolResult]] = {
            "desk_status": self.desk_status,
            "look": self.look,
            "projection_scene": self.projection_scene,
            "world": self.world,
            "interaction_status": self.interaction_status,
            "list_skills": self.list_skills,
            "run_skill": self.run_skill,
            "undo_last": self.undo_last,
        }
        handler = handlers.get(name)
        if handler is None:
            raise KeyError(name)
        try:
            return handler(arguments)
        except DeskUnreachable as error:
            return text(str(error), is_error=True)


def _outcome(reply: HttpReply | ToolResult) -> ToolResult:
    """A gateway answer as a tool result: `ok: false` is an error the model reads and retries."""
    if isinstance(reply, ToolResult):
        return reply
    if reply.status != 200:
        return text(f"The desk refused ({reply.status}): {reply.detail()}", is_error=True)
    payload = reply.json()
    ok = isinstance(payload, dict) and payload.get("ok") is True
    return ToolResult(
        content=({"type": "text", "text": json.dumps(payload, indent=1, sort_keys=True)},),
        is_error=not ok,
    )
