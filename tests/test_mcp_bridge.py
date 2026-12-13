"""The MCP bridge: a model client reaches the desk only the way an operator does.

Three claims, each asserted from both sides:

- **The protocol answers both eras.** `initialize` gets a handshake that echoes a supported
  revision; `tools/list` works with no handshake at all; malformed and oversized input is a parse
  error and the server keeps serving.
- **Acting is the gateway.** `run_skill` against the real app opens a panel that then appears in
  the projector's scene, leaves one audit line naming the principal, and `undo_last` takes it
  back. A `consequential` skill is refused *before* any execute call — and the bridge has no path
  to `/api/do/confirm` at all, so it cannot approve its own request.
- **Reads need no principal; acts do.** An unconfigured bridge still sees the desk and says which
  setting is missing when asked to act.
"""

from __future__ import annotations

import ast
import base64
import io
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_mcp.desk_client import HttpReply, UnsafeDeskUrl, check_desk_url
from apps.spatial_mcp.protocol import MAX_LINE_BYTES, McpServer
from apps.spatial_mcp.tools import NO_PRINCIPAL, TOOLS, DeskBridge
from apps.spatial_server.app import create_app
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.shell_runtime import refresh_shell
from core.config import settings
from core.do.audit import AuditLog
from core.do.credentials import write_credential
from core.do.identity import Role
from core.shell.layout import SHELL_ID_PREFIX
from tests.test_stage6b_controller import desk

REPO = Path(__file__).resolve().parent.parent
SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"


@dataclass
class ClientDesk:
    """`DeskHttp` over starlette's TestClient, recording every path it was asked for."""

    client: TestClient
    paths: list[str] = field(default_factory=list)

    def request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, object] | None = None,
        bearer: str | None = None,
    ) -> HttpReply:
        self.paths.append(f"{method} {path}")
        headers = {} if bearer is None else {"Authorization": f"Bearer {bearer}"}
        response = self.client.request(
            method, path, json=None if body is None else dict(body), headers=headers
        )
        return HttpReply(
            status=response.status_code,
            content_type=response.headers.get("content-type", ""),
            body=response.content,
        )


def rpc(server: McpServer, method: str, params: dict[str, object] | None = None,
        message_id: int = 1) -> dict[str, object]:
    message: dict[str, object] = {"jsonrpc": "2.0", "id": message_id, "method": method}
    if params is not None:
        message["params"] = params
    line = server.handle_line(json.dumps(message).encode() + b"\n")
    assert line is not None and line.endswith(b"\n") and line.count(b"\n") == 1
    reply = json.loads(line)
    assert isinstance(reply, dict) and reply["id"] == message_id
    return reply


def call_tool(server: McpServer, name: str, arguments: dict[str, object] | None = None) -> dict[str, object]:
    reply = rpc(server, "tools/call", {"name": name, "arguments": arguments or {}})
    result = reply["result"]
    assert isinstance(result, dict)
    return result


def error_code(reply: dict[str, object]) -> object:
    error = reply["error"]
    assert isinstance(error, dict)
    return error["code"]


def text_of(result: dict[str, object]) -> str:
    content = result["content"]
    assert isinstance(content, list) and content[0]["type"] == "text"
    return str(content[0]["text"])


# --- a commissioned desk with a shell --------------------------------------------


@pytest.fixture
def commissioned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    monkeypatch.setattr(settings, "shell_enabled", True)
    monkeypatch.setattr(settings, "shell_workspace_root", tmp_path / "shell")
    write_credential(
        settings.do_credentials_path, "ada", SECRET, Role.approver,
        display_name="Ada Lovelace", iterations=12,
    )
    return root


@pytest.fixture
def live(commissioned: Path) -> Iterator[tuple[TestClient, ClientDesk, McpServer]]:
    app = create_app()
    context = app.state.context
    context.do = DoRuntime()
    context.shell.desk_state = desk()
    with TestClient(app) as client:
        http = ClientDesk(client)
        yield client, http, McpServer(DeskBridge(http=http, principal_id="ada", secret=SECRET))


def shell_elements(client: TestClient) -> list[str]:
    app = client.app
    assert isinstance(app, FastAPI)
    context = app.state.context
    assert client.portal is not None
    client.portal.call(partial(refresh_shell, context, observed=False))
    snapshot = client.get("/api/surface/snapshot").json()
    return [element["id"] for element in snapshot["scene"]["elements"]
            if element["id"].startswith(SHELL_ID_PREFIX)]


def test_a_model_opens_a_panel_through_the_gateway_and_the_projector_draws_it(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    client, http, server = live
    assert shell_elements(client) == []
    audited_before = len(AuditLog(settings.do_audit_path).read_all())

    opened = call_tool(server, "run_skill", {
        "skill": "shell.open_panel",
        "arguments": {"kind": "note", "title": "Torque 38 Nm"},
        "rationale": "the operator asked for the torque value",
    })

    assert opened["isError"] is False, text_of(opened)
    assert json.loads(text_of(opened))["ok"] is True
    drawn = shell_elements(client)
    assert len(drawn) >= 1, drawn
    assert "POST /api/do/execute" in http.paths
    # The bridge's own scene tool reports what the projector holds, not a copy of its own.
    scene = json.loads(text_of(call_tool(server, "projection_scene")))
    assert {e["id"] for e in scene["scene"]["elements"]} >= set(drawn)
    entries = AuditLog(settings.do_audit_path).read_all()[audited_before:]
    executed = [e for e in entries if e.get("skill") == "shell.open_panel"]
    assert len(executed) == 1, entries
    assert "ada" in json.dumps(executed[0])

    undone = call_tool(server, "undo_last")
    assert undone["isError"] is False, text_of(undone)
    assert shell_elements(client) == []


def test_a_consequential_skill_is_refused_before_anything_executes(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, http, server = live
    refused = call_tool(server, "run_skill", {"skill": "shell.save_setup",
                                              "arguments": {"name": "x", "replace": True}})
    assert refused["isError"] is True
    assert "consequential" in text_of(refused)
    assert "POST /api/do/execute" not in http.paths
    # The paired positive: the same desk does run an `info` skill.
    listed = call_tool(server, "run_skill", {"skill": "shell.list_panels"})
    assert listed["isError"] is False, text_of(listed)
    assert "POST /api/do/execute" in http.paths


def test_list_skills_marks_what_a_person_must_run(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, _, server = live
    skills = json.loads(text_of(call_tool(server, "list_skills")))["skills"]
    by_name = {skill["name"]: skill for skill in skills}
    assert by_name["shell.open_panel"]["runnable_here"] is True
    assert by_name["shell.save_setup"]["runnable_here"] is False


def test_an_unknown_skill_and_a_gateway_refusal_are_errors_the_model_reads(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, _, server = live
    unknown = call_tool(server, "run_skill", {"skill": "shell.levitate"})
    assert unknown["isError"] is True and "no skill named" in text_of(unknown)
    bad_kind = call_tool(server, "run_skill", {"skill": "shell.open_panel",
                                               "arguments": {"kind": "hologram", "title": "x"}})
    assert bad_kind["isError"] is True
    assert json.loads(text_of(bad_kind))["ok"] is False


def test_an_expired_session_signs_in_again_once(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, http, server = live
    server.bridge.session_id = "not-a-session"
    listed = call_tool(server, "list_skills")
    assert listed["isError"] is False, text_of(listed)
    assert http.paths.count("POST /api/do/login") == 1


def test_the_camera_frame_reaches_the_model_as_an_image(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, _, server = live
    result = call_tool(server, "look")
    content = result["content"]
    assert isinstance(content, list)
    if result["isError"]:
        pytest.fail(f"no frame: {content}")
    image = content[0]
    assert image["type"] == "image" and image["mimeType"] == "image/jpeg"
    raw = base64.b64decode(image["data"])
    assert raw[:2] == b"\xff\xd8" and len(raw) > 1000


def test_an_unconfigured_bridge_reads_but_will_not_act(
    live: tuple[TestClient, ClientDesk, McpServer],
) -> None:
    _, http, server = live
    server.bridge.principal_id = ""
    status = call_tool(server, "desk_status")
    assert status["isError"] is False
    assert json.loads(text_of(status))["health"]["status"]
    refused = call_tool(server, "run_skill", {"skill": "shell.list_panels"})
    assert refused["isError"] is True and text_of(refused) == NO_PRINCIPAL
    assert "POST /api/do/login" not in http.paths


# --- the protocol, with no desk behind it ----------------------------------------


@dataclass
class NoDesk:
    def request(self, method: str, path: str, *, body: Mapping[str, object] | None = None,
                bearer: str | None = None) -> HttpReply:
        raise AssertionError(f"the protocol layer reached the desk: {method} {path}")


def bare() -> McpServer:
    return McpServer(DeskBridge(http=NoDesk(), principal_id="", secret=None))


def test_initialize_echoes_a_supported_revision_and_falls_back_on_an_unknown_one() -> None:
    server = bare()
    known = rpc(server, "initialize", {"protocolVersion": "2025-06-18"})["result"]
    assert isinstance(known, dict) and known["protocolVersion"] == "2025-06-18"
    assert known["capabilities"] == {"tools": {"listChanged": False}}
    unknown = rpc(server, "initialize", {"protocolVersion": "1999-01-01"})["result"]
    assert isinstance(unknown, dict) and unknown["protocolVersion"] == "2026-07-28"


def test_tools_list_needs_no_handshake_and_names_every_tool() -> None:
    result = rpc(bare(), "tools/list")["result"]
    assert isinstance(result, dict)
    names = [tool["name"] for tool in result["tools"]]
    assert names == [tool.name for tool in TOOLS]
    assert len(names) == 8
    assert all(tool["inputSchema"]["type"] == "object" for tool in result["tools"])


def test_errors_are_json_rpc_errors_and_notifications_get_no_reply() -> None:
    server = bare()
    assert error_code(rpc(server, "nope")) == -32601
    assert error_code(rpc(server, "tools/call", {"name": "nope"})) == -32602
    assert error_code(rpc(server, "tools/call", {"name": "run_skill", "arguments": {
        "skill": "x", "arguments": {"nested": {"a": 1}}}})) == -32602
    note = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode()
    assert server.handle_line(note + b"\n") is None
    garbage = server.handle_line(b"{not json\n")
    assert garbage is not None and json.loads(garbage)["error"]["code"] == -32700
    assert rpc(server, "ping")["result"] == {}


def test_an_oversized_line_is_refused_and_the_server_keeps_serving() -> None:
    huge = b"x" * (MAX_LINE_BYTES + 10) + b"\n"
    ping = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode() + b"\n"
    out = io.BytesIO()
    bare().serve(io.BytesIO(huge + ping), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(replies) == 2
    assert replies[0]["error"]["code"] == -32700
    assert replies[1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_plain_http_is_refused_off_loopback() -> None:
    assert check_desk_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert check_desk_url("https://desk.example") == "https://desk.example"
    for url in ("http://192.168.1.5:8000", "ftp://127.0.0.1", "127.0.0.1:8000"):
        with pytest.raises(UnsafeDeskUrl):
            check_desk_url(url)


def test_the_bridge_has_no_way_to_confirm_and_no_way_around_the_gateway() -> None:
    """By `ast`, over string constants: no confirm route, and no server-side import.

    The paired positive is that the same walk does find the execute route, so a walk that read
    nothing would fail here rather than pass.
    """
    constants: set[str] = set()
    imports: set[str] = set()
    for path in (REPO / "apps" / "spatial_mcp").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                constants.add(node.value)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
    assert "/api/do/execute" in constants
    assert not any("/api/do/confirm" in constant for constant in constants)
    assert not any(name.startswith("apps.spatial_server") for name in imports), imports
    assert not any(name.startswith("core.") and name != "core.config" for name in imports), imports
