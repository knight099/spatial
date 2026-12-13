"""JSON-RPC over stdio, one message per line — the MCP stdio transport, hand-rolled.

No SDK, for the reason `docs/computer-use/03-mcp-integration.md` §5 gives: a stdio-only peer needs
id correlation, `tools/list` and `tools/call`, and the SDK's weight is its HTTP half. Both protocol
eras are answered: a client that sends `initialize` (every revision up to `2025-11-25`) gets a
handshake, and one on the stateless `2026-07-28` revision can call `tools/list` cold.

A line longer than `MAX_LINE_BYTES` is discarded whole, before parsing, and answered with a parse
error — never accumulated. stdout carries protocol and nothing else; diagnostics go to stderr.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import BinaryIO

from apps.spatial_mcp.tools import TOOLS, DeskBridge, ToolArgumentError

SUPPORTED_VERSIONS: tuple[str, ...] = (
    "2026-07-28",
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
MAX_LINE_BYTES = 1 << 20
SERVER_NAME = "spatial-desk"
SERVER_VERSION = "0.1.0"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602

INSTRUCTIONS = (
    "You are driving a projector-and-camera desk. Units are desk millimetres. A typical loop: "
    "desk_status to see whether it is calibrated, list_skills to see what you may do, run_skill "
    "(e.g. shell.open_panel) to put something on the desk, projection_scene to read what the "
    "projector is drawing, and look to see the desk through its camera. Your reading of a camera "
    "frame is advice, never a verified step. Consequential skills need a person at the dashboard."
)

JsonId = str | int | None


@dataclass(frozen=True)
class RpcError(Exception):
    code: int
    message: str


def _response(message_id: JsonId, result: dict[str, object]) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _error(message_id: JsonId, code: int, message: str) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}}


class McpServer:
    def __init__(self, bridge: DeskBridge) -> None:
        self.bridge = bridge

    def _initialize(self, params: dict[str, object]) -> dict[str, object]:
        asked = params.get("protocolVersion")
        version = asked if isinstance(asked, str) and asked in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        }

    def _call_tool(self, params: dict[str, object]) -> dict[str, object]:
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str):
            raise RpcError(INVALID_PARAMS, "tools/call needs a string 'name'")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "'arguments' must be an object")
        try:
            return self.bridge.call(name, arguments).wire()
        except KeyError as error:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}") from error
        except ToolArgumentError as error:
            raise RpcError(INVALID_PARAMS, str(error)) from error

    def dispatch(self, message: object) -> dict[str, object] | None:
        """One decoded message in, one response out — or `None` for a notification."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Expected one JSON-RPC 2.0 object")
        raw_id = message.get("id")
        is_notification = "id" not in message
        message_id: JsonId = raw_id if isinstance(raw_id, str | int) and not isinstance(raw_id, bool) else None
        method = message.get("method")
        if not isinstance(method, str):
            # A response from the client: this server never sends a request, so there is
            # nothing to correlate it with.
            return None
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return None if is_notification else _error(message_id, INVALID_PARAMS, "params must be an object")
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [tool.wire() for tool in TOOLS]}
            elif method == "tools/call":
                result = self._call_tool(params)
            elif is_notification:
                return None
            else:
                raise RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")
        except RpcError as error:
            return None if is_notification else _error(message_id, error.code, error.message)
        return None if is_notification else _response(message_id, result)

    def handle_line(self, line: bytes) -> bytes | None:
        stripped = line.strip()
        if not stripped:
            return None
        try:
            message = json.loads(stripped.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            reply: dict[str, object] | None = _error(None, PARSE_ERROR, "Parse error")
        else:
            reply = self.dispatch(message)
        if reply is None:
            return None
        # `json.dumps` escapes every control character, so a reply holds no raw newline.
        return json.dumps(reply, separators=(",", ":")).encode("utf-8") + b"\n"

    def serve(self, reader: BinaryIO, writer: BinaryIO) -> None:
        while True:
            line = reader.readline(MAX_LINE_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                while True:  # Drain the rest of the oversized line without keeping it.
                    rest = reader.readline(MAX_LINE_BYTES)
                    if not rest or rest.endswith(b"\n"):
                        break
                out: bytes | None = json.dumps(
                    _error(None, PARSE_ERROR, f"Message longer than {MAX_LINE_BYTES} bytes")
                ).encode("utf-8") + b"\n"
            else:
                out = self.handle_line(line)
            if out is not None:
                writer.write(out)
                writer.flush()
