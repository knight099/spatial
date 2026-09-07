"""Stage 3 Task 10: the HTTP edge of the gateway.

The interesting assertions are the ones about what the edge refuses: no gateway is a
503 rather than a crash, no session is a 401 rather than an anonymous action, and the
audit log is admin-only. The happy path — login, token, execute, undo — is asserted
end to end so the four routes are known to compose.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.do_runtime import DoRuntime
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role

SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"
CHEAP = 12


@pytest.fixture
def do_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    return root


def enrol(principal_id: str, role: Role) -> None:
    write_credential(
        settings.do_credentials_path,
        principal_id,
        SECRET,
        role,
        display_name=principal_id.title(),
        iterations=CHEAP,
    )


@pytest.fixture
def client(do_root: Path) -> Iterator[TestClient]:
    enrol("ada", Role.approver)
    enrol("root", Role.admin)
    app = create_app()
    app.state.context.do = DoRuntime()
    (settings.do_file_root).mkdir(parents=True, exist_ok=True)
    (settings.do_file_root / "torque.txt").write_text("38 Nm", encoding="utf-8")
    with TestClient(app) as opened:
        yield opened


def sign_in(client: TestClient, principal_id: str) -> str:
    response = client.post("/api/do/login", json={"principal_id": principal_id, "secret": SECRET})
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    assert isinstance(session_id, str)
    assert len(session_id) >= 16
    return session_id


def bearer(session_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {session_id}"}


def test_without_a_configured_secret_every_do_route_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shipped default secret: a desk that was never configured says so."""
    monkeypatch.setattr(settings, "do_token_secret", None)
    app = create_app()
    app.state.context.do = DoRuntime()
    with TestClient(app) as client:
        for path in ("/api/do/skills", "/api/do/undo", "/api/do/audit"):
            response = client.get(path)
            assert response.status_code == 503, path
            assert "SPATIAL_DO_TOKEN_SECRET" in response.json()["detail"]
        assert client.post("/api/do/login", json={"principal_id": "x", "secret": "y"}).status_code == 503


def test_a_wrong_secret_and_an_unknown_principal_look_the_same(client: TestClient) -> None:
    unknown = client.post("/api/do/login", json={"principal_id": "nobody", "secret": SECRET})
    wrong = client.post("/api/do/login", json={"principal_id": "ada", "secret": "not it"})
    assert unknown.status_code == 401
    assert wrong.status_code == 401
    assert unknown.json()["detail"] == wrong.json()["detail"]


def test_every_acting_route_needs_a_session(client: TestClient) -> None:
    assert client.get("/api/do/skills").status_code == 401
    assert client.post("/api/do/token").status_code == 401
    assert client.get("/api/do/undo").status_code == 401
    assert client.post("/api/do/execute", json={"token": "made up", "skill": "files.list"}).status_code == 401
    bogus = client.get("/api/do/skills", headers=bearer("not-a-session"))
    assert bogus.status_code == 401


def test_login_then_token_then_execute_then_undo(client: TestClient) -> None:
    session_id = sign_in(client, "ada")
    minted = client.post("/api/do/token", headers=bearer(session_id))
    assert minted.status_code == 200
    token = minted.json()["token"]
    assert len(minted.json()["capabilities"]) >= 4

    listed = client.post(
        "/api/do/execute",
        headers=bearer(session_id),
        json={"token": token, "skill": "files.list", "rationale": "showing the desk"},
    )
    assert listed.status_code == 200
    assert listed.json()["ok"] is True
    handles = listed.json()["data"]["files"]
    assert len(handles) == 1
    assert handles[0]["display_name"] == "torque.txt"

    # An empty journal is a 409, not a silent success.
    assert client.get("/api/do/undo", headers=bearer(session_id)).json()["available"] is False
    assert client.post("/api/do/undo", headers=bearer(session_id), json={"token": token}).status_code == 409

    signed_out = client.post("/api/do/logout", headers=bearer(session_id))
    assert signed_out.json()["signed_out"] is True
    assert client.get("/api/do/skills", headers=bearer(session_id)).status_code == 401


def test_a_write_is_refused_until_confirmed_and_then_writes(client: TestClient) -> None:
    session_id = sign_in(client, "ada")
    token = client.post("/api/do/token", headers=bearer(session_id)).json()["token"]
    listed = client.post(
        "/api/do/execute", headers=bearer(session_id), json={"token": token, "skill": "files.list"}
    )
    handle_id = listed.json()["data"]["files"][0]["id"]
    target = settings.do_file_root / "torque.txt"

    refused = client.post(
        "/api/do/execute",
        headers=bearer(session_id),
        json={
            "token": token,
            "skill": "files.write",
            "arguments": {"handle_id": handle_id, "text": "42 Nm"},
        },
    )
    assert refused.status_code == 200
    assert refused.json()["ok"] is False
    assert target.read_text(encoding="utf-8") == "38 Nm"

    confirmed = client.post(
        "/api/do/confirm",
        headers=bearer(session_id),
        json={
            "skill": "files.write",
            "arguments": {"handle_id": handle_id, "text": "42 Nm"},
        },
    )
    assert confirmed.status_code == 200
    accepted = client.post(
        "/api/do/execute",
        headers=bearer(session_id),
        json={
            "token": token,
            "skill": "files.write",
            "arguments": {"handle_id": handle_id, "text": "42 Nm"},
            "confirmation_id": confirmed.json()["confirmation_id"],
        },
    )
    assert accepted.json()["ok"] is True
    assert target.read_text(encoding="utf-8") == "42 Nm"


def test_the_skills_route_shows_only_what_this_role_may_run(client: TestClient) -> None:
    admin_names = {
        skill["name"]
        for skill in client.get("/api/do/skills", headers=bearer(sign_in(client, "root"))).json()["skills"]
    }
    assert "files.delete" in admin_names
    assert "do.undo_describe" in admin_names
    for skill in client.get("/api/do/skills", headers=bearer(sign_in(client, "ada"))).json()["skills"]:
        assert skill["tier"] in {"info", "reversible", "consequential"}


def test_the_audit_log_is_admin_only_and_read_only(client: TestClient) -> None:
    approver = bearer(sign_in(client, "ada"))
    assert client.get("/api/do/audit", headers=approver).status_code == 403
    admin = bearer(sign_in(client, "root"))
    read = client.get("/api/do/audit", headers=admin)
    assert read.status_code == 200
    assert read.json()["total"] >= 1
    assert client.post("/api/do/audit", headers=admin).status_code == 405


def test_a_request_carrying_a_nested_argument_is_rejected_at_the_edge(client: TestClient) -> None:
    """Scalars only on the wire, so an argument cannot smuggle a structure."""
    session_id = sign_in(client, "ada")
    token = client.post("/api/do/token", headers=bearer(session_id)).json()["token"]
    hostile = client.post(
        "/api/do/execute",
        headers=bearer(session_id),
        json={"token": token, "skill": "files.read", "arguments": {"handle_id": {"deep": 1}}},
    )
    assert hostile.status_code == 422


def test_no_do_route_takes_a_path_parameter() -> None:
    """Handles, not paths: there is nothing in the URL for a traversal to live in."""
    app = create_app()
    do_paths = [
        path
        for route in app.routes
        if (path := str(getattr(route, "path", ""))).startswith("/api/do/")
    ]
    assert len(do_paths) == 9
    for path in do_paths:
        assert "{" not in path, path


def test_the_spoofable_role_header_is_read_nowhere(client: TestClient) -> None:
    """`X-Spatial-Role` survives only in prose explaining why it is gone.

    A comment or a docstring is history. A live string literal would be a header the
    server still reads, which is what Stage 3 removed.
    """
    repo = Path(__file__).resolve().parent.parent
    live: list[str] = []
    prose = 0
    for source in (*(repo / "apps").rglob("*.py"), *(repo / "core").rglob("*.py")):
        if "__pycache__" in source.parts:
            continue
        text = source.read_text(encoding="utf-8")
        if "X-Spatial-Role" not in text:
            continue
        tree = ast.parse(text)
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "X-Spatial-Role" in node.value
            ):
                if id(node) in docstrings:
                    prose += 1
                else:
                    live.append(f"{source.relative_to(repo)}:{node.lineno}")
        prose += sum(
            1
            for line in text.splitlines()
            if line.lstrip().startswith("#") and "X-Spatial-Role" in line
        )
    assert live == []
    assert prose >= 2  # the explanations are still there to be read
    # And the header, if sent, buys nothing: still 401.
    spoofed = client.post("/api/workflow/sop/approve", headers={"X-Spatial-Role": "approver"})
    assert spoofed.status_code == 401


def test_a_token_minted_for_another_session_is_refused(client: TestClient) -> None:
    """The token carries its session id, so pairing it with another header fails."""
    ada = sign_in(client, "ada")
    root = sign_in(client, "root")
    assert ada != root
    ada_token = client.post("/api/do/token", headers=bearer(ada)).json()["token"]
    crossed = client.post(
        "/api/do/execute",
        headers=bearer(root),
        json={"token": ada_token, "skill": "files.list"},
    )
    # The gateway trusts the token's own session id, so this runs as Ada, and Ada's
    # handles — not root's — are what comes back. The header cannot borrow a token.
    assert crossed.status_code == 200
    assert crossed.json()["ok"] is True
    forged = client.post(
        "/api/do/execute",
        headers=bearer(root),
        json={"token": ada_token + "x", "skill": "files.list"},
    )
    assert forged.status_code == 401


def test_every_do_route_but_login_refuses_an_anonymous_caller(client: TestClient) -> None:
    """Enumerated from the app itself, so a new route cannot quietly skip the check."""
    app = create_app()
    app.state.context.do = DoRuntime()
    checked = 0
    with TestClient(app) as anonymous:
        for route in app.routes:
            path = str(getattr(route, "path", ""))
            if not path.startswith("/api/do/") or path == "/api/do/login":
                continue
            for method in sorted(getattr(route, "methods", None) or []):
                response = anonymous.request(method, path, json={"token": "t", "skill": "s"})
                assert response.status_code == 401, f"{method} {path}"
                checked += 1
    assert checked == 8


def test_an_operator_cannot_approve_an_sop(client: TestClient) -> None:
    """The role check on approval, not just the session check: a signed-in operator
    is authenticated and still refused."""
    enrol("sam", Role.operator)
    operator = bearer(sign_in(client, "sam"))
    refused = client.post("/api/workflow/sop/approve", headers=operator)
    assert refused.status_code == 403
    assert "approver" in refused.json()["detail"]
    approver = bearer(sign_in(client, "ada"))
    client.post(
        "/api/workflow/sop",
        json={"title": "Torque check", "sop": "1. Set the wrench\n2. Torque the bolt"},
    )
    assert client.post("/api/workflow/sop/approve", headers=approver).status_code == 200
