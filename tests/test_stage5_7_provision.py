"""Stage 5.7 Task 5: a screenless desk can be provisioned once, and only once.

Every test here points `Settings` at a `tmp_path`, because the thing under test writes
credentials and a signing key. Nothing in this file may touch `configs/`: the real
credentials file holds password hashes for the people who may approve things.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.provision_runtime import (
    CODE_ALPHABET,
    CODE_LENGTH,
    CONFIRMATION_S,
    MAX_ATTEMPTS,
    MIN_SECRET_LENGTH,
    PROVISION_PREFIX,
    ProvisionRuntime,
    is_local_client,
    is_provisioned,
    provisioning_ops,
    read_token_secret,
    refresh_provisioning,
)
from apps.spatial_server.routes.provision import PROVISION_CAPABILITIES
from core.config import settings
from core.do.credentials import load_credentials, write_credential
from core.do.identity import Role
from core.do.tokens import Capability
from core.surface import AddOp, RectMM, RemoveOp, SceneElement

MODULE = (
    Path(__file__).resolve().parents[1] / "apps" / "spatial_server" / "routes" / "provision.py"
)
# pbkdf2 at the shipped iteration count costs a tenth of a second, and these tests write
# several credentials that nothing ever verifies.
CHEAP_ITERATIONS = 10
SECRET = "a-long-enough-secret"


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An unprovisioned, non-simulated desk whose secrets all live in `tmp_path`."""
    monkeypatch.setattr(settings, "simulation", False)
    monkeypatch.setattr(settings, "do_credentials_path", tmp_path / "do-credentials.json")
    monkeypatch.setattr(settings, "do_token_secret_path", tmp_path / "do-token-secret")
    monkeypatch.setattr(settings, "do_audit_path", tmp_path / "do-audit.jsonl")
    monkeypatch.setattr(settings, "do_file_root", tmp_path / "do-files")
    monkeypatch.setattr(settings, "do_token_secret", None)
    return tmp_path


@pytest.fixture
def api(desk: Path) -> tuple[TestClient, ServerContext]:
    """A client and the context it is talking to.

    The client carries an explicit address: Starlette's default is the literal string
    `testclient`, which `is_local_client` refuses — correctly, since a hostname is not an
    address and whoever controls DNS must not decide whether provisioning is local.
    """
    context = ServerContext.create()
    return TestClient(create_app(context), client=("127.0.0.1", 51234)), context


def _claim(client: TestClient, code: str, secret: str = SECRET) -> Response:
    return client.post(
        "/api/provision/claim",
        json={"code": code, "principal_id": "ada", "secret": secret},
    )


def _seed_principal() -> None:
    write_credential(
        settings.do_credentials_path,
        "ada",
        SECRET,
        Role.admin,
        iterations=CHEAP_ITERATIONS,
    )


def test_a_desk_with_no_principal_is_unprovisioned_and_one_with_a_principal_is_not(
    desk: Path,
) -> None:
    """The paired positive and negative: the check reads the file, not a flag."""
    assert is_provisioned(settings) is False
    _seed_principal()
    assert is_provisioned(settings) is True


def test_an_unreadable_credentials_file_closes_provisioning(desk: Path) -> None:
    """An unreadable file is a fault to fix, not an invitation to write a fresh admin."""
    settings.do_credentials_path.write_text("{not json", encoding="utf-8")
    assert is_provisioned(settings) is True


def test_provisioning_is_refused_once_a_principal_exists(
    api: tuple[TestClient, ServerContext],
) -> None:
    client, context = api
    code = context.provision.pairing_code()
    first = _claim(client, code)
    assert first.status_code == 200, first.text
    assert first.json()["principal_id"] == "ada"
    assert first.json()["role"] == "admin"
    # One shot, forever: the second attempt is refused with the code that just worked.
    second = _claim(client, code)
    assert second.status_code == 410
    assert "already provisioned" in second.json()["detail"]
    # And the file holds exactly one principal, not two.
    assert load_credentials(settings.do_credentials_path).principal_ids() == ("ada",)


def test_a_wrong_code_is_refused_and_counted_and_rotates_at_the_limit(
    api: tuple[TestClient, ServerContext],
) -> None:
    client, context = api
    # `O` and `1` are not in the alphabet, so this can never be the real code.
    original = context.provision.pairing_code()
    for attempt in range(1, MAX_ATTEMPTS):
        assert _claim(client, "WRONG1").status_code == 403
        assert client.get("/api/provision/state").json()["attempts"] == attempt
    assert context.provision.pairing_code() == original
    # The limit rotates the projected code, so a guesser has to come and look again.
    assert _claim(client, "WRONG1").status_code == 403
    assert context.provision.pairing_code() != original
    assert client.get("/api/provision/state").json()["attempts"] == 0
    # And nothing was written by any of that.
    assert is_provisioned(settings) is False


def test_provisioning_over_a_non_local_origin_is_refused(
    api: tuple[TestClient, ServerContext],
) -> None:
    client, context = api
    body = {
        "code": context.provision.pairing_code(),
        "principal_id": "ada",
        "secret": SECRET,
    }
    refused = client.post(
        "/api/provision/claim", json=body, headers={"Origin": "https://example.invalid"}
    )
    assert refused.status_code == 403
    assert "own network" in refused.json()["detail"]
    assert is_provisioned(settings) is False
    # Paired positive: the identical request from a local origin succeeds, so what was
    # refused is the origin and not the request.
    allowed = client.post(
        "/api/provision/claim", json=body, headers={"Origin": "http://192.168.1.40:8000"}
    )
    assert allowed.status_code == 200, allowed.text


def test_a_non_local_client_address_is_refused() -> None:
    # Not `203.0.113.x`: `ipaddress` reports the documentation ranges as private, so a
    # TEST-NET address would assert the opposite of what it looks like.
    for address in ("8.8.8.8", "93.184.216.34", "", "desk.local", "2001:4860:4860::8888"):
        assert is_local_client(address) is False
    for address in ("127.0.0.1", "192.168.1.40", "10.0.0.2", "169.254.3.4", "::1"):
        assert is_local_client(address) is True


def test_a_short_secret_is_refused(api: tuple[TestClient, ServerContext]) -> None:
    client, context = api
    code = context.provision.pairing_code()
    assert _claim(client, code, secret="x" * (MIN_SECRET_LENGTH - 1)).status_code == 400
    assert is_provisioned(settings) is False
    # Exactly the minimum is accepted: the boundary is not one character out.
    ok = _claim(client, code, secret="y" * MIN_SECRET_LENGTH)
    assert ok.status_code == 200, ok.text


def test_a_secret_is_generated_and_never_projected(
    api: tuple[TestClient, ServerContext],
) -> None:
    client, context = api
    assert read_token_secret(settings) is None
    assert _claim(client, context.provision.pairing_code()).status_code == 200
    written = read_token_secret(settings)
    assert written is not None
    # Long enough to sign with, and readable by nobody but the desk's own account.
    assert len(written) >= 32
    assert settings.do_token_secret_path.stat().st_mode & 0o077 == 0
    confirmed_at_s = context.provision.confirmed_at_s
    assert confirmed_at_s is not None
    asyncio.run(refresh_provisioning(context, now_s=confirmed_at_s))
    contents = " ".join(str(element.content) for element in context.scene_store.scene.elements)
    assert written not in contents
    # Paired positive: something *is* on the desk, and it names the principal. Without this
    # line the assertion above would pass on an empty scene.
    assert "ada" in contents


def test_the_gateway_stops_refusing_once_the_desk_is_provisioned(
    api: tuple[TestClient, ServerContext],
) -> None:
    """The point of the whole task: 503 before, a real session after."""
    client, context = api
    before = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
    assert before.status_code == 503
    assert _claim(client, context.provision.pairing_code()).status_code == 200
    after = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
    assert after.status_code == 200, after.text
    assert after.json()["principal_id"] == "ada"
    assert after.json()["role"] == "admin"


def test_provisioning_is_recorded_in_the_audit_log(
    api: tuple[TestClient, ServerContext],
) -> None:
    """The one action nobody was signed in for must not be the one with no line."""
    client, context = api
    assert _claim(client, context.provision.pairing_code()).status_code == 200
    lines = [
        line
        for line in settings.do_audit_path.read_text(encoding="utf-8").splitlines()
        if "provision.first_principal" in line
    ]
    assert len(lines) == 1
    assert "ada" in lines[0]
    # The secret is not in the log, and neither is the signing key.
    written = read_token_secret(settings)
    assert written is not None
    assert SECRET not in lines[0]
    assert written not in lines[0]


def test_the_environment_secret_wins_over_a_provisioned_file(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A station whose unit file states a secret is stating it."""
    settings.do_token_secret_path.write_text("from-the-file-and-long-enough\n", encoding="utf-8")
    assert read_token_secret(settings) == "from-the-file-and-long-enough"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr("from-the-environment"))
    assert read_token_secret(settings) == "from-the-environment"


def test_the_state_route_never_returns_the_pairing_code(
    api: tuple[TestClient, ServerContext],
) -> None:
    client, context = api
    payload = client.get("/api/provision/state").json()
    assert payload["provisioned"] is False
    assert payload["role"] == "admin"
    assert payload["capabilities"] == ["admin.configure"]
    assert payload["min_secret_length"] == MIN_SECRET_LENGTH
    code = context.provision.pairing_code()
    assert code not in str(payload)
    # Paired positive: the code exists and is the shape the panel draws.
    assert len(code) == CODE_LENGTH
    assert set(code) <= set(CODE_ALPHABET)


def test_the_route_declares_exactly_one_capability() -> None:
    assert PROVISION_CAPABILITIES == frozenset({Capability.admin_configure})


def test_provisioning_cannot_reach_a_broker_or_a_skill() -> None:
    """Read the module: it may not import the machinery it exists to switch on."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    for forbidden in ("broker", "skillregistry", "skillrequest", "dogateway", "register_"):
        offenders = [name for name in imported if forbidden in name.lower()]
        assert offenders == [], offenders
    # Paired positive over the same walk: it *does* import the credentials writer, so a
    # renamed module cannot satisfy the assertions above by importing nothing at all.
    assert "apps.spatial_server.provision_runtime.provision" in imported
    assert "core.do.tokens.Capability" in imported
    # No role is representable in a request, so no route here can mint an approver.
    source = MODULE.read_text(encoding="utf-8")
    assert "Role(" not in source
    assert "role=" not in source


def test_the_provisioning_panel_is_the_only_thing_on_the_desk(desk: Path) -> None:
    """A guidance panel beside a "set your password" panel is a phishing surface."""
    context = ServerContext.create()
    context.scene_store.mutate(
        AddOp(
            element=SceneElement(
                id="guidance-step",
                kind="text",
                bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=20.0),
                content="Fit the bracket",
            )
        )
    )
    context.scene_store.mutate(*provisioning_ops(context, now_s=1.0, config=settings))
    ids = set(context.scene_store.scene.element_ids())
    assert "guidance-step" not in ids
    assert all(item.startswith(PROVISION_PREFIX) for item in ids)
    # Paired positive: four elements, not zero. A blank desk satisfies the line above.
    assert len(ids) == 4
    assert f"{PROVISION_PREFIX}code" in ids


def test_the_cursor_survives_the_provisioning_panel(desk: Path) -> None:
    """A ring that tracks a fingertip cannot ask anybody for a secret."""
    context = ServerContext.create()
    for element_id in ("pointer", "dwell-ring-left"):
        context.scene_store.mutate(
            AddOp(
                element=SceneElement(
                    id=element_id,
                    kind="ring",
                    bounds=RectMM(x_mm=5.0, y_mm=5.0, w_mm=10.0, h_mm=10.0),
                )
            )
        )
    context.scene_store.mutate(*provisioning_ops(context, now_s=1.0, config=settings))
    ids = set(context.scene_store.scene.element_ids())
    assert {"pointer", "dwell-ring-left"} <= ids
    assert len(ids) == 6


def test_the_confirmation_appears_and_then_goes_away(desk: Path) -> None:
    context = ServerContext.create()
    _seed_principal()
    context.provision.confirmed_at_s = 100.0
    context.provision.confirmed_principal = "ada"
    context.scene_store.mutate(*provisioning_ops(context, now_s=100.0, config=settings))
    assert set(context.scene_store.scene.element_ids()) == {f"{PROVISION_PREFIX}confirmation"}
    # And it is gone once the window passes, rather than sitting on the desk forever.
    context.scene_store.mutate(
        *provisioning_ops(context, now_s=100.0 + CONFIRMATION_S + 0.1, config=settings)
    )
    assert set(context.scene_store.scene.element_ids()) == set()


def test_a_provisioned_desk_draws_no_provisioning_panel(desk: Path) -> None:
    context = ServerContext.create()
    _seed_principal()
    assert provisioning_ops(context, now_s=1.0, config=settings) == ()
    # And a stale panel from before provisioning is removed, not left behind.
    context.scene_store.mutate(
        AddOp(
            element=SceneElement(
                id=f"{PROVISION_PREFIX}code",
                kind="text",
                bounds=RectMM(x_mm=1.0, y_mm=1.0, w_mm=10.0, h_mm=10.0),
                content="ABCDEF",
            )
        )
    )
    assert provisioning_ops(context, now_s=1.0, config=settings) == (
        RemoveOp(id=f"{PROVISION_PREFIX}code"),
    )


async def test_a_simulated_desk_is_never_blanked_to_demand_a_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulation is a development desk, not an appliance awaiting commissioning."""
    monkeypatch.setattr(settings, "simulation", True)
    monkeypatch.setattr(settings, "do_credentials_path", tmp_path / "none.json")
    context = ServerContext.create()
    assert await refresh_provisioning(context, now_s=1.0) is False
    assert context.scene_store.scene.elements == ()


async def test_a_real_desk_draws_the_panel_and_then_stops_changing_the_scene(
    desk: Path,
) -> None:
    context = ServerContext.create()
    assert await refresh_provisioning(context, now_s=1.0) is True
    version = context.scene_store.version
    assert version > 0
    # Idempotent: the second cycle writes nothing, so an idle unprovisioned desk does not
    # broadcast a diff thirty times a second.
    assert await refresh_provisioning(context, now_s=1.1) is False
    assert context.scene_store.version == version


def test_the_pairing_code_is_stable_within_a_process_and_differs_between_them() -> None:
    one = ProvisionRuntime()
    assert one.pairing_code() == one.pairing_code()
    # Two apps in one process must not share a code; a module global would give them one.
    codes = {ProvisionRuntime().pairing_code() for _ in range(8)}
    assert len(codes) == 8
