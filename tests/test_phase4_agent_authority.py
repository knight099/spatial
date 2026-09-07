"""The Phase-4 projection agent, settled: a session for every mutation, and an audit line each.

Six verbs under `/api/agent/*` predate Stage 3's gateway, draw on the desk through
`context.planar_surface` and append Phase-4 records. Stage 9's and Stage 10's carry-forwards both
asked whether they should survive; the settlement is that they do, gated and audited, and this file
is what makes that a measurement rather than a paragraph.

Three claims, each asserted from both sides.

**A desk with no gateway cannot use them at all.** `503` on every one of the six, with the reason
the desk gives — and `GET /api/agent` still `200`, because a read of the drafting state changes
nothing and a desk that cannot report its own state would be a different regression.

**An anonymous caller is not an operator.** `401` on all six with no `Authorization` header and
`200`-or-`409` with one, so a gate that had been deleted would fail here rather than pass quietly.

**Every mutation leaves exactly one line.** The count is asserted before and after each verb, so a
handler that audited twice fails as loudly as one that audited not at all, and every line is
checked to name the principal, the role and `decided_by: route` — the field that stops a reader
mistaking one of these for a decision the `PolicyEngine` made.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.routes.agent import ROUTE_DECIDED
from core.calibration.models import PlanarCalibration
from core.calibration.persistence import PlanarCalibrationRepository
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.persistence.phase4 import Phase4Repository

SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"
CHEAP = 12

#: The six that change something, as (method, path, body). Named once so a seventh verb added
#: without a session is a failure in one place.
MUTATING: tuple[tuple[str, str, dict[str, str] | None], ...] = (
    ("POST", "/api/agent/observe", {}),
    ("POST", "/api/agent/plan", {"instruction": "highlight the cup"}),
    ("POST", "/api/agent/application", {"request": "Read chapter one; write summary"}),
    ("POST", "/api/agent/approve", None),
    ("DELETE", "/api/agent", None),
    ("POST", "/api/agent/layout/desk-1-projector-1/restore", None),
)


def call(client: TestClient, method: str, path: str, body: dict[str, str] | None,
         headers: dict[str, str] | None = None) -> int:
    if method == "DELETE":
        return client.delete(path, headers=headers).status_code
    return client.post(path, json=body if body is not None else None, headers=headers).status_code


@pytest.fixture
def commissioned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A desk with a gateway, a principal and a Phase-4 database of its own."""
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    write_credential(
        settings.do_credentials_path, "ada", SECRET, Role.approver,
        display_name="Ada Lovelace", iterations=CHEAP,
    )
    return root


def desk_mapping(camera_id: str) -> PlanarCalibration:
    """A calibration `approve` will accept: identity-ish, and for this desk's own camera."""
    return PlanarCalibration(
        id="saved-desk-mapping",
        camera_id=camera_id,
        desk_id="desk-1",
        projector_id="sim-projector",
        camera_to_desk_matrix=[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )


@pytest.fixture
def client(commissioned: Path, tmp_path: Path) -> Iterator[TestClient]:
    app = create_app()
    context = app.state.context
    context.do = DoRuntime()
    repository = Phase4Repository(f"sqlite:///{tmp_path / 'phase4.db'}")
    repository.initialize()
    context.phase4_repository = repository
    calibrations = PlanarCalibrationRepository(tmp_path / "calibrations")
    calibration = desk_mapping(context.camera.id)
    calibrations.save(calibration)
    context.planar_calibration_repository = calibrations
    context.latest_planar_calibration = calibration
    with TestClient(app) as opened:
        yield opened


def sign_in(client: TestClient) -> dict[str, str]:
    response = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['session_id']}"}


def lines(kind: str = "phase4") -> tuple[dict[str, object], ...]:
    """The audit lines this surface wrote, and only those: a login is not a projection."""
    from core.do.audit import AuditLog

    entries = AuditLog(settings.do_audit_path).read_all()
    return tuple(
        entry for entry in entries if str(entry.get("event", "")).startswith(kind)
    )


# --- no gateway ------------------------------------------------------------------------


def test_a_desk_with_no_gateway_cannot_drive_the_projection_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """503, with the reason — and the read still answers, which is the paired positive."""
    monkeypatch.setattr(settings, "do_token_secret", None)
    app = create_app()
    app.state.context.do = DoRuntime()
    with TestClient(app) as unconfigured:
        for method, path, body in MUTATING:
            assert call(unconfigured, method, path, body) == 503, path
        assert unconfigured.get("/api/agent").status_code == 200
        assert unconfigured.get("/api/agent").json()["stage"] == "idle"


# --- no session ------------------------------------------------------------------------


def test_every_mutating_verb_refuses_an_anonymous_caller(client: TestClient) -> None:
    """401 without a bearer credential, and not one of the six is missed."""
    for method, path, body in MUTATING:
        status = call(client, method, path, body)
        assert status == 401, f"{method} {path} answered {status}"
    # Nothing was drawn and nothing was recorded: a 401 that had already acted would leave a line.
    assert lines() == ()
    # The paired positive: with a session the same verbs are reachable. `observe` is the one that
    # needs no prior state, so its success is what proves the 401s above were about the credential.
    assert call(client, "POST", "/api/agent/observe", {}, sign_in(client)) == 200


def test_the_read_needs_no_session_and_writes_nothing(client: TestClient) -> None:
    """`GET /api/agent` is left open deliberately, and it is not audited."""
    assert client.get("/api/agent").status_code == 200
    assert lines() == ()


# --- one line per mutation -------------------------------------------------------------


def test_each_mutation_writes_exactly_one_audited_line(client: TestClient) -> None:
    """Observe, plan, approve, restore, clear — counted one at a time, in order."""
    headers = sign_in(client)
    expected: list[str] = []

    assert call(client, "POST", "/api/agent/observe", {}, headers) == 200
    expected.append("phase4_scene_observed")
    assert [entry["event"] for entry in lines()] == expected

    planned = client.post(
        "/api/agent/plan", json={"instruction": "highlight the cup"}, headers=headers
    )
    assert planned.status_code == 200, planned.text
    expected.append("phase4_plan_drafted")
    assert [entry["event"] for entry in lines()] == expected

    approved = client.post("/api/agent/approve", headers=headers)
    assert approved.status_code == 200, approved.text
    assert approved.json()["stage"] == "applied"
    expected.append("phase4_projection_approved")
    assert [entry["event"] for entry in lines()] == expected
    calibration_id = str(lines()[-1]["calibration_id"])
    assert len(calibration_id) > 0

    restored = client.post(f"/api/agent/layout/{calibration_id}/restore", headers=headers)
    assert restored.status_code == 200, restored.text
    expected.append("phase4_projection_restored")
    assert [entry["event"] for entry in lines()] == expected

    assert client.delete("/api/agent", headers=headers).json()["stage"] == "idle"
    expected.append("phase4_projection_cleared")
    assert [entry["event"] for entry in lines()] == expected

    # Five verbs, five lines, and every one names who asked and says nobody's policy decided it.
    written = lines()
    assert len(written) == 5
    for entry in written:
        assert entry["principal_id"] == "ada"
        assert entry["role"] == "approver"
        assert entry["allowed"] is True
        assert entry["decided_by"] == ROUTE_DECIDED
        assert "Phase-4" in str(entry["reason"])
        assert isinstance(entry["session_id"], str) and len(str(entry["session_id"])) >= 16


def test_an_application_is_drafted_and_audited_once(client: TestClient) -> None:
    """The sixth verb, which needs an observation first, so it gets its own walk."""
    headers = sign_in(client)
    assert call(client, "POST", "/api/agent/observe", {}, headers) == 200
    drafted = client.post(
        "/api/agent/application",
        json={"request": "Read chapter one; write summary; review notes"},
        headers=headers,
    )
    assert drafted.status_code == 200, drafted.text
    assert drafted.json()["plan"]["actions"][0]["kind"] == "application"
    assert [entry["event"] for entry in lines()] == [
        "phase4_scene_observed",
        "phase4_application_drafted",
    ]
    assert lines()[-1]["designer"] == "local"


def test_a_refused_mutation_is_not_audited_as_one_that_happened(client: TestClient) -> None:
    """Approving with nothing planned is 409, and leaves the log where it was."""
    headers = sign_in(client)
    assert call(client, "POST", "/api/agent/approve", None, headers) == 409
    assert call(client, "POST", "/api/agent/layout/nobody-saved-this/restore", None, headers) == 404
    assert lines() == ()
    # And the log is not simply unwritable: one real mutation lands.
    assert call(client, "POST", "/api/agent/observe", {}, headers) == 200
    assert len(lines()) == 1
