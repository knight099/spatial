"""`GET /api/edition/state`: the desk answering what it is and what it was sold.

Stage 6A's carry-forward item 4: nothing over HTTP said which artefact or which licence a
station was running, so an auditor at the bench had to take the edition from a build record and
the licence from the file. This asserts the route answers both, from the one place that holds
each, and that it cannot be used to change either.

The trap this file is written against is a state route that reads as informative while being
constant. Every field is asserted by value against a licence this test signed — the edition, the
station, the expiry, the capability set — and the two branches that differ (a valid licence and
an expired one) are asserted against the *same* desk configuration, so a route that returned a
fixed payload would fail both.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.do_runtime import DoRuntime, build_edition
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.do.tokens import EVERY_CAPABILITY, Capability
from core.editions import Licence, capabilities_in_edition, sign_licence

SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"
LICENCE_SECRET = b"a vendor signing secret, 16+"
STATION = "bench-6a-route"
OTHER_STATION = "bench-6a-spare"
CHEAP = 12

#: Narrower than an approver's role grants, so `capabilities` in the payload is the licence
#: speaking and not the role.
GRANTED: frozenset[Capability] = frozenset(
    {Capability.surface_read, Capability.files_list, Capability.files_read}
)
SAFE_MODE_SET: frozenset[Capability] = GRANTED | {Capability.verify_record}


def names(capabilities: frozenset[Capability]) -> list[str]:
    shipped = capabilities_in_edition(build_edition())
    return sorted(str(item) for item in capabilities & shipped)


def wire_for(*, expired: bool = False, station: str = STATION) -> str:
    now_s = time.time()
    licence = Licence(
        id="lic-route",
        customer="A Factory",
        edition=build_edition(),
        capabilities=GRANTED,
        station_ids=frozenset({station, OTHER_STATION}),
        issued_at_s=now_s - 100.0,
        expires_at_s=now_s - 1.0 if expired else now_s + 3600.0,
    )
    return sign_licence(licence, LICENCE_SECRET)


def configure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wire: str | None,
    secret: bytes | None = LICENCE_SECRET,
) -> None:
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    monkeypatch.setattr(settings, "verify_station_id", STATION)
    monkeypatch.setattr(
        settings,
        "licence_secret",
        None if secret is None else SecretStr(secret.decode("utf-8")),
    )
    if wire is None:
        monkeypatch.setattr(settings, "licence_path", None)
    else:
        path = root / "licence.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(wire, encoding="utf-8")
        monkeypatch.setattr(settings, "licence_path", path)
    write_credential(
        settings.do_credentials_path, "ada", SECRET, Role.approver, display_name="Ada", iterations=CHEAP
    )
    # A second principal, so `asked_by` cannot pass as a constant.
    write_credential(
        settings.do_credentials_path,
        "grace",
        SECRET,
        Role.operator,
        display_name="Grace",
        iterations=CHEAP,
    )


def opened(app_client: TestClient, principal: str = "ada") -> dict[str, object]:
    response = app_client.post("/api/do/login", json={"principal_id": principal, "secret": SECRET})
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    state = app_client.get(
        "/api/edition/state", headers={"Authorization": f"Bearer {session_id}"}
    )
    assert state.status_code == 200, state.text
    body = state.json()
    assert isinstance(body, dict)
    return body


@contextmanager
def client() -> Iterator[TestClient]:
    """A desk built *after* `configure` has run, because the licence is read at build time."""
    app = create_app()
    app.state.context.do = DoRuntime()
    with TestClient(app) as instance:
        yield instance


def test_an_unstamped_tree_says_so_rather_than_inventing_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No stamp beside `core/editions/` means no version and no build time, and the route says it.

    The stamp is looked for at a patched, absent path rather than at the real one, so this
    asserts the branch and not the tree it happens to run in: the same file ships inside a built
    artefact, where the real `stamp_path()` exists.
    """
    configure(tmp_path, monkeypatch, wire=wire_for())
    monkeypatch.setattr(
        "apps.spatial_server.routes.edition.stamp_path", lambda: tmp_path / "absent-stamp.py"
    )
    with client() as instance:
        body = opened(instance)

    assert body["stamped"] is False
    # The fallback is the gateway's own answer, not a literal: in a checkout that is `developer`
    # and in an artefact it is whatever built it.
    assert body["edition"] == str(build_edition())
    assert body["version"] is None
    assert body["built_at_s"] is None
    reason = body["unstamped_reason"]
    assert isinstance(reason, str)
    assert "source checkout" in reason, reason


def test_a_stamped_artefact_reports_what_built_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The half a source checkout cannot exercise, against a stamp written here.

    `stamp_path` is patched rather than a `_stamp.py` being dropped into `core/editions/`: a
    stamp left behind by a test would make every later test in the process believe this tree is
    a built industrial artefact.
    """
    configure(tmp_path, monkeypatch, wire=wire_for())
    stamp = tmp_path / "_stamp.py"
    stamp.write_text(
        'EDITION = "industrial"\nVERSION = "6.1.0"\nBUILT_AT_S = 1_760_000_000.5\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("apps.spatial_server.routes.edition.stamp_path", lambda: stamp)

    with client() as instance:
        body = opened(instance)

    assert body["stamped"] is True
    assert body["edition"] == "industrial"
    assert body["version"] == "6.1.0"
    assert body["built_at_s"] == 1_760_000_000.5
    assert body["unstamped_reason"] is None


def test_a_valid_licence_is_reported_field_by_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What was signed, what binds, and who asked."""
    configure(tmp_path, monkeypatch, wire=wire_for())
    with client() as instance:
        body = opened(instance)

    assert body["licence_configured"] is True
    assert body["safe_mode"] is None
    assert body["station_id"] == STATION
    assert body["asked_by"] == "ada"
    licence = body["licence"]
    assert isinstance(licence, dict)
    assert licence["id"] == "lic-route"
    assert licence["customer"] == "A Factory"
    assert licence["edition"] == str(build_edition())
    assert licence["station_ids"] == sorted([STATION, OTHER_STATION])
    expires_at_s = licence["expires_at_s"]
    assert isinstance(expires_at_s, float)
    assert time.time() < expires_at_s < time.time() + 3601.0
    issued_at_s = licence["issued_at_s"]
    assert isinstance(issued_at_s, float)
    assert issued_at_s < expires_at_s
    # The set every token is minted from — narrower than the approver role, so the licence is
    # visibly the thing deciding.
    assert body["capabilities"] == names(GRANTED)
    assert "files.write" not in body["capabilities"]

    # The same desk, a different caller: `asked_by` is whoever asked, and the licence's
    # capability set is a property of the bench rather than of the role asking.
    with client() as second:
        other = opened(second, "grace")
    assert other["asked_by"] == "grace"
    assert other["capabilities"] == body["capabilities"]


def test_an_expired_licence_is_reported_as_safe_mode_and_not_as_an_unlicensed_desk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The distinction an auditor cannot afford to lose: never licensed, or lapsed."""
    configure(tmp_path, monkeypatch, wire=wire_for(expired=True))
    with client() as instance:
        body = opened(instance)

    assert body["licence"] is None
    # `licence_configured` is what separates this from a desk nobody ever licensed.
    assert body["licence_configured"] is True
    safe_mode = body["safe_mode"]
    assert isinstance(safe_mode, dict)
    assert safe_mode["read_only"] is True
    reason = safe_mode["reason"]
    assert isinstance(reason, str)
    assert "expired" in reason, reason
    assert body["capabilities"] == names(SAFE_MODE_SET)


def test_a_desk_with_no_licence_configured_says_so_and_is_not_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A development desk. The paired positive: unlicensed is not safe mode."""
    configure(tmp_path, monkeypatch, wire=None)
    with client() as instance:
        body = opened(instance)

    assert body["licence_configured"] is False
    assert body["licence"] is None
    assert body["safe_mode"] is None
    assert body["capabilities"] == names(EVERY_CAPABILITY)
    assert "files.delete" in body["capabilities"]


def test_no_secret_and_no_signature_reaches_the_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route publishes what a licence *says*, never the bytes that prove it."""
    wire = wire_for()
    configure(tmp_path, monkeypatch, wire=wire)
    with client() as instance:
        body = opened(instance)

    rendered = repr(body)
    payload, _, signature = wire.partition(".")
    for secret in (LICENCE_SECRET.decode("utf-8"), GATEWAY_SECRET, SECRET, payload, signature):
        assert secret not in rendered, secret
    # And the paired positive, so this is not passing on an empty payload.
    assert "A Factory" in rendered


def test_the_route_refuses_a_caller_with_no_session_and_a_desk_with_no_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two refusals, both by the shared dependency rather than by this route's own rule."""
    configure(tmp_path, monkeypatch, wire=wire_for())
    with client() as instance:
        anonymous = instance.get("/api/edition/state")
        assert anonymous.status_code == 401, anonymous.text
        assert "Sign in" in anonymous.json()["detail"]
        # The paired positive: with a session the same desk answers.
        assert opened(instance)["station_id"] == STATION

    monkeypatch.setattr(settings, "do_token_secret", None)
    monkeypatch.setattr(settings, "do_token_secret_path", tmp_path / "absent-key")
    with client() as instance:
        unconfigured = instance.get("/api/edition/state")
        assert unconfigured.status_code == 503, unconfigured.text
        assert "SPATIAL_DO_TOKEN_SECRET" in unconfigured.json()["detail"]
