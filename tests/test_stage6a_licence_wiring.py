"""The signed licence reaching the gateway that is actually running.

Stage 6A built `Licence`, `LicenceState`, `SafeMode` and `effective_capabilities`, and left
them with no caller: the running gateway narrowed its capabilities from
`settings.do_licensed_capabilities`, an unsigned, unexpiring, station-unbound comma-separated
string. So a signed licence could be expired, tampered with, or issued for a different bench,
and this desk would run on it anyway. Every test here asserts against the gateway
`build_gateway` composes, not against the pure functions, because that gap was in the wiring
and nowhere else.

The two traps this file is written against:

- **A licence test that only asserts a denial proves nothing.** Every narrowing is asserted as
  an equality over the capability set, and every denial is paired with something the same desk
  still allows. A gateway that refused everything would fail every test here.
- **"Read-only" cannot be expressed as a capability set.** `verify.start_unit` and
  `verify.seal` require the identical capability at the identical tier, so the assertion that
  matters is that safe mode holds the first and lets the second through — and it is written as
  two halves of one test, over one desk, so a change that refuses both cannot pass.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import SecretStr

from apps.spatial_server.do_runtime import DoRuntime, build_edition
from apps.spatial_server.main import create_app
from core.config import settings
from core.do.audit import AuditLog
from core.do.credentials import write_credential
from core.do.gateway import DoGateway
from core.do.identity import Role
from core.do.registry import SkillRequest
from core.do.tokens import EVERY_CAPABILITY, Capability, InvalidToken
from core.editions import Edition, Licence, LicenceState, capabilities_in_edition, sign_licence

SECRET = "correct horse battery staple"
GATEWAY_SECRET = "sixteen bytes at least, honestly"
LICENCE_SECRET = b"a vendor signing secret, 16+"
STATION = "bench-6a"
OTHER_STATION = "bench-somewhere-else"
CHEAP = 12

#: What a licence for this bench grants unless a test says otherwise: the desk's own surface
#: and its files, and nothing that records a unit.
GRANTED: frozenset[Capability] = frozenset(
    {
        Capability.surface_read,
        Capability.surface_write,
        Capability.files_list,
        Capability.files_read,
    }
)

#: What safe mode leaves: reads, plus the one capability that seals the open unit.
SAFE_MODE_SET: frozenset[Capability] = frozenset(
    {
        Capability.surface_read,
        Capability.files_list,
        Capability.files_read,
        Capability.verify_record,
    }
)


def licence_for(
    *,
    capabilities: frozenset[Capability] = GRANTED,
    station_ids: frozenset[str] = frozenset({STATION}),
    expired: bool = False,
    edition: Edition | None = None,
) -> Licence:
    """A licence against the real clock, because `build_licence` reads the real clock."""
    now_s = time.time()
    return Licence(
        id="lic-6a",
        customer="A Factory",
        edition=edition or build_edition(),
        capabilities=capabilities,
        station_ids=station_ids,
        issued_at_s=now_s - 100.0,
        expires_at_s=now_s - 1.0 if expired else now_s + 3600.0,
    )


@dataclass
class Desk:
    """A commissioned desk: the composed gateway, its licence state, and a live token."""

    gateway: DoGateway
    licence: LicenceState | None
    token: str
    session_id: str
    audit_path: Path

    def run(self, skill: str, arguments: Mapping[str, str] | None = None) -> tuple[bool, str]:
        request = SkillRequest(skill=skill, arguments=dict(arguments or {}))
        result = self.gateway.execute(self.token, request, 1.0)
        return result.ok, result.summary

    def capabilities(self) -> frozenset[Capability]:
        token, _ = self.gateway.issue_token(self.session_id, 1.0)
        return token.capabilities

    def entries(self, event: str) -> list[dict[str, object]]:
        return [line for line in AuditLog(self.audit_path).read_all() if line.get("event") == event]


def commission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wire: str | None,
    vendor_secret: bytes | None = LICENCE_SECRET,
    configured: str = "",
    role: Role = Role.approver,
    licensed_path: bool = True,
    bench: str = "first",
) -> Desk:
    """Stand up the real gateway for a station, with or without a licence file.

    `licensed_path=False` means the setting is unset, which is the development desk every other
    test in this repository runs as. `bench` keeps two desks in one test from sharing an audit
    log, so a count of audit lines is a count of what *this* desk wrote.
    """
    root = tmp_path / bench
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", configured)
    monkeypatch.setattr(settings, "verify_station_id", STATION)
    monkeypatch.setattr(
        settings,
        "licence_secret",
        None if vendor_secret is None else SecretStr(vendor_secret.decode("utf-8")),
    )
    if not licensed_path:
        monkeypatch.setattr(settings, "licence_path", None)
    else:
        path = root / "licence.txt"
        if wire is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(wire, encoding="utf-8")
        monkeypatch.setattr(settings, "licence_path", path)

    write_credential(
        settings.do_credentials_path, "ada", SECRET, role, display_name="Ada", iterations=CHEAP
    )
    app = create_app()
    context = app.state.context
    context.do = DoRuntime()
    gateway = context.do.ensure(context)
    assert gateway is not None, context.do.error
    session = gateway.login("ada", SECRET, 0.0)
    _, token = gateway.issue_token(session.id, 0.0)
    return Desk(
        gateway=gateway,
        licence=context.do.licence,
        token=token,
        session_id=session.id,
        audit_path=settings.do_audit_path,
    )


def test_a_signed_licence_narrows_the_desk_and_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The desk-wide set is the licence's, and the token is that set narrowed by the role."""
    desk = commission(tmp_path, monkeypatch, wire=sign_licence(licence_for(), LICENCE_SECRET))

    assert desk.licence is not None
    assert desk.licence.safe_mode is None, desk.licence.safe_mode
    # Equality, not a subset: a gateway that kept `EVERY_CAPABILITY` would fail here, and so
    # would one that refused everything.
    assert desk.gateway.policy.licensed == GRANTED & capabilities_in_edition(build_edition())
    # And it is the licence deciding, not the role: an approver would otherwise be granted
    # `files.write` and `files.delete`, which the licence does not name.
    assert desk.capabilities() == GRANTED
    allowed, reason = desk.run("files.list")
    assert allowed is True, reason
    refused, why = desk.run("files.write")
    assert refused is False
    assert "files.write" in why, why


def test_a_licence_cannot_widen_what_the_role_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A licence granting everything to an operator does not promote them."""
    desk = commission(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(capabilities=EVERY_CAPABILITY), LICENCE_SECRET),
        role=Role.operator,
    )

    # Desk-wide, everything this build ships is licensed — so the absences below are the role
    # binding rather than the licence being narrow.
    assert desk.gateway.policy.licensed == capabilities_in_edition(build_edition())
    granted = desk.capabilities()
    assert Capability.files_write in granted  # the positive half: an operator does write files
    for withheld in (Capability.files_delete, Capability.admin_configure, Capability.sop_approve):
        assert withheld not in granted, withheld
    refused, why = desk.run("files.delete")
    assert refused is False
    assert "files.delete" in why, why


def test_a_licence_cannot_widen_what_the_configuration_already_narrowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two narrowings compose as an intersection, so neither can undo the other."""
    desk = commission(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(capabilities=EVERY_CAPABILITY), LICENCE_SECRET),
        configured="files.list,files.read",
    )

    assert desk.gateway.policy.licensed == {Capability.files_list, Capability.files_read}
    allowed, reason = desk.run("files.list")
    assert allowed is True, reason
    refused, why = desk.run("surface.list_panels")
    assert refused is False
    assert "surface.read" in why, why


def test_an_expired_licence_is_read_only_and_still_seals_the_open_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole reason safe mode is enforced twice, in one test over one desk.

    `verify.start_unit` and `verify.seal` require the identical capability at the identical
    tier, so no capability set can hold the first and pass the second. The first is refused by
    name; the second gets past the gate and is stopped only by its confirmation, which is what
    "the unit on the bench can still be finished" means.
    """
    desk = commission(
        tmp_path, monkeypatch, wire=sign_licence(licence_for(expired=True), LICENCE_SECRET)
    )

    assert desk.licence is not None
    safe_mode = desk.licence.safe_mode
    assert safe_mode is not None
    assert "expired" in safe_mode.reason, safe_mode.reason
    assert safe_mode.read_only is True
    assert desk.gateway.policy.licensed == SAFE_MODE_SET & capabilities_in_edition(build_edition())
    assert Capability.verify_record in desk.capabilities()

    held, why = desk.run("verify.start_unit")
    assert held is False
    assert "safe mode" in why, why
    assert "verify.start_unit" in why, why

    sealed, seal_reason = desk.run("verify.seal")
    assert sealed is False, "no unit is open on this desk, so sealing cannot succeed"
    # The half that matters: it was not refused *by safe mode*. It reached the confirmation
    # rule, which is the same thing that stops it on a fully licensed desk.
    assert "safe mode" not in seal_reason, seal_reason
    assert "confirmed" in seal_reason, seal_reason

    entered = desk.entries("licence.safe_mode_entered")
    assert len(entered) == 1, entered
    assert entered[0]["station_id"] == STATION
    assert desk.entries("licence.adopted") == []


def test_a_licence_issued_for_another_bench_does_not_run_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check that stops a licence file being copied to a second desk."""
    desk = commission(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(station_ids=frozenset({OTHER_STATION})), LICENCE_SECRET),
    )

    assert desk.licence is not None
    assert desk.licence.licence is None, "a licence for another bench is not adopted"
    safe_mode = desk.licence.safe_mode
    assert safe_mode is not None
    assert STATION in safe_mode.reason, safe_mode.reason
    assert len(desk.entries("licence.safe_mode_entered")) == 1
    # The paired positive: the identical licence naming *this* bench is adopted.
    other = commission(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(station_ids=frozenset({STATION})), LICENCE_SECRET),
        bench="second",
    )
    assert other.licence is not None
    assert other.licence.safe_mode is None
    assert len(other.entries("licence.adopted")) == 1
    assert other.entries("licence.safe_mode_entered") == []


def test_a_licence_this_vendor_did_not_sign_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tampered payload, and a desk holding the wrong secret, are both safe mode."""
    wire = sign_licence(licence_for(), LICENCE_SECRET)
    payload, _, signature = wire.partition(".")
    tampered = f"{payload[:-2]}AA.{signature}"
    assert tampered != wire

    desk = commission(tmp_path, monkeypatch, wire=tampered)
    assert desk.licence is not None
    safe_mode = desk.licence.safe_mode
    assert safe_mode is not None
    assert "signed" in safe_mode.reason, safe_mode.reason
    assert desk.gateway.policy.licensed == SAFE_MODE_SET & capabilities_in_edition(build_edition())
    refused, why = desk.run("files.write")
    assert refused is False
    assert "files.write" in why, why
    # `SAFE_MODE_SKILLS` is an allow-list of one, so *every* other skill is held by name —
    # including `files.list`, whose capability safe mode keeps. Both checks have to pass and
    # this one does not, which is fail-closed and deliberate: reading a record back out is a
    # route (`GET /api/verify/record/{serial}`) and needs no skill at all. The paired positive
    # is therefore the sealing skill, asserted in the expired-licence test over one desk.
    held, held_why = desk.run("files.list")
    assert held is False
    assert "safe mode" in held_why, held_why

    # And the same wire with no vendor secret configured at all: still safe mode, and the
    # reason names the setting rather than blaming the licence.
    unset = commission(tmp_path, monkeypatch, wire=wire, vendor_secret=None, bench="second")
    assert unset.licence is not None
    unset_mode = unset.licence.safe_mode
    assert unset_mode is not None
    assert "SPATIAL_LICENCE_SECRET" in unset_mode.reason, unset_mode.reason


def test_a_missing_licence_file_is_safe_mode_but_no_licence_path_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one distinction that decides whether an unlicensed desk can work at all.

    A station commissioned with a licence path whose file has gone is a licence *problem*, and
    read-only is the answer. A desk that was never given a path is a development desk, narrowed
    by `do_licensed_capabilities` and nothing else — which is what every other test in this
    repository is, so if this half broke, it would break all of them.
    """
    missing = commission(tmp_path, monkeypatch, wire=None)
    assert missing.licence is not None
    safe_mode = missing.licence.safe_mode
    assert safe_mode is not None
    assert "could not be read" in safe_mode.reason, safe_mode.reason
    assert Capability.files_write not in missing.capabilities()
    held, why = missing.run("files.write")
    assert held is False
    assert "files.write" in why, why

    unlicensed = commission(
        tmp_path, monkeypatch, wire=None, licensed_path=False, bench="second"
    )
    assert unlicensed.licence is None
    assert unlicensed.gateway.policy.licensed == EVERY_CAPABILITY
    assert Capability.files_write in unlicensed.capabilities()
    # Reaches the argument rules rather than the licence: it is asked *what* to write, which is
    # a question only a desk that was going to try asks.
    ran, reason = unlicensed.run("files.write")
    assert ran is False
    assert "handle_id" in reason, reason
    assert "safe mode" not in reason, reason
    assert "licence" not in reason, reason


def test_an_expired_token_learns_nothing_about_safe_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead token is told its token is dead, and nothing about the state of the desk.

    The gate sits after the token check for this reason, and the check that fires first is the
    minter's rather than the policy's — an expired wire token never becomes a
    `CapabilityToken` at all, so `InvalidToken` is what a caller gets and 401 is what the route
    answers. Either way the message names the token.
    """
    desk = commission(
        tmp_path, monkeypatch, wire=sign_licence(licence_for(expired=True), LICENCE_SECRET)
    )
    assert desk.licence is not None and desk.licence.safe_mode is not None

    with pytest.raises(InvalidToken) as refused:
        desk.gateway.execute(
            desk.token, SkillRequest(skill="verify.start_unit"), settings.do_token_ttl_s + 10.0
        )
    assert "expired" in str(refused.value), refused.value
    assert "safe mode" not in str(refused.value), refused.value

    # The paired positive: inside the token's life, the same request is refused by safe mode.
    held, why = desk.run("verify.start_unit")
    assert held is False
    assert "safe mode" in why, why
