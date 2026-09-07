"""Stage 6A Task 3: a licence narrows, and a lapsed one degrades rather than stops.

The two things this file is written to catch:

- **A licence that widens.** Every grant test asserts both directions — that the licensed
  capability is present *and* that the unlicensed one the licence tried to add is not — because
  an implementation that returned the union would satisfy the first half alone.
- **A safe mode that is merely a flag.** Entering safe mode has to change two answers, and the
  interesting one is the pair `verify.start_unit` / `verify.seal`: they require the same
  capability at the same tier, so a test that only checked capabilities would pass against an
  implementation that let a station begin a new unit with an expired licence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.identity import Role
from core.do.tokens import EVERY_CAPABILITY, Capability, capabilities_for
from core.editions import (
    CAPABILITY_MODULES,
    READ_ONLY_CAPABILITIES,
    Edition,
    Licence,
    LicenceExpired,
    LicenceInvalid,
    LicenceState,
    LicenceWrongStation,
    SafeMode,
    capabilities_in_edition,
    effective_capabilities,
    load_licence,
    sign_licence,
)
from core.verify.skills import SEAL_SKILL, START_SKILL

SECRET = b"a-vendor-signing-secret-32-bytes!"
OTHER_SECRET = b"a-different-vendor-secret-32-byte"
STATION = "bench-7"
NOW = 1_700_000_000.0
HOUR = 3600.0


def licence_for(
    capabilities: frozenset[Capability],
    *,
    edition: Edition = Edition.industrial,
    stations: frozenset[str] = frozenset({STATION}),
    expires_at_s: float = NOW + HOUR,
) -> Licence:
    return Licence(
        id="lic-1",
        customer="Acme Manufacturing",
        edition=edition,
        capabilities=capabilities,
        station_ids=stations,
        issued_at_s=NOW - HOUR,
        expires_at_s=expires_at_s,
    )


def test_every_capability_says_which_module_implements_it() -> None:
    """A capability with no module would be available on every edition by omission."""
    assert set(CAPABILITY_MODULES) == set(EVERY_CAPABILITY)
    assert len(CAPABILITY_MODULES) == 19, sorted(CAPABILITY_MODULES)
    # The one that differs between editions, and the paired positive so the predicate is
    # discriminating rather than answering the same thing for everything.
    industrial = capabilities_in_edition(Edition.industrial)
    developer = capabilities_in_edition(Edition.developer)
    assert Capability.process_launch not in industrial
    assert Capability.process_launch in developer
    # The shell goes the same way: `core.shell.skills` is excluded from the industrial build, so
    # the two capabilities it implements cannot be granted there by any licence or role.
    assert Capability.shell_layout not in industrial
    assert Capability.shell_setup not in industrial
    # And cast panes, whose skills module is excluded beside `core.cast` itself, and host
    # typing, whose module is the one part of `core/input/` a factory build does not contain.
    assert Capability.cast_panes not in industrial
    assert Capability.input_inject not in industrial
    assert developer - industrial == {
        Capability.process_launch,
        Capability.shell_layout,
        Capability.shell_setup,
        Capability.cast_panes,
        Capability.input_inject,
        # Stage 10: both map into `core.computer`, which this edition excludes whole.
        Capability.screen_read,
        Capability.computer_control,
    }
    assert Capability.files_write in industrial


def test_licence_can_only_narrow_never_widen() -> None:
    """The role still binds. A licence is not a promotion."""
    generous = licence_for(EVERY_CAPABILITY, edition=Edition.developer)
    operator = effective_capabilities(generous, Edition.developer, Role.operator)
    assert Capability.admin_configure not in operator
    assert Capability.sop_approve not in operator
    # Both directions: what the operator's role does grant is still there, so the narrowing is
    # an intersection and not an empty set.
    assert Capability.sop_advance in operator
    assert operator == capabilities_for(Role.operator, EVERY_CAPABILITY)

    # And narrowing works the other way round too: a licence smaller than the role.
    thin = licence_for(frozenset({Capability.surface_read}), edition=Edition.developer)
    assert effective_capabilities(thin, Edition.developer, Role.operator) == {
        Capability.surface_read
    }
    assert effective_capabilities(thin, Edition.developer, Role.admin) == {
        Capability.surface_read
    }


def test_licence_cannot_enable_a_capability_absent_from_the_edition() -> None:
    """Spec §11.1: the code is not in the artefact, so no licence can sell it."""
    sold_everything = licence_for(EVERY_CAPABILITY)
    admin = effective_capabilities(sold_everything, Edition.industrial, Role.admin)
    assert Capability.process_launch not in admin
    assert CAPABILITY_MODULES[Capability.process_launch] == "core.do.brokers.process"
    # The paired positive, over the same licence and the same role: everything else it sold on
    # an edition that ships it is granted, so the exclusion is one capability and not a refusal.
    assert admin == EVERY_CAPABILITY - {
        Capability.process_launch,
        Capability.shell_layout,
        Capability.shell_setup,
        Capability.cast_panes,
        Capability.input_inject,
        # Stage 10: `core.computer` is excluded from this edition as a whole package, so a licence
        # that sold reading *and* driving a screen grants neither on a factory build.
        Capability.screen_read,
        Capability.computer_control,
    }
    # The same everything, sold on the edition that ships the process broker: nothing is
    # withheld there, so the exclusion above is the edition and not the intersection.
    on_developer = licence_for(EVERY_CAPABILITY, edition=Edition.developer)
    assert effective_capabilities(on_developer, Edition.developer, Role.admin) == (
        EVERY_CAPABILITY
    )


def test_no_licence_grants_only_read_capabilities() -> None:
    """An unlicensed desk can be looked at and cannot be changed."""
    for role in (Role.operator, Role.approver, Role.admin):
        granted = effective_capabilities(None, Edition.industrial, role)
        assert granted <= READ_ONLY_CAPABILITIES, (role, sorted(granted))
        assert Capability.surface_write not in granted, role
        assert Capability.verify_record not in granted, role
    # Paired positive: reading is still possible, so "no licence" is read-only rather than dead.
    assert Capability.surface_read in effective_capabilities(None, Edition.industrial, Role.admin)
    # A service role grants no file reads at all, so its intersection is smaller again — which
    # is what makes this an intersection rather than a constant.
    assert effective_capabilities(None, Edition.industrial, Role.service) == {
        Capability.surface_read,
        Capability.files_list,
    }


def test_a_licence_for_another_edition_is_read_only() -> None:
    """Nothing has established what this desk was sold, so nothing is assumed upwards."""
    workshop = licence_for(EVERY_CAPABILITY, edition=Edition.workshop)
    granted = effective_capabilities(workshop, Edition.industrial, Role.admin)
    assert granted <= READ_ONLY_CAPABILITIES, sorted(granted)
    assert effective_capabilities(workshop, Edition.workshop, Role.admin) > granted


def test_a_signed_licence_round_trips(tmp_path: Path) -> None:
    """The positive half of every rejection below: this wire format does work."""
    original = licence_for(frozenset({Capability.surface_read, Capability.verify_record}))
    wire = sign_licence(original, SECRET)
    assert wire.count(".") == 1
    assert len(wire) > 100, len(wire)
    loaded = load_licence(wire, SECRET, NOW, station_id=STATION)
    assert loaded == original
    assert loaded.customer == "Acme Manufacturing"
    assert loaded.capabilities == {Capability.surface_read, Capability.verify_record}


def test_tampered_licence_is_rejected() -> None:
    """A payload edited by one character is not signed by this vendor."""
    wire = sign_licence(licence_for(frozenset({Capability.surface_read})), SECRET)
    payload, _, signature = wire.partition(".")
    for broken in (
        f"{payload[:-2]}Ax.{signature}",
        f"{payload}.{signature[:-2]}Ax",
        payload,
        f".{signature}",
        "",
    ):
        with pytest.raises(LicenceInvalid):
            load_licence(broken, SECRET, NOW, station_id=STATION)
    # A different vendor's secret over an untouched payload, and the same payload under the
    # right one — so the rejection is the signature and not the parse.
    with pytest.raises(LicenceInvalid):
        load_licence(wire, OTHER_SECRET, NOW, station_id=STATION)
    assert load_licence(wire, SECRET, NOW, station_id=STATION).id == "lic-1"


def test_licence_bound_to_another_station_is_rejected() -> None:
    """A licence copied to a second bench is a second bench nobody sold."""
    wire = sign_licence(
        licence_for(frozenset({Capability.surface_read}), stations=frozenset({"bench-7"})), SECRET
    )
    with pytest.raises(LicenceWrongStation):
        load_licence(wire, SECRET, NOW, station_id="bench-8")
    assert load_licence(wire, SECRET, NOW, station_id="bench-7").covers_station("bench-7")
    # And a licence naming no station is not a site licence; it is refused at construction.
    with pytest.raises(ValueError, match="names no station"):
        licence_for(frozenset({Capability.surface_read}), stations=frozenset())


def test_an_expired_licence_is_rejected_by_the_clock_and_not_by_the_signature() -> None:
    """The two failures are distinct exceptions, because the remedies are different."""
    wire = sign_licence(
        licence_for(frozenset({Capability.verify_record}), expires_at_s=NOW + 10.0), SECRET
    )
    assert load_licence(wire, SECRET, NOW + 9.0, station_id=STATION).id == "lic-1"
    with pytest.raises(LicenceExpired):
        load_licence(wire, SECRET, NOW + 10.0, station_id=STATION)
    with pytest.raises(LicenceExpired):
        load_licence(wire, SECRET, NOW + 10_000.0, station_id=STATION)
    # A licence that was never valid is refused at construction rather than at load.
    with pytest.raises(ValueError, match="never valid"):
        licence_for(frozenset({Capability.verify_record}), expires_at_s=NOW - HOUR)


def test_expired_licence_enters_safe_mode_not_shutdown(tmp_path: Path) -> None:
    """A station that stops mid-shift is worse than one that goes read-only."""
    state = LicenceState(
        AuditLog(tmp_path / "audit.jsonl"), station_id=STATION, edition=Edition.industrial
    )
    wire = sign_licence(
        licence_for(frozenset({Capability.verify_record, Capability.surface_write})), SECRET
    )
    assert state.load(wire, SECRET, NOW) is not None
    assert state.safe_mode is None
    assert Capability.surface_write in state.capabilities(Role.operator)

    # An hour and a second later the same licence has lapsed. Nothing raises, nothing exits.
    assert state.load(wire, SECRET, NOW + HOUR + 1.0) is None
    assert state.licence is None
    safe = state.safe_mode
    assert isinstance(safe, SafeMode)
    assert safe.read_only is True
    assert "expired" in safe.reason
    assert Capability.surface_write not in state.capabilities(Role.operator)


def test_safe_mode_still_permits_sealing_and_export(tmp_path: Path) -> None:
    """The unit on the bench is half-built; refusing to record it improves nothing."""
    state = LicenceState(
        AuditLog(tmp_path / "audit.jsonl"), station_id=STATION, edition=Edition.industrial
    )
    state.revoke("the licence lapsed mid-shift", NOW)
    assert state.permits(SEAL_SKILL) is True
    # Sealing needs the capability as well as the permission, and safe mode keeps it.
    assert Capability.verify_record in state.capabilities(Role.operator)
    # Export is a read: `GET /api/verify/record/{serial}` needs no skill, and the read
    # capabilities survive.
    assert Capability.files_read in state.capabilities(Role.operator)
    assert Capability.surface_read in state.capabilities(Role.operator)


def test_safe_mode_refuses_new_units(tmp_path: Path) -> None:
    """The pair no capability set can tell apart, so the skill name has to."""
    state = LicenceState(
        AuditLog(tmp_path / "audit.jsonl"), station_id=STATION, edition=Edition.industrial
    )
    state.revoke("the licence lapsed mid-shift", NOW)
    assert state.permits(START_SKILL) is False
    assert state.permits(SEAL_SKILL) is True
    assert state.permits("surface.show_panel") is False
    # Both skills require the identical capability at the identical tier, which is exactly why
    # the refusal cannot come from `capabilities`.
    assert Capability.verify_record in state.capabilities(Role.operator)

    # And out of safe mode both are permitted, so `permits` is a state and not a constant.
    wire = sign_licence(licence_for(frozenset({Capability.verify_record})), SECRET)
    assert state.load(wire, SECRET, NOW) is not None
    assert state.permits(START_SKILL) is True
    assert state.permits(SEAL_SKILL) is True


def test_the_sealing_skill_constant_is_the_registered_one() -> None:
    """`licence.py` writes the name as a literal to avoid importing the whole verifier."""
    from core.editions.licence import SAFE_MODE_SKILLS, SEALING_SKILL

    assert SEALING_SKILL == SEAL_SKILL
    assert SAFE_MODE_SKILLS == {SEAL_SKILL}
    assert START_SKILL not in SAFE_MODE_SKILLS


def test_licence_state_is_audited_on_every_transition(tmp_path: Path) -> None:
    """Into safe mode and out of it. One direction cannot answer the auditor's question."""
    audit = AuditLog(tmp_path / "audit.jsonl")
    state = LicenceState(audit, station_id=STATION, edition=Edition.industrial)
    wire = sign_licence(licence_for(frozenset({Capability.verify_record})), SECRET)

    assert state.load(wire, SECRET, NOW) is not None  # out of the initial safe mode
    state.revoke("renewal window", NOW + 60.0)  # into safe mode
    assert state.load(wire, SECRET, NOW + 120.0) is not None  # out again

    events = [entry["event"] for entry in audit.read_all()]
    assert events == [
        "licence.safe_mode_left",
        "licence.adopted",
        "licence.safe_mode_entered",
        "licence.safe_mode_left",
        "licence.adopted",
    ], events
    entries = audit.read_all()
    assert entries[0]["reason"] == "no licence has been loaded"
    assert entries[2]["reason"] == "renewal window"
    assert entries[1]["licence"] == "lic-1"
    assert entries[1]["at_s"] == NOW
    assert entries[3]["at_s"] == NOW + 120.0
    assert {str(entry["station_id"]) for entry in entries} == {STATION}
    assert {str(entry["edition"]) for entry in entries} == {"industrial"}


def test_a_repeated_safe_mode_reason_is_not_a_second_transition(tmp_path: Path) -> None:
    """Otherwise a perception loop would write the same line every cycle and bury the rest."""
    audit = AuditLog(tmp_path / "audit.jsonl")
    state = LicenceState(audit, station_id=STATION, edition=Edition.industrial)
    for tick in range(5):
        state.revoke("the licence lapsed mid-shift", NOW + tick)
    events = [entry["event"] for entry in audit.read_all()]
    assert events == ["licence.safe_mode_entered"], events
    # A different reason is a transition, so the suppression is on the reason and not on the
    # second call.
    state.revoke("an administrator revoked it", NOW + 10.0)
    assert len(audit.read_all()) == 2
