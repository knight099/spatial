"""Stage 3 Task 3: a capability token must be forgeable by nobody and widenable by
no one, including the licence holder."""

from __future__ import annotations

import hmac

import pytest
from pydantic import ValidationError

from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.session import Session, SessionStore
from core.do.tokens import (
    EVERY_CAPABILITY,
    TOKEN_TTL_S,
    Capability,
    InvalidToken,
    TokenMinter,
    capabilities_for,
)

SECRET = "correct horse battery staple"
CHEAP = 12


def session_for(role: Role) -> Session:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    credentials = HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )
    return SessionStore(credentials).login("who", SECRET, now_s=0.0)


@pytest.fixture
def minter() -> TokenMinter:
    return TokenMinter(b"sixteen bytes at least, honestly")


def test_a_minted_token_verifies_and_carries_its_capabilities(minter: TokenMinter) -> None:
    session = session_for(Role.operator)
    token, wire = minter.mint(session, capabilities_for(Role.operator, EVERY_CAPABILITY), 0.0)
    verified = minter.verify(wire, now_s=10.0)
    assert verified.capabilities == token.capabilities
    assert verified.session_id == session.id
    assert verified.principal_id == "who"
    assert verified.allows(Capability.surface_write) is True
    assert verified.allows(Capability.admin_configure) is False


def test_token_expires_after_five_minutes(minter: TokenMinter) -> None:
    assert TOKEN_TTL_S == 300.0
    _, wire = minter.mint(session_for(Role.operator), [Capability.surface_read], 0.0)
    assert minter.verify(wire, now_s=299.0).allows(Capability.surface_read) is True
    with pytest.raises(InvalidToken, match="expired"):
        minter.verify(wire, now_s=300.0)


def test_tampered_payload_is_rejected(minter: TokenMinter) -> None:
    _, wire = minter.mint(session_for(Role.operator), [Capability.surface_read], 0.0)
    payload, _, signature = wire.partition(".")
    swapped = "A" if payload[5] != "A" else "B"
    forged = f"{payload[:5]}{swapped}{payload[6:]}.{signature}"
    assert forged != wire
    with pytest.raises(InvalidToken):
        minter.verify(forged, now_s=1.0)


def test_tampered_signature_is_rejected(minter: TokenMinter) -> None:
    _, wire = minter.mint(session_for(Role.operator), [Capability.surface_read], 0.0)
    payload, _, signature = wire.partition(".")
    swapped = "A" if signature[0] != "A" else "B"
    with pytest.raises(InvalidToken, match="not signed"):
        minter.verify(f"{payload}.{swapped}{signature[1:]}", now_s=1.0)


def test_token_signed_with_another_secret_is_rejected(minter: TokenMinter) -> None:
    other = TokenMinter(b"a different sixteen-plus byte secret")
    _, wire = other.mint(session_for(Role.admin), [Capability.admin_configure], 0.0)
    with pytest.raises(InvalidToken):
        minter.verify(wire, now_s=1.0)
    # And the same wire is fine for the minter that made it, so the test is about
    # the secret and not about a malformed token.
    assert other.verify(wire, now_s=1.0).allows(Capability.admin_configure) is True


def test_a_malformed_wire_string_is_rejected(minter: TokenMinter) -> None:
    for wire in ("", ".", "no-dot-at-all", ".signature-only", "payload-only."):
        with pytest.raises(InvalidToken):
            minter.verify(wire, now_s=0.0)


def test_role_grant_is_intersected_with_licence() -> None:
    """Spec §11: an admin whose licence lacks a capability does not have it."""
    licence = EVERY_CAPABILITY - {Capability.process_launch}
    granted = capabilities_for(Role.admin, licence)
    assert Capability.process_launch not in granted
    assert Capability.admin_configure in granted
    assert capabilities_for(Role.admin, EVERY_CAPABILITY) == EVERY_CAPABILITY


def test_a_licence_can_never_widen_a_role() -> None:
    generous = EVERY_CAPABILITY
    assert Capability.admin_configure not in capabilities_for(Role.operator, generous)
    assert capabilities_for(Role.operator, generous) < capabilities_for(Role.admin, generous)


def test_operator_cannot_approve() -> None:
    operator = capabilities_for(Role.operator, EVERY_CAPABILITY)
    approver = capabilities_for(Role.approver, EVERY_CAPABILITY)
    assert Capability.sop_approve not in operator
    assert Capability.sop_approve in approver
    assert Capability.files_delete not in operator


def test_a_service_is_the_least_privileged_role() -> None:
    service = capabilities_for(Role.service, EVERY_CAPABILITY)
    assert Capability.surface_write not in service
    assert Capability.files_write not in service
    assert service < capabilities_for(Role.operator, EVERY_CAPABILITY)


def test_capabilities_cannot_be_added_after_minting(minter: TokenMinter) -> None:
    token, _ = minter.mint(session_for(Role.operator), [Capability.surface_read], 0.0)
    with pytest.raises(ValidationError):
        token.capabilities = frozenset({Capability.admin_configure})  # type: ignore[misc]  # frozen
    with pytest.raises(AttributeError):
        token.capabilities.add(Capability.admin_configure)  # type: ignore[attr-defined]  # frozenset
    assert token.capabilities == frozenset({Capability.surface_read})


def test_signature_comparison_is_constant_time(
    minter: TokenMinter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`==` on a digest leaks the number of correct leading bytes, which is enough
    to forge a signature one byte at a time. Assert the safe comparison is used."""
    calls: list[int] = []
    real = hmac.compare_digest

    def counting(left: bytes, right: bytes) -> bool:
        calls.append(1)
        return real(left, right)

    # Minted before the patch: logging in also compares a digest, and counting that
    # one would make this test pass whatever `verify` does.
    _, wire = minter.mint(session_for(Role.operator), [Capability.surface_read], 0.0)
    monkeypatch.setattr(hmac, "compare_digest", counting)
    minter.verify(wire, now_s=1.0)
    assert len(calls) == 1


def test_nonce_differs_between_two_mints_for_the_same_session(minter: TokenMinter) -> None:
    session = session_for(Role.operator)
    first, first_wire = minter.mint(session, [Capability.surface_read], 0.0)
    second, second_wire = minter.mint(session, [Capability.surface_read], 0.0)
    assert first.nonce != second.nonce
    assert first_wire != second_wire
    assert len(first.nonce) >= 12


def test_an_unmapped_role_has_no_grant() -> None:
    with pytest.raises(ValueError, match="no capability grant"):
        capabilities_for("superuser", EVERY_CAPABILITY)  # type: ignore[arg-type]  # unmapped role


def test_a_short_secret_is_refused() -> None:
    with pytest.raises(ValueError, match="16 bytes"):
        TokenMinter(b"tooshort")
    with pytest.raises(ValueError, match="positive"):
        TokenMinter(b"sixteen bytes at least, honestly", ttl_s=0.0)
