"""Stage 3 Task 2: sessions expire two ways, and both are tested against a clock
the test controls rather than one it waits for."""

from __future__ import annotations

import pytest

from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.session import (
    SESSION_IDLE_TIMEOUT_S,
    SESSION_TTL_S,
    AuthenticationFailed,
    SessionExpired,
    SessionStore,
)

SECRET = "correct horse battery staple"
CHEAP = 12


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            name: CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name=name,
                iterations=CHEAP,
            )
            for name, role in (("op", Role.operator), ("boss", Role.approver))
        }
    )


@pytest.fixture
def store() -> SessionStore:
    return SessionStore(credentials())


def test_login_produces_a_usable_session(store: SessionStore) -> None:
    session = store.login("op", SECRET, now_s=100.0)
    assert session.principal.role is Role.operator
    assert session.expires_at_s == 100.0 + SESSION_TTL_S
    assert store.get(session.id, now_s=200.0).id == session.id
    assert store.active_count(now_s=200.0) == 1


def test_wrong_secret_creates_no_session(store: SessionStore) -> None:
    with pytest.raises(AuthenticationFailed):
        store.login("op", "nope", now_s=0.0)
    assert store.active_count(now_s=0.0) == 0


def test_expired_session_is_refused_and_purged(store: SessionStore) -> None:
    session = store.login("op", SECRET, now_s=0.0)
    assert store.active_count(now_s=0.0) == 1
    with pytest.raises(SessionExpired):
        store.get(session.id, now_s=SESSION_TTL_S + 1.0)
    assert store.active_count(now_s=SESSION_TTL_S + 1.0) == 0
    # Purged, not merely reported expired: a second attempt finds nothing at all.
    with pytest.raises(SessionExpired):
        store.get(session.id, now_s=1.0)


def test_idle_session_expires_even_within_ttl(store: SessionStore) -> None:
    session = store.login("op", SECRET, now_s=0.0)
    idle = SESSION_IDLE_TIMEOUT_S + 60.0
    assert idle < SESSION_TTL_S, "the point of this test is expiry inside the TTL"
    with pytest.raises(SessionExpired):
        store.get(session.id, now_s=idle)


def test_activity_extends_idle_but_not_ttl(store: SessionStore) -> None:
    session = store.login("op", SECRET, now_s=0.0)
    step = SESSION_IDLE_TIMEOUT_S / 2.0
    now = 0.0
    while now + step < SESSION_TTL_S:
        now += step
        assert store.get(session.id, now_s=now).last_seen_at_s == now
    # Alive after nearly eight hours of use, and refused the moment the TTL lands.
    assert now > SESSION_TTL_S - SESSION_IDLE_TIMEOUT_S
    with pytest.raises(SessionExpired):
        store.get(session.id, now_s=SESSION_TTL_S)


def test_logout_is_immediate(store: SessionStore) -> None:
    session = store.login("op", SECRET, now_s=0.0)
    store.logout(session.id, now_s=0.5)
    with pytest.raises(SessionExpired):
        store.get(session.id, now_s=1.0)
    assert store.active_count(now_s=1.0) == 0


def test_revoke_all_kills_every_session_for_a_principal(store: SessionStore) -> None:
    first = store.login("op", SECRET, now_s=0.0)
    second = store.login("op", SECRET, now_s=1.0)
    other = store.login("boss", SECRET, now_s=2.0)
    assert store.revoke_all("op", now_s=3.0) == 2
    assert store.active_count(now_s=3.0) == 1
    for session_id in (first.id, second.id):
        with pytest.raises(SessionExpired):
            store.get(session_id, now_s=3.0)
    assert store.get(other.id, now_s=3.0).principal.id == "boss"


def test_session_ids_are_unpredictable(store: SessionStore) -> None:
    ids = {store.login("op", SECRET, now_s=float(index)).id for index in range(200)}
    assert len(ids) == 200
    assert min(len(session_id) for session_id in ids) >= 32


def test_lifetimes_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        SessionStore(credentials(), ttl_s=0.0)
    with pytest.raises(ValueError, match="positive"):
        SessionStore(credentials(), idle_timeout_s=-1.0)
