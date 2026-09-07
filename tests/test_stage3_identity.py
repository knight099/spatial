"""Stage 3 Task 1: principals, roles, and credential verification.

Every test here is about a way identity fails quietly: a timing difference that
enumerates principals, a role that widens after verification, a secret that ends
up in a log line.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.do import identity
from core.do.identity import (
    PBKDF2_ITERATIONS,
    CredentialRecord,
    HashedCredentialStore,
    Role,
    hash_secret,
)

SECRET = "correct horse battery staple"
CHEAP = 12  # Enough to prove the algorithm ran; not enough to slow the suite.


def record(secret: str, role: Role, *, active: bool = True) -> CredentialRecord:
    salt_hex, hash_hex = hash_secret(secret, iterations=CHEAP)
    return CredentialRecord(
        salt_hex=salt_hex,
        hash_hex=hash_hex,
        role=role,
        display_name="Vaibhaw",
        active=active,
        iterations=CHEAP,
    )


@pytest.fixture
def store() -> HashedCredentialStore:
    return HashedCredentialStore(
        {
            "op": record(SECRET, Role.operator),
            "boss": record(SECRET, Role.approver),
            "retired": record(SECRET, Role.admin, active=False),
        }
    )


def test_a_correct_secret_round_trips_to_a_principal(store: HashedCredentialStore) -> None:
    principal = store.verify("op", SECRET)
    assert principal is not None
    assert principal.id == "op"
    assert principal.role is Role.operator
    assert store.verify("op", SECRET + "!") is None


def test_unknown_principal_still_performs_a_hash(
    store: HashedCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short-circuit here would let an attacker enumerate principal ids by
    stopwatch, so the unknown path must do the same work as a wrong secret."""
    calls: list[int] = []
    real = identity._derive

    def counting(secret: str, salt: bytes, iterations: int) -> str:
        calls.append(iterations)
        return real(secret, salt, iterations)

    monkeypatch.setattr(identity, "_derive", counting)
    assert store.verify("nobody-at-all", SECRET) is None
    assert len(calls) == 1
    wrong_secret_cost = list(calls)
    calls.clear()
    assert store.verify("op", "wrong") is None
    assert len(calls) == 1
    # And the same work: an unknown principal hashes at the same iteration count.
    assert calls == wrong_secret_cost


def test_service_role_is_not_privileged() -> None:
    assert Role.service.rank == Role.operator.rank
    assert Role.service.at_least(Role.approver) is False
    assert Role.admin.at_least(Role.approver) is True
    assert Role.approver.at_least(Role.admin) is False
    assert Role.operator.at_least(Role.operator) is True


def test_inactive_principal_is_refused(store: HashedCredentialStore) -> None:
    assert store.verify("retired", SECRET) is None


def test_principal_is_immutable(store: HashedCredentialStore) -> None:
    principal = store.verify("op", SECRET)
    assert principal is not None
    with pytest.raises(ValidationError):
        principal.role = Role.admin  # type: ignore[misc]  # asserting the frozen model bites
    assert principal.role is Role.operator


def test_repr_contains_no_secret(store: HashedCredentialStore) -> None:
    principal = store.verify("boss", SECRET)
    assert principal is not None
    assert SECRET not in repr(store)
    assert SECRET not in repr(principal)
    assert SECRET not in repr(store._records)
    assert repr(store) == "HashedCredentialStore(records=3)"


def test_the_same_secret_hashes_differently_every_time() -> None:
    first_salt, first_hash = hash_secret(SECRET, iterations=CHEAP)
    second_salt, second_hash = hash_secret(SECRET, iterations=CHEAP)
    assert first_salt != second_salt
    assert first_hash != second_hash
    assert len(first_salt) == 32
    assert len(first_hash) == 64


def test_an_empty_secret_cannot_be_hashed() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        hash_secret("")


def test_the_default_iteration_count_is_strong() -> None:
    """`CHEAP` exists for the suite's sake; production must not inherit it."""
    assert PBKDF2_ITERATIONS >= 240_000
    assert CredentialRecord(
        salt_hex="00", hash_hex="00", role=Role.operator, display_name="x"
    ).iterations == PBKDF2_ITERATIONS


def test_principal_is_never_returned_for_an_empty_store() -> None:
    empty = HashedCredentialStore({})
    assert empty.principal_ids() == ()
    assert empty.verify("op", SECRET) is None
