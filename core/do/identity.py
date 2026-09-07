"""Who is asking. Principals, roles, and credential verification.

Three properties are worth more here than any amount of structure:

* verification takes the same time whether the principal is unknown, inactive, or
  simply gave the wrong secret — otherwise the timing itself enumerates the
  principal list;
* a `Principal` is frozen, so nothing downstream of verification can promote a
  role it was handed;
* no plaintext secret is ever stored on a model, kept on the store, or reachable
  through a `repr`.

Iteration count is a constructor argument rather than a constant because the
default (240 000) costs tens of milliseconds per call by design, and a test that
logs in two hundred times to prove session ids are unpredictable would otherwise
spend fifteen seconds doing it. `test_the_default_iteration_count_is_strong`
guards the default; tests that need volume lower it explicitly.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

PBKDF2_ITERATIONS = 240_000
_SALT_BYTES = 16
# Hashed once at import so an unknown principal follows the same code path as a
# known one. The secret is a constant nobody can log in with: it is compared
# against, never accepted, because `_UNKNOWN` has no principal to return.
_DUMMY_SALT = bytes(range(_SALT_BYTES))


class Role(StrEnum):
    """What a principal is allowed to be asked to do.

    `service` deliberately ranks with `operator`: a background service acting on
    its own initiative is the least trustworthy caller in the system, not the
    most. Anything that needs approval needs a person.
    """

    operator = "operator"
    approver = "approver"
    admin = "admin"
    service = "service"

    @property
    def rank(self) -> int:
        return _RANKS[self]

    def at_least(self, other: Role) -> bool:
        return self.rank >= other.rank


_RANKS: Mapping[Role, int] = {
    Role.operator: 0,
    Role.service: 0,
    Role.approver: 1,
    Role.admin: 2,
}


class Principal(BaseModel):
    """A verified identity. Frozen: a role cannot be widened after verification."""

    model_config = ConfigDict(frozen=True)

    id: str
    display_name: str
    role: Role
    active: bool = True


class CredentialRecord(BaseModel):
    """One stored credential. Holds a derived hash and never the secret.

    The plan described this as a bare `tuple[str, str, Role]`; a record is used
    instead because `Principal` also needs a display name and an active flag, and
    a four-element tuple at three call sites is a bug waiting for an index.
    """

    model_config = ConfigDict(frozen=True)

    salt_hex: str
    hash_hex: str
    role: Role
    display_name: str
    active: bool = True
    iterations: int = PBKDF2_ITERATIONS


@runtime_checkable
class CredentialStore(Protocol):
    """The only question the session layer asks about identity."""

    def verify(self, principal_id: str, secret: str) -> Principal | None: ...


def _derive(secret: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, iterations).hex()


def hash_secret(
    secret: str, *, salt: bytes | None = None, iterations: int = PBKDF2_ITERATIONS
) -> tuple[str, str]:
    """Derive `(salt_hex, hash_hex)` for a secret. The only way records are made."""
    if not secret:
        raise ValueError("A credential secret cannot be empty")
    chosen = secrets.token_bytes(_SALT_BYTES) if salt is None else salt
    return chosen.hex(), _derive(secret, chosen, iterations)


class HashedCredentialStore:
    """Verifies secrets against pbkdf2-sha256 records, in constant time."""

    def __init__(self, records: Mapping[str, CredentialRecord]) -> None:
        self._records = dict(records)
        # The unknown-principal path hashes as hard as the hardest real record, so
        # it costs the same as a genuine rejection in whatever configuration this
        # store is actually running — including a test's deliberately cheap one.
        self._dummy_iterations = max(
            (record.iterations for record in self._records.values()), default=PBKDF2_ITERATIONS
        )

    def principal_ids(self) -> tuple[str, ...]:
        return tuple(self._records)

    def verify(self, principal_id: str, secret: str) -> Principal | None:
        record = self._records.get(principal_id)
        if record is None:
            # Same work, same shape, no early return: an unknown principal must
            # not be faster to reject than a wrong secret.
            _derive(secret, _DUMMY_SALT, self._dummy_iterations)
            return None
        candidate = _derive(secret, bytes.fromhex(record.salt_hex), record.iterations)
        if not hmac.compare_digest(candidate, record.hash_hex):
            return None
        if not record.active:
            # Checked after the comparison so a disabled principal is not
            # distinguishable from a wrong secret by timing either.
            return None
        return Principal(
            id=principal_id,
            display_name=record.display_name,
            role=record.role,
            active=True,
        )

    def __repr__(self) -> str:
        # Deliberately says how many records there are and nothing about them.
        return f"HashedCredentialStore(records={len(self._records)})"
