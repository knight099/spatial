"""Loading principals from disk, and a small writer for creating them.

The file holds salts and pbkdf2 hashes, never secrets. An absent file is not an
error: it means this desk has no operators yet, so nobody can sign in. That is a
better default than a seeded account, which is a shared password with extra steps.

Write one with:

    python3 -m core.do.credentials configs/do-credentials.json ada approver
"""

from __future__ import annotations

import getpass
import json
import sys
from pathlib import Path

from core.do.identity import (
    PBKDF2_ITERATIONS,
    CredentialRecord,
    HashedCredentialStore,
    Role,
    hash_secret,
)


class MalformedCredentials(ValueError):
    """The credentials file exists but cannot be read as principals."""


def load_credentials(path: Path) -> HashedCredentialStore:
    if not path.exists():
        return HashedCredentialStore({})
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise MalformedCredentials(f"{path} is not readable JSON") from error
    if not isinstance(raw, dict):
        raise MalformedCredentials(f"{path} must hold an object of principal id to record")
    records: dict[str, CredentialRecord] = {}
    for principal_id, fields in raw.items():
        if not isinstance(fields, dict):
            raise MalformedCredentials(f"{principal_id} is not an object")
        try:
            records[str(principal_id)] = CredentialRecord.model_validate(fields)
        except ValueError as error:
            raise MalformedCredentials(f"{principal_id} is not a credential record") from error
    return HashedCredentialStore(records)


def write_credential(
    path: Path,
    principal_id: str,
    secret: str,
    role: Role,
    *,
    display_name: str | None = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> CredentialRecord:
    """Add or replace one principal. Reads the existing file so nothing is lost."""
    existing: dict[str, object] = {}
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise MalformedCredentials(f"{path} must hold an object")
        existing = loaded
    salt_hex, hash_hex = hash_secret(secret, iterations=iterations)
    record = CredentialRecord(
        salt_hex=salt_hex,
        hash_hex=hash_hex,
        role=role,
        display_name=display_name or principal_id,
        iterations=iterations,
    )
    existing[principal_id] = record.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def _main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python3 -m core.do.credentials <path> <principal-id> <role>")
        return 2
    path, principal_id, role_name = argv
    try:
        role = Role(role_name)
    except ValueError:
        print(f"role must be one of {', '.join(item.value for item in Role)}")
        return 2
    secret = getpass.getpass(f"secret for {principal_id}: ")
    if len(secret) < 12:
        print("that secret is too short; use at least 12 characters")
        return 2
    write_credential(Path(path), principal_id, secret, role)
    print(f"wrote {principal_id} as {role.value} to {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover — a hand-run writer
    sys.exit(_main(sys.argv[1:]))
