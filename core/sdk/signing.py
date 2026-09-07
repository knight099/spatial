"""Ed25519 over a bundle's bytes: the one adapter behind `core.sdk.bundle`'s two Protocols.

Separate from `bundle.py`, and importing `cryptography` **inside** the functions that need it, for
two reasons that happen to agree:

- It is the `sdk` extra, not a default dependency. A station that never installs a third-party app
  should not carry a signature library, and the whole of `bundle.py` — packing, the size limits, the
  traversal rules, tamper detection through a stand-in signer — is exercised by the suite on a
  machine that never installed this one. Absent, the adapter raises `SigningUnavailable` naming the
  extra rather than returning `False`: "we cannot check signatures" is not "this signature is wrong".
- A deferred import is a fail-closed seam the edition scanner lists, rather than an import-time
  failure. `core.sdk` is excluded from the industrial artefact entirely, so this is belt and braces.

Keys are held as raw bytes rather than as library objects, so nothing in this module's annotations
names a type from a package that may not be installed. Both classes hide their key from `repr`: a
private key in a traceback is the same accident as a token in a log line, and the public half is
hidden too so that neither is ever the one nobody thought about.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.sdk.bundle import SDK_EXTRA, SigningUnavailable

#: An Ed25519 key is 32 bytes, and a signature is 64. Checked here so a truncated key is a readable
#: refusal rather than a library exception from three frames down.
KEY_BYTES = 32
SIGNATURE_BYTES = 64


def _require_library() -> None:
    """Raise `SigningUnavailable` naming the extra, or return and let the real imports run.

    Called *before* the imports in every function below rather than wrapping each of them: one
    sentence about one missing package, in one place, however many symbols the caller needs.
    """
    try:
        import cryptography.hazmat.primitives.asymmetric.ed25519  # noqa: F401
    except ImportError as error:
        raise SigningUnavailable(
            f"signing an app bundle needs the {SDK_EXTRA!r} extra: pip install -e '.[{SDK_EXTRA}]'"
        ) from error


def generate_signing_key() -> tuple[bytes, bytes]:
    """A fresh (private, public) pair as raw bytes. For a vendor's key ceremony and for tests."""
    _require_library()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    )

    private = Ed25519PrivateKey.generate()
    return (
        private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()),
        private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
    )


def public_key_for(private_key: bytes) -> bytes:
    """The public half of a raw private key, so a signer and a verifier cannot disagree."""
    _require_library()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    _check_length(private_key, KEY_BYTES, "a private key")
    return (
        Ed25519PrivateKey.from_private_bytes(private_key)
        .public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
    )


def _check_length(value: bytes, expected: int, what: str) -> None:
    if len(value) != expected:
        raise ValueError(f"{what} is {expected} bytes and this one is {len(value)}")


@dataclass(frozen=True)
class Ed25519Signer:
    """Signs a bundle's bytes. Satisfies `core.sdk.bundle.BundleSigner` structurally."""

    private_key: bytes

    def __repr__(self) -> str:
        return "Ed25519Signer(private_key=<hidden>)"

    def sign(self, payload: bytes) -> bytes:
        _require_library()
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        _check_length(self.private_key, KEY_BYTES, "a private key")
        return Ed25519PrivateKey.from_private_bytes(self.private_key).sign(payload)


@dataclass(frozen=True)
class Ed25519Verifier:
    """Checks a signature. Satisfies `core.sdk.bundle.BundleVerifier` structurally.

    Returns `False` for a wrong signature rather than raising, because that is the question
    `verify_bundle` asks; a *missing library* still raises, and a wrong-length key still raises,
    because neither of those is an answer about this signature.
    """

    public_key: bytes

    def __repr__(self) -> str:
        return "Ed25519Verifier(public_key=<hidden>)"

    def verify(self, payload: bytes, signature: bytes) -> bool:
        _require_library()
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        _check_length(self.public_key, KEY_BYTES, "a public key")
        if len(signature) != SIGNATURE_BYTES:
            return False
        try:
            Ed25519PublicKey.from_public_bytes(self.public_key).verify(signature, payload)
        except InvalidSignature:
            return False
        return True


__all__ = [
    "KEY_BYTES",
    "SIGNATURE_BYTES",
    "Ed25519Signer",
    "Ed25519Verifier",
    "generate_signing_key",
    "public_key_for",
]
