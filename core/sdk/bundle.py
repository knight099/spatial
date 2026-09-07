"""An app as bytes: how it is packed, hashed, signed, and every reason it is refused.

A bundle is a zip holding `spatial.json` and the app's own files. Nothing here executes anything
and nothing here writes to disk — `unpack` returns bytes in memory, so a bundle that fails its
signature has never been extracted anywhere. That ordering is the point of the module:
`verify_bundle` checks the signature over the container's exact bytes **before** it looks inside.

Four defences, each of them a bug somebody else has already shipped:

**Member names are validated, never joined.** An absolute name, a `..` segment anywhere in the
path, a Windows drive letter, a backslash and a NUL are all refused. Archive traversal is the
oldest bug in package managers and this module does not get to reinvent it — which is why nothing
here calls `extractall`, or `Path.joinpath` on a name that came out of an archive at all.

**A symlink member is refused rather than followed.** A link is how a traversal survives a name
check: the name is innocent and the target is not.

**The declared sizes are read before any bytes are.** A zip's central directory says how large each
member expands to, so a decompression bomb is refused by arithmetic. The read is *also* bounded,
because a central directory that lies is the next thing an attacker tries.

**The digest is length-prefixed.** `{"a": b"xy", "b": b""}` and `{"a": b"x", "b": b"y"}` hold
different files and must hash differently; a plain concatenation gives them the same digest.

Signing is a Protocol here and an adapter in `core.sdk.signing`, for the reason `core.verify.scan`
keeps its scanner out of `core/`: Ed25519 needs `cryptography`, which is the `sdk` extra, and the
whole of this module's behaviour — packing, limits, traversal, tamper detection — has to be testable
on a machine that never installed it. What a `BundleVerifier` is not allowed to be is optional: an
unsigned bundle has no route through `verify_bundle` at all.
"""

from __future__ import annotations

import hashlib
import io
import stat
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from core.sdk.manifest import AppManifest, load_manifest

#: The one file every bundle has to contain.
BUNDLE_MANIFEST_NAME = "spatial.json"

#: The container's own size, and the size everything inside it expands to. Both are checked, and
#: the same number bounds both: an app that needs more than this is not a panel on a desk.
MAX_BUNDLE_BYTES = 16 * 1024 * 1024

#: How many members a bundle may hold.
MAX_BUNDLE_FILES = 512

#: The extra that provides Ed25519. Named here so a refusal can say what to install.
SDK_EXTRA = "sdk"

#: A fixed timestamp for every member, so packing the same directory twice gives the same bytes and
#: therefore the same signature. A zip that embedded the clock could not be reproduced by anyone.
_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)


class BundleRejected(ValueError):
    """A bundle was refused. The message names the rule and the offending member."""


class SignatureInvalid(BundleRejected):
    """The signature does not belong to these bytes, or to this key."""


class BundleTooLarge(BundleRejected):
    """The container, or what it expands to, is over the limit."""


class UnsafeMember(BundleRejected):
    """A member's name or type could escape the directory it is unpacked into."""


class SigningUnavailable(RuntimeError):
    """Signing was asked for and the library that does it is not installed.

    A `RuntimeError`, deliberately not a `BundleRejected`: "this signature is wrong" and "we cannot
    check signatures" are different answers, and collapsing them would let an uninstalled extra
    read as a bundle that failed verification.
    """


class BundleSigner(Protocol):
    """Something that can sign a bundle's bytes. The adapter is `core.sdk.signing`."""

    def sign(self, payload: bytes) -> bytes: ...


class BundleVerifier(Protocol):
    """Something that can check a signature over a bundle's bytes."""

    def verify(self, payload: bytes, signature: bytes) -> bool: ...


@dataclass(frozen=True)
class Bundle:
    """An unpacked bundle, in memory: its manifest, its digest, and its files' bytes."""

    manifest: AppManifest
    content_hash: str
    files: Mapping[str, bytes]

    def file(self, name: str) -> bytes:
        """One member's bytes, or `KeyError`. There is no path here, by construction."""
        return self.files[name]


def bundle_digest(files: Mapping[str, bytes]) -> str:
    """SHA-256 over a canonical, length-prefixed encoding of every member.

    Order-independent because the names are sorted, and content-sensitive because each member
    contributes its name, its length and its bytes. The length is what stops a byte moving from
    one file to the next without changing the digest.
    """
    hasher = hashlib.sha256()
    for name in sorted(files):
        payload = files[name]
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(payload)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(payload)
    return hasher.hexdigest()


def _check_member_name(name: str) -> None:
    """Refuse a name before it is ever used to reach the filesystem."""
    if not name:
        raise UnsafeMember("a bundle member with an empty name")
    if "\0" in name:
        raise UnsafeMember(f"{name!r} contains a NUL byte")
    if name.startswith(("/", "\\")):
        raise UnsafeMember(f"{name!r} is an absolute path")
    if "\\" in name:
        raise UnsafeMember(f"{name!r} contains a backslash, which is a separator on some hosts")
    if len(name) > 1 and name[1] == ":":
        raise UnsafeMember(f"{name!r} names a drive")
    if any(part in {"..", "."} for part in name.split("/")):
        raise UnsafeMember(f"{name!r} contains a relative segment")


def _members(archive: zipfile.ZipFile) -> tuple[zipfile.ZipInfo, ...]:
    """The file members of an archive, having refused every one that cannot be unpacked safely."""
    infos = archive.infolist()
    if len(infos) > MAX_BUNDLE_FILES:
        raise BundleRejected(
            f"a bundle holds at most {MAX_BUNDLE_FILES} members and this one holds {len(infos)}"
        )
    files: list[zipfile.ZipInfo] = []
    for info in infos:
        _check_member_name(info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise UnsafeMember(f"{info.filename!r} is a symbolic link")
        if info.is_dir():
            continue
        files.append(info)
    declared = sum(info.file_size for info in files)
    if declared > MAX_BUNDLE_BYTES:
        # Refused by arithmetic over the central directory, before a single byte is decompressed.
        raise BundleTooLarge(
            f"the members of this bundle declare {declared} bytes and the limit is "
            f"{MAX_BUNDLE_BYTES}"
        )
    return tuple(files)


def unpack(data: bytes) -> Bundle:
    """Read a bundle's bytes into memory, or raise. Writes nothing, executes nothing.

    A malformed manifest inside a well-formed container raises `ManifestInvalid` rather than
    `BundleRejected`: the container was fine, and an installer showing "this bundle is broken"
    when the real answer is "it asks to verify units" would hide the interesting refusal.
    """
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleTooLarge(
            f"this bundle is {len(data)} bytes and the limit is {MAX_BUNDLE_BYTES}"
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise BundleRejected(f"a bundle is a zip archive: {error}") from error
    with archive:
        files: dict[str, bytes] = {}
        remaining = MAX_BUNDLE_BYTES
        for info in _members(archive):
            with archive.open(info) as handle:
                # One byte past what is left, so a central directory that under-reported a
                # member's size is caught by the read rather than trusted.
                payload = handle.read(remaining + 1)
            if len(payload) > remaining:
                raise BundleTooLarge(
                    f"{info.filename!r} expands past the {MAX_BUNDLE_BYTES}-byte limit"
                )
            remaining -= len(payload)
            files[info.filename] = payload
    if BUNDLE_MANIFEST_NAME not in files:
        raise BundleRejected(f"a bundle must contain {BUNDLE_MANIFEST_NAME}")
    return Bundle(
        manifest=load_manifest(files[BUNDLE_MANIFEST_NAME]),
        content_hash=bundle_digest(files),
        files=MappingProxyType(dict(files)),
    )


def pack(directory: Path) -> bytes:
    """Pack a directory into bundle bytes, having validated it as though it were untrusted.

    The same limits and the same name rules as `unpack`, because a developer packing their own
    tree is the last moment a mistake is cheap. Deterministic: the same directory gives the same
    bytes, so two people can check they signed the same app.
    """
    files: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory).as_posix()
        _check_member_name(name)
        # Before the directory test, not after: `is_dir` follows a link, so a link to a directory
        # would otherwise be filtered out silently rather than refused.
        if path.is_symlink():
            raise UnsafeMember(f"{name!r} is a symbolic link")
        if path.is_dir():
            continue
        files[name] = path.read_bytes()
    if len(files) > MAX_BUNDLE_FILES:
        raise BundleRejected(
            f"a bundle holds at most {MAX_BUNDLE_FILES} members and this directory holds "
            f"{len(files)}"
        )
    total = sum(len(payload) for payload in files.values())
    if total > MAX_BUNDLE_BYTES:
        raise BundleTooLarge(f"this directory is {total} bytes and the limit is {MAX_BUNDLE_BYTES}")
    if BUNDLE_MANIFEST_NAME not in files:
        raise BundleRejected(f"a bundle must contain {BUNDLE_MANIFEST_NAME}")
    # Validated here as well as in `unpack`, so a developer hears about it before they publish.
    load_manifest(files[BUNDLE_MANIFEST_NAME])

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(filename=name, date_time=_FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            # A plain file, owner-readable. Never a link, and never executable: nothing in a
            # bundle is run by this host as a file.
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, files[name])
    return buffer.getvalue()


def sign_bundle(data: bytes, signer: BundleSigner) -> bytes:
    """Sign a bundle's exact bytes. The signature covers the container, not the digest.

    Signing the container rather than `bundle_digest` means the signature also covers the zip
    structure — the member names, their order and their sizes — so a re-packed archive with the
    same files is a different artefact, which is what it is.
    """
    return signer.sign(data)


def verify_bundle(data: bytes, signature: bytes, verifier: BundleVerifier) -> Bundle:
    """Check the signature, then unpack. In that order, and never the other way round.

    Nothing about the container is parsed until the signature holds, so a malicious zip cannot
    reach the reader by being signed by nobody.
    """
    if not signature:
        raise SignatureInvalid("this bundle carries no signature")
    if not verifier.verify(data, signature):
        raise SignatureInvalid("this bundle's signature does not belong to these bytes")
    return unpack(data)


__all__ = [
    "BUNDLE_MANIFEST_NAME",
    "MAX_BUNDLE_BYTES",
    "MAX_BUNDLE_FILES",
    "SDK_EXTRA",
    "Bundle",
    "BundleRejected",
    "BundleSigner",
    "BundleTooLarge",
    "BundleVerifier",
    "SignatureInvalid",
    "SigningUnavailable",
    "UnsafeMember",
    "bundle_digest",
    "pack",
    "sign_bundle",
    "unpack",
    "verify_bundle",
]
