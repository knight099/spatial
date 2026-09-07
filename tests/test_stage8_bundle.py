"""Stage 8 Task 2: every reason a bundle is refused, and the order the checks happen in.

Two things about how this file is written:

**The signature tests run on a stdlib stand-in.** `BundleSigner` and `BundleVerifier` are Protocols,
so tamper detection, an unknown key, an empty signature and the check-before-unpack ordering are all
exercised by an HMAC signer defined below — no third-party library, on any machine. The real Ed25519
adapter has its own test at the end, and on a machine without the `sdk` extra that one test fails
loudly rather than skipping, which is how this repository's other extras are pinned.

**Each defence is tested with the one in front of it removed.** A decompression bomb is refused
twice — by arithmetic over the central directory, and by a bounded read for a directory that lied —
and a test that only sent a bomb would pass with the second defence deleted.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import hmac
import io
import json
import stat
import tomllib
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from core.sdk import bundle as bundle_module
from core.sdk.bundle import (
    BUNDLE_MANIFEST_NAME,
    MAX_BUNDLE_BYTES,
    MAX_BUNDLE_FILES,
    SDK_EXTRA,
    Bundle,
    BundleRejected,
    BundleTooLarge,
    SignatureInvalid,
    SigningUnavailable,
    UnsafeMember,
    bundle_digest,
    pack,
    sign_bundle,
    unpack,
    verify_bundle,
)
from core.sdk.manifest import API_VERSION, ManifestInvalid
from core.sdk.signing import (
    KEY_BYTES,
    Ed25519Signer,
    Ed25519Verifier,
    generate_signing_key,
    public_key_for,
)

REPO = Path(__file__).resolve().parent.parent

MANIFEST: dict[str, object] = {
    "app_id": "com.example.torque-log",
    "name": "Torque log",
    "version": "1.0.0",
    "api_version": API_VERSION,
    "requested": ["surface.write"],
    "panels": [{"kind": "note", "min_size_mm": [80.0, 60.0], "preferred_size_mm": [160.0, 120.0]}],
    "author": "Example Works Ltd",
    "description": "Shows the last torque reading beside the unit being built.",
}

FILES: dict[str, bytes] = {
    BUNDLE_MANIFEST_NAME: json.dumps(MANIFEST).encode("utf-8"),
    "app.py": b"# the app itself\n",
    "assets/label.txt": b"torque\n",
}


@dataclass(frozen=True)
class HmacSigner:
    """A stand-in for `BundleSigner` that needs nothing but the standard library."""

    secret: bytes

    def sign(self, payload: bytes) -> bytes:
        return hmac.new(self.secret, payload, hashlib.sha256).digest()


@dataclass(frozen=True)
class HmacVerifier:
    """The matching `BundleVerifier`. Compared with `compare_digest`, as the real one would be."""

    secret: bytes

    def verify(self, payload: bytes, signature: bytes) -> bool:
        return hmac.compare_digest(
            hmac.new(self.secret, payload, hashlib.sha256).digest(), signature
        )


def zip_bytes(members: Mapping[str, bytes], *, symlinks: frozenset[str] = frozenset()) -> bytes:
    """A zip built directly, so a member name `pack` would refuse can still be tested."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = stat.S_IFLNK | 0o777 if name in symlinks else stat.S_IFREG | 0o644
            info.external_attr = mode << 16
            archive.writestr(info, payload)
    return buffer.getvalue()


def written_directory(root: Path, members: Mapping[str, bytes]) -> Path:
    directory = root / "app"
    for name, payload in members.items():
        destination = directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    return directory


def every_file(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*")}


# --- Packing and unpacking. -----------------------------------------------------


def test_pack_unpack_round_trip_preserves_bytes(tmp_path: Path) -> None:
    unpacked = unpack(pack(written_directory(tmp_path, FILES)))
    assert isinstance(unpacked, Bundle)
    assert dict(unpacked.files) == FILES
    assert unpacked.manifest.app_id == "com.example.torque-log"
    assert unpacked.content_hash == bundle_digest(FILES)
    assert len(unpacked.content_hash) == 64
    assert unpacked.file("app.py") == b"# the app itself\n"


def test_pack_is_deterministic(tmp_path: Path) -> None:
    """Two people signing the same app have to be signing the same bytes."""
    directory = written_directory(tmp_path, FILES)
    first = pack(directory)
    second = pack(directory)
    assert first == second
    assert len(first) > 100
    # And a changed byte changes the bytes, so determinism is not a constant.
    (directory / "app.py").write_bytes(b"# the app itself, revised\n")
    assert pack(directory) != first


def test_a_bundle_is_frozen_and_its_files_cannot_be_mutated(tmp_path: Path) -> None:
    unpacked = unpack(pack(written_directory(tmp_path, FILES)))
    with pytest.raises(AttributeError):
        unpacked.content_hash = "0" * 64  # type: ignore[misc]  # asserts frozen at runtime
    with pytest.raises(TypeError):
        unpacked.files["app.py"] = b"replaced"  # type: ignore[index]  # asserts a read-only view


def test_pack_refuses_a_symlink_in_the_directory(tmp_path: Path) -> None:
    directory = written_directory(tmp_path, FILES)
    (directory / "escape").symlink_to(tmp_path)
    with pytest.raises(UnsafeMember) as refusal:
        pack(directory)
    assert "escape" in str(refusal.value)


def test_pack_refuses_a_directory_with_no_manifest(tmp_path: Path) -> None:
    without = {name: payload for name, payload in FILES.items() if name != BUNDLE_MANIFEST_NAME}
    with pytest.raises(BundleRejected) as refusal:
        pack(written_directory(tmp_path, without))
    assert BUNDLE_MANIFEST_NAME in str(refusal.value)


def test_pack_validates_the_manifest_before_it_is_published(tmp_path: Path) -> None:
    """A developer hears "you cannot request that" while packing, not from a customer's station."""
    asking = dict(MANIFEST) | {"requested": ["verify.record"]}
    members = dict(FILES) | {BUNDLE_MANIFEST_NAME: json.dumps(asking).encode("utf-8")}
    with pytest.raises(ManifestInvalid):
        pack(written_directory(tmp_path, members))


# --- Member names and types. ----------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "/etc/passwd",
        "../../x",
        "a/../../b",
        "..",
        "C:\\windows\\system32",
        "dir\\file",
        "./relative",
    ],
)
def test_unpack_rejects_absolute_and_traversal_member_names(name: str) -> None:
    """The oldest bug in package managers. Nothing here joins an archive name onto a path."""
    with pytest.raises(UnsafeMember) as refusal:
        unpack(zip_bytes(dict(FILES) | {name: b"payload"}))
    assert "expands" not in str(refusal.value)
    # The paired positive: the same bundle without that one member unpacks, so the refusal is
    # about the name rather than about a reader that refuses everything.
    assert unpack(zip_bytes(FILES)).manifest.version == "1.0.0"


@pytest.mark.parametrize("name", ["", "nul\0name", "\\absolute", ".."])
def test_the_name_check_refuses_what_a_zip_cannot_even_carry(name: str) -> None:
    """Tested against the check directly, because `zipfile` truncates a name at its first NUL.

    So a NUL member never reaches `unpack` through this reader — which is exactly why the rule is
    asserted here instead: the next reader, or a future one, may not truncate.
    """
    with pytest.raises(UnsafeMember):
        bundle_module._check_member_name(name)
    # Paired positive over the same function: the names a real app holds pass.
    for accepted in ("spatial.json", "assets/label.txt", "a/b/c/d.py"):
        bundle_module._check_member_name(accepted)


def test_unpack_rejects_symlink_members() -> None:
    """A link is how a traversal survives a name check: an innocent name, a hostile target."""
    data = zip_bytes(
        dict(FILES) | {"assets/link": b"/etc/passwd"}, symlinks=frozenset({"assets/link"})
    )
    with pytest.raises(UnsafeMember) as refusal:
        unpack(data)
    assert "assets/link" in str(refusal.value)
    # And the identical archive with the same member as a *regular* file is accepted, so the
    # refusal is about the mode bits and not about the name.
    assert "assets/link" in unpack(zip_bytes(dict(FILES) | {"assets/link": b"text"})).files


def test_unpack_rejects_more_than_max_files() -> None:
    over = dict(FILES) | {f"file-{index}.txt": b"x" for index in range(MAX_BUNDLE_FILES)}
    assert len(over) > MAX_BUNDLE_FILES
    with pytest.raises(BundleRejected) as refusal:
        unpack(zip_bytes(over))
    assert str(MAX_BUNDLE_FILES) in str(refusal.value)
    # Exactly at the ceiling is accepted: the rule is a limit, not a margin below one.
    at_limit = dict(FILES)
    while len(at_limit) < MAX_BUNDLE_FILES:
        at_limit[f"file-{len(at_limit)}.txt"] = b"x"
    assert len(unpack(zip_bytes(at_limit)).files) == MAX_BUNDLE_FILES


def test_unpack_rejects_a_bundle_with_no_manifest() -> None:
    without = {name: payload for name, payload in FILES.items() if name != BUNDLE_MANIFEST_NAME}
    with pytest.raises(BundleRejected) as refusal:
        unpack(zip_bytes(without))
    assert BUNDLE_MANIFEST_NAME in str(refusal.value)


def test_unpack_rejects_something_that_is_not_a_zip() -> None:
    with pytest.raises(BundleRejected):
        unpack(b"this is not an archive")
    with pytest.raises(BundleRejected):
        unpack(b"")


def test_a_bad_manifest_inside_a_good_container_raises_manifest_invalid() -> None:
    """The container was fine. Saying "this bundle is broken" would hide the real refusal."""
    members = dict(FILES) | {BUNDLE_MANIFEST_NAME: b"{}"}
    with pytest.raises(ManifestInvalid):
        unpack(zip_bytes(members))


# --- Size, twice. ---------------------------------------------------------------


def test_unpack_rejects_a_bundle_over_the_size_limit_without_reading_it_all() -> None:
    """A decompression bomb, refused by arithmetic over the central directory.

    17 MB of zeros compresses to a few kilobytes, so the container itself is well under the limit —
    which is what makes this a test of the declared-size check rather than of the byte-count one.
    The message is asserted for the same reason: it names the *declaration*, so a refusal that came
    from decompressing 17 MB first would read differently.
    """
    bomb = zip_bytes(dict(FILES) | {"payload.bin": b"\0" * (MAX_BUNDLE_BYTES + 1_000_000)})
    assert len(bomb) < 100_000, len(bomb)
    with pytest.raises(BundleTooLarge) as refusal:
        unpack(bomb)
    assert "declare" in str(refusal.value)


def test_the_read_is_bounded_even_when_the_central_directory_lies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second defence, tested with the first one removed.

    A zip's declared sizes are attacker-controlled, so `unpack` also bounds what it reads. Here the
    declared-size check is replaced by one that waves everything through — exactly what a lying
    central directory achieves — and the refusal still has to happen.
    """

    def permissive(archive: zipfile.ZipFile) -> tuple[zipfile.ZipInfo, ...]:
        return tuple(info for info in archive.infolist() if not info.is_dir())

    monkeypatch.setattr(bundle_module, "_members", permissive)
    monkeypatch.setattr(bundle_module, "MAX_BUNDLE_BYTES", 2048)
    bomb = zip_bytes(dict(FILES) | {"payload.bin": b"\0" * 4096})
    # The container is *under* the patched limit, so the refusal below cannot have come from the
    # container-size check at the top of `unpack`.
    assert len(bomb) < 2048, len(bomb)
    with pytest.raises(BundleTooLarge) as refusal:
        unpack(bomb)
    assert "expands past" in str(refusal.value)
    # Paired positive under the same patched limit: something that fits still unpacks, so the
    # bound is a bound rather than a reader that now refuses everything.
    assert unpack(zip_bytes(FILES)).manifest.version == "1.0.0"

    # And the read itself is bounded, not merely measured afterwards: a bare `read()` would give
    # the same refusal above having already held the whole bomb in memory, so the size argument is
    # asserted directly. `ast`, not grep — the module's docstring discusses this in prose.
    tree = ast.parse((REPO / "core" / "sdk" / "bundle.py").read_text(encoding="utf-8"))
    reads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "read"
    ]
    assert len(reads) == 1, ast.unparse(tree)
    assert len(reads[0].args) == 1, ast.unparse(reads[0])


def test_unpack_rejects_a_container_over_the_limit() -> None:
    with pytest.raises(BundleTooLarge) as refusal:
        unpack(b"\0" * (MAX_BUNDLE_BYTES + 1))
    assert str(MAX_BUNDLE_BYTES) in str(refusal.value)


# --- The digest. ----------------------------------------------------------------


def test_digest_is_order_independent_and_content_sensitive() -> None:
    forwards = {"a": b"one", "b": b"two", "c": b"three"}
    backwards = {"c": b"three", "b": b"two", "a": b"one"}
    assert bundle_digest(forwards) == bundle_digest(backwards)
    flipped = dict(forwards) | {"b": b"twp"}
    assert bundle_digest(flipped) != bundle_digest(forwards)
    # A renamed file is a different bundle, so the name is in the digest too.
    renamed = {"a": b"one", "b2": b"two", "c": b"three"}
    assert bundle_digest(renamed) != bundle_digest(forwards)


def test_digest_distinguishes_two_files_from_one_holding_the_separator() -> None:
    """The concatenation collision the length prefix prevents, and only it prevents.

    Without the length, two members encode to `a\\0x` + `b\\0y`, which is byte-identical to one
    member named `a` whose contents happen to be `xb\\0y`. The name separator alone does not
    close that: the payload can contain the separator.
    """
    assert bundle_digest({"a": b"x", "b": b"y"}) != bundle_digest({"a": b"xb\0y"})
    assert bundle_digest({}) != bundle_digest({"a": b""})


# --- Signatures. ----------------------------------------------------------------


def test_a_signed_bundle_verifies(tmp_path: Path) -> None:
    data = pack(written_directory(tmp_path, FILES))
    signer = HmacSigner(b"vendor secret")
    signature = sign_bundle(data, signer)
    assert len(signature) == 32
    verified = verify_bundle(data, signature, HmacVerifier(b"vendor secret"))
    assert verified.manifest.app_id == "com.example.torque-log"
    assert verified.content_hash == bundle_digest(FILES)


def test_a_tampered_bundle_fails_verification(tmp_path: Path) -> None:
    data = pack(written_directory(tmp_path, FILES))
    signature = sign_bundle(data, HmacSigner(b"vendor secret"))
    tampered = bytearray(data)
    tampered[-20] ^= 0x01
    with pytest.raises(SignatureInvalid):
        verify_bundle(bytes(tampered), signature, HmacVerifier(b"vendor secret"))
    # A repacked archive holding *different* files is caught for the same reason, which is the
    # attack that matters: swapping the app for another one under a signature that was real.
    other = dict(FILES) | {"app.py": b"# something else entirely\n"}
    with pytest.raises(SignatureInvalid):
        verify_bundle(
            pack(written_directory(tmp_path / "second", other)),
            signature,
            HmacVerifier(b"vendor secret"),
        )


def test_a_bundle_signed_by_an_unknown_key_fails_verification(tmp_path: Path) -> None:
    data = pack(written_directory(tmp_path, FILES))
    signature = sign_bundle(data, HmacSigner(b"somebody else's secret"))
    with pytest.raises(SignatureInvalid):
        verify_bundle(data, signature, HmacVerifier(b"vendor secret"))


def test_an_unsigned_bundle_has_no_route_through_verification(tmp_path: Path) -> None:
    data = pack(written_directory(tmp_path, FILES))
    with pytest.raises(SignatureInvalid) as refusal:
        verify_bundle(data, b"", HmacVerifier(b"vendor secret"))
    assert "no signature" in str(refusal.value)


def test_verify_bundle_checks_the_signature_before_it_parses_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordering, asserted by counting: a bundle that fails its signature is never read."""
    reads: list[int] = []
    real_unpack = bundle_module.unpack

    def counted(data: bytes) -> Bundle:
        reads.append(len(data))
        return real_unpack(data)

    monkeypatch.setattr(bundle_module, "unpack", counted)
    hostile = zip_bytes({"../escape": b"payload"})
    with pytest.raises(SignatureInvalid):
        bundle_module.verify_bundle(hostile, b"wrong", HmacVerifier(b"vendor secret"))
    assert reads == []
    # And with the right signature the same call *does* reach the reader — which is what makes the
    # empty list above an ordering rather than an unpack that never runs.
    with pytest.raises(UnsafeMember):
        bundle_module.verify_bundle(
            hostile,
            sign_bundle(hostile, HmacSigner(b"vendor secret")),
            HmacVerifier(b"vendor secret"),
        )
    assert reads == [len(hostile)]


def test_verify_bundle_never_writes_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is extracted, ever — not after the signature checks out either.

    Asserted twice: no file appears under a directory this test owns, and the module contains no
    extraction or write call at all. The second half is what survives a refactor, because a future
    `extractall` into a temporary directory would leave this directory empty and still be wrong.
    """
    monkeypatch.chdir(tmp_path)
    data = pack(written_directory(tmp_path, FILES))
    before = every_file(tmp_path)
    assert len(before) > len(FILES)
    signature = sign_bundle(data, HmacSigner(b"vendor secret"))
    verify_bundle(data, signature, HmacVerifier(b"vendor secret"))
    assert every_file(tmp_path) == before

    # Read with `ast`, not grep: the module's own docstring names `extractall` to say it never
    # calls it, and a text search cannot tell the sentence from the call.
    tree = ast.parse((REPO / "core" / "sdk" / "bundle.py").read_text(encoding="utf-8"))
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute | ast.Name)
    }
    for forbidden in ("extractall", "extract", "write_bytes", "write_text", "mkdir", "joinpath"):
        assert forbidden not in called, forbidden
    # Paired positive over the same walk: it *does* read an archive, so the absences above are
    # about writing rather than about a walk that found no calls at all.
    assert {"read", "open", "ZipFile"} <= called, sorted(called)


# --- The Ed25519 adapter, and the extra behind it. ------------------------------


def test_the_real_ed25519_adapter_signs_and_verifies(tmp_path: Path) -> None:
    """The one test in this file that needs the `sdk` extra. It fails loudly without it."""
    private, public = generate_signing_key()
    assert len(private) == KEY_BYTES
    assert public_key_for(private) == public
    assert private != public

    data = pack(written_directory(tmp_path, FILES))
    signature = sign_bundle(data, Ed25519Signer(private))
    assert len(signature) == 64
    assert verify_bundle(data, signature, Ed25519Verifier(public)).manifest.version == "1.0.0"

    _, other_public = generate_signing_key()
    with pytest.raises(SignatureInvalid):
        verify_bundle(data, signature, Ed25519Verifier(other_public))
    tampered = bytearray(data)
    tampered[-20] ^= 0x01
    with pytest.raises(SignatureInvalid):
        verify_bundle(bytes(tampered), signature, Ed25519Verifier(public))


def test_the_adapter_hides_its_keys_from_repr() -> None:
    private, public = generate_signing_key()
    assert private.hex()[:8] not in repr(Ed25519Signer(private))
    assert public.hex()[:8] not in repr(Ed25519Verifier(public))
    assert "hidden" in repr(Ed25519Signer(private))


def test_a_signature_of_the_wrong_length_is_false_and_a_short_key_raises() -> None:
    """Two different questions, and they do not get the same answer."""
    private, public = generate_signing_key()
    assert Ed25519Verifier(public).verify(b"payload", b"too short") is False
    with pytest.raises(ValueError):
        Ed25519Verifier(public[:16]).verify(b"payload", b"\0" * 64)
    with pytest.raises(ValueError):
        Ed25519Signer(private[:16]).sign(b"payload")


def test_the_adapter_refuses_readably_when_the_library_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SigningUnavailable`, naming the extra — not `False`, which would read as a bad signature."""
    real_import = builtins.__import__

    def without_cryptography(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("cryptography"):
            raise ImportError("no module named cryptography")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]  # a raw import hook

    monkeypatch.setattr(builtins, "__import__", without_cryptography)
    with pytest.raises(SigningUnavailable) as refusal:
        Ed25519Signer(b"\0" * KEY_BYTES).sign(b"payload")
    assert SDK_EXTRA in str(refusal.value)
    with pytest.raises(SigningUnavailable):
        Ed25519Verifier(b"\0" * KEY_BYTES).verify(b"payload", b"\0" * 64)
    with pytest.raises(SigningUnavailable):
        generate_signing_key()
    # And `SigningUnavailable` is not a `BundleRejected`, so no caller can catch the two together.
    assert not issubclass(SigningUnavailable, BundleRejected)


def test_the_signing_adapter_imports_cryptography_only_inside_functions() -> None:
    """So the module is importable, and `bundle.py` is testable, without the extra installed."""
    tree = ast.parse((REPO / "core" / "sdk" / "signing.py").read_text(encoding="utf-8"))
    module_scope: list[str] = []

    def names(node: ast.AST) -> Iterator[str]:
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                yield from (alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module is not None:
                yield child.module

    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            module_scope.extend(names(node))
    assert not any(name.startswith("cryptography") for name in module_scope), module_scope
    # Paired positive: the deferred imports do exist, so the absence above is about scope rather
    # than about a module that never uses the library.
    deferred = [name for name in names(tree) if name.startswith("cryptography")]
    assert len(deferred) > 3, deferred
    # And `bundle.py` names it nowhere at all, at any scope.
    bundle_tree = ast.parse((REPO / "core" / "sdk" / "bundle.py").read_text(encoding="utf-8"))
    assert not any(name.startswith("cryptography") for name in names(bundle_tree))


def test_the_sdk_extra_is_not_a_default_dependency() -> None:
    manifest = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    default = manifest["project"]["dependencies"]
    extras = manifest["project"]["optional-dependencies"]
    assert SDK_EXTRA in extras
    assert extras[SDK_EXTRA] == ["cryptography>=44,<49"]
    assert not any("cryptography" in requirement for requirement in default), default
    assert len(default) > 5, default
