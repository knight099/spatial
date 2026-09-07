"""Stage 3 Task 5: the design's central security claim, tested by signature.

Most of these tests do not exercise behaviour at all — they inspect the API and
assert that a dangerous thing has no way to be said. A test that a path is
*rejected* would pass on a broker that filters; these assert there is no parameter
to put a path in, which is a much harder property to lose by accident.
"""

from __future__ import annotations

import inspect
import subprocess
import typing
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.do.brokers.files import FileBroker, FileHandle, FileTooLarge, UnknownHandle
from core.do.brokers.process import ProcessAlias, ProcessBroker, UnknownAlias
from core.do.risk import RiskTier
from core.do.tokens import Capability

FORBIDDEN_NAMES = {"path", "filename", "filepath", "dir", "directory", "cmd", "command", "argv"}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "notes.txt").write_bytes(b"first")
    (tmp_path / "parts.csv").write_bytes(b"a,b")
    (tmp_path / "sop.md").write_bytes(b"# steps")
    return tmp_path


@pytest.fixture
def broker(root: Path) -> FileBroker:
    return FileBroker(root)


def public_methods(target: type) -> list[tuple[str, typing.Callable[..., object]]]:
    return [
        (name, member)
        for name, member in inspect.getmembers(target, inspect.isfunction)
        if not name.startswith("_")
    ]


def test_file_broker_has_no_public_method_taking_a_path() -> None:
    for name, method in public_methods(FileBroker):
        hints = typing.get_type_hints(method)
        for parameter, annotation in hints.items():
            assert annotation is not Path, f"FileBroker.{name} takes a Path as {parameter}"
            assert parameter not in FORBIDDEN_NAMES, f"FileBroker.{name} has a {parameter} parameter"


def test_traversal_is_unrepresentable(broker: FileBroker) -> None:
    broker.surface("session-a")
    for attempt in ("../../etc/passwd", "/etc/passwd", "..%2F..%2Fetc%2Fpasswd", "notes.txt"):
        with pytest.raises(UnknownHandle):
            broker.read("session-a", attempt)
    # Even the real file's own name is not a handle — names are labels, not keys.
    assert (Path("/etc/passwd")).exists() is True


def test_handles_are_scoped_to_one_session(broker: FileBroker) -> None:
    handles = broker.surface("session-a")
    assert len(handles) == 3
    assert broker.read("session-a", handles[0].id) == b"first"
    with pytest.raises(UnknownHandle):
        broker.read("session-b", handles[0].id)


def test_handles_are_unpredictable(root: Path) -> None:
    broker = FileBroker(root)
    minted: set[str] = set()
    for index in range(200):
        handle = broker.create(f"session-{index}", f"file-{index}.txt", b"x")
        minted.add(handle.id)
        assert len(handle.id) >= 16
        assert f"file-{index}" not in handle.id
    assert len(minted) == 200


def test_symlink_escaping_the_root_is_not_surfaced(root: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_bytes(b"not yours")
    (root / "shortcut.txt").symlink_to(outside)
    names = {handle.display_name for handle in FileBroker(root).surface("session-a")}
    assert "shortcut.txt" not in names
    assert names == {"notes.txt", "parts.csv", "sop.md"}


def test_read_refuses_a_file_larger_than_max_bytes(root: Path) -> None:
    (root / "big.bin").write_bytes(b"x" * 64)
    broker = FileBroker(root, max_bytes=32)
    big = next(h for h in broker.surface("s") if h.display_name == "big.bin")
    small = next(h for h in broker.surface("s") if h.display_name == "notes.txt")
    with pytest.raises(FileTooLarge):
        broker.read("s", big.id)
    assert broker.read("s", small.id) == b"first"


def test_write_and_create_stay_inside_the_root(broker: FileBroker, root: Path) -> None:
    handle = broker.create("s", "new.txt", b"hello")
    assert (root / "new.txt").read_bytes() == b"hello"
    updated = broker.write("s", handle.id, b"hello again")
    assert updated.size_bytes == 11
    for hostile in ("../escape.txt", "/tmp/escape.txt", "sub/dir.txt", ".hidden", "  "):
        with pytest.raises(ValueError, match="plain name"):
            broker.create("s", hostile, b"nope")
    assert sorted(item.name for item in root.iterdir()) == [
        "new.txt",
        "notes.txt",
        "parts.csv",
        "sop.md",
    ]


def test_delete_removes_only_that_file(broker: FileBroker, root: Path) -> None:
    handles = {handle.display_name: handle for handle in broker.surface("s")}
    broker.delete("s", handles["notes.txt"].id)
    assert sorted(item.name for item in root.iterdir()) == ["parts.csv", "sop.md"]
    with pytest.raises(UnknownHandle):
        broker.read("s", handles["notes.txt"].id)


def test_forget_invalidates_every_handle_for_that_session(broker: FileBroker) -> None:
    handles = broker.surface("s")
    other = broker.surface("t")
    assert broker.handle_count("s") == 3
    broker.forget("s")
    assert broker.handle_count("s") == 0
    for handle in handles:
        with pytest.raises(UnknownHandle):
            broker.read("s", handle.id)
    assert broker.read("t", other[0].id) == b"first"


def test_a_handle_carries_no_path(broker: FileBroker, root: Path) -> None:
    handle = broker.surface("s")[0]
    dumped = handle.model_dump(mode="json")
    assert set(dumped) == {"id", "display_name", "size_bytes", "modified_at_s"}
    assert str(root) not in repr(handle)
    assert typing.get_type_hints(FileHandle)["display_name"] is str


def aliases() -> dict[str, ProcessAlias]:
    return {
        "viewer": ProcessAlias(
            name="viewer", argv=("/bin/echo", "opening"), tier=RiskTier.reversible
        )
    }


def test_process_broker_takes_no_command_string() -> None:
    for name, method in public_methods(ProcessBroker):
        hints = typing.get_type_hints(method)
        for parameter in hints:
            if parameter in {"return", "self"}:
                continue
            assert parameter in {"alias", "aliases", "session_id"}, (
                f"ProcessBroker.{name} takes {parameter}, which is not an alias"
            )
            assert parameter not in FORBIDDEN_NAMES


def test_unknown_alias_launches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: calls.append(args))
    broker = ProcessBroker(aliases())
    with pytest.raises(UnknownAlias):
        broker.launch("rm")
    assert calls == []


def test_alias_argv_cannot_be_extended_at_call_time() -> None:
    signature = inspect.signature(ProcessBroker.launch)
    assert list(signature.parameters) == ["self", "alias"]
    alias = aliases()["viewer"]
    with pytest.raises(ValidationError):
        alias.argv = ("/bin/sh", "-c", "whoami")  # type: ignore[misc]  # frozen model
    assert alias.argv == ("/bin/echo", "opening")


def test_launching_a_registered_alias_uses_a_list_argv_and_no_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[object, object]] = []

    class FakeProcess:
        pid = 4242

    def fake_popen(argv: object, **kwargs: object) -> FakeProcess:
        seen.append((argv, kwargs.get("shell")))
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    broker = ProcessBroker(aliases())
    assert broker.launch("viewer") == 4242
    assert seen == [(["/bin/echo", "opening"], False)]
    assert broker.launched_pids("viewer") == (4242,)


def test_a_broker_declares_the_capabilities_it_needs() -> None:
    assert Capability.files_delete in FileBroker(Path(".")).required_capabilities
    assert ProcessBroker(aliases()).required_capabilities == frozenset(
        {Capability.process_launch}
    )
    assert FileBroker(Path(".")).name == "files"


def test_an_alias_registered_under_the_wrong_name_is_refused() -> None:
    with pytest.raises(ValueError, match="wrong name"):
        ProcessBroker({"editor": aliases()["viewer"]})
    with pytest.raises(ValueError, match="no argv"):
        ProcessBroker({"empty": ProcessAlias(name="empty", argv=(), tier=RiskTier.info)})
