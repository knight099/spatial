"""The file broker: the only object in the system that knows where files are.

Everything above it works in handles. A handle is an unguessable id minted for one
session, mapped internally to a resolved path inside one root. Consequences worth
being explicit about:

* `read("../../etc/passwd")` is not a rejected path, it is an unknown handle —
  there is no code that would turn that string into a location;
* a handle leaked from one session is worthless in another, because the mapping is
  keyed by session id as well as handle id;
* a symlink pointing out of the root is never surfaced, so a handle for it is never
  minted in the first place.

`display_name` is the one caller-supplied string, and `create` refuses anything
that is not a bare filename — a name is a label, not a route.
"""

from __future__ import annotations

import secrets
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from core.do.tokens import Capability

MAX_FILE_BYTES = 8 * 1024 * 1024
_HANDLE_BYTES = 16


class UnknownHandle(KeyError):
    """This session has no such handle. The only error a traversal attempt gets."""


class FileTooLarge(ValueError):
    """The desk is not a file server; a skill has no business reading a gigabyte."""


class FileHandle(BaseModel):
    """What a skill sees of a file. Carries no path, not even a relative one."""

    model_config = ConfigDict(frozen=True)

    id: str
    display_name: str
    size_bytes: int
    modified_at_s: float


class FileBroker:
    """Surfaces the files in one directory as per-session handles."""

    def __init__(self, root: Path, *, max_bytes: int = MAX_FILE_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self._root = root.resolve()
        self._max_bytes = max_bytes
        self._handles: dict[tuple[str, str], Path] = {}

    @property
    def name(self) -> str:
        return "files"

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset(
            {
                Capability.files_list,
                Capability.files_read,
                Capability.files_write,
                Capability.files_delete,
            }
        )

    def surface(self, session_id: str) -> tuple[FileHandle, ...]:
        """List the root, non-recursively, minting a fresh handle for each file."""
        self._root.mkdir(parents=True, exist_ok=True)
        handles: list[FileHandle] = []
        for entry in sorted(self._root.iterdir(), key=lambda item: item.name):
            resolved = entry.resolve()
            if not resolved.is_file() or not self._inside_root(resolved):
                # A symlink out of the root is not surfaced at all, so no handle for
                # it can ever exist. Filtering it at read time would be one refactor
                # away from being forgotten.
                continue
            handles.append(self._mint(session_id, resolved, entry.name))
        return tuple(handles)

    def read(self, session_id: str, handle_id: str) -> bytes:
        target = self._resolve(session_id, handle_id)
        if target.stat().st_size > self._max_bytes:
            raise FileTooLarge(f"{target.name} is larger than {self._max_bytes} bytes")
        return target.read_bytes()

    def write(self, session_id: str, handle_id: str, content: bytes) -> FileHandle:
        if len(content) > self._max_bytes:
            raise FileTooLarge(f"Refusing to write more than {self._max_bytes} bytes")
        target = self._resolve(session_id, handle_id)
        target.write_bytes(content)
        return self._describe(handle_id, target)

    def create(self, session_id: str, display_name: str, content: bytes) -> FileHandle:
        if len(content) > self._max_bytes:
            raise FileTooLarge(f"Refusing to write more than {self._max_bytes} bytes")
        target = self._root / self._bare_name(display_name)
        self._root.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        handle = self._mint(session_id, target.resolve(), target.name)
        return handle

    def delete(self, session_id: str, handle_id: str) -> None:
        target = self._resolve(session_id, handle_id)
        target.unlink()
        del self._handles[(session_id, handle_id)]

    def forget(self, session_id: str) -> None:
        for key in [key for key in self._handles if key[0] == session_id]:
            del self._handles[key]

    def handle_count(self, session_id: str) -> int:
        return sum(1 for key in self._handles if key[0] == session_id)

    def _mint(self, session_id: str, resolved: Path, display_name: str) -> FileHandle:
        handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
        self._handles[(session_id, handle_id)] = resolved
        return self._describe(handle_id, resolved, display_name)

    def _describe(
        self, handle_id: str, target: Path, display_name: str | None = None
    ) -> FileHandle:
        stat = target.stat()
        return FileHandle(
            id=handle_id,
            display_name=display_name or target.name,
            size_bytes=stat.st_size,
            modified_at_s=stat.st_mtime,
        )

    def _resolve(self, session_id: str, handle_id: str) -> Path:
        target = self._handles.get((session_id, handle_id))
        if target is None:
            raise UnknownHandle(handle_id)
        if not self._inside_root(target) or not target.is_file():
            # Belt and braces: the root could have been swapped under us between
            # minting and use, and a handle must not outlive its containment.
            raise UnknownHandle(handle_id)
        return target

    def _inside_root(self, resolved: Path) -> bool:
        return resolved == self._root or self._root in resolved.parents

    @staticmethod
    def _bare_name(display_name: str) -> str:
        stripped = display_name.strip()
        if not stripped or stripped != Path(stripped).name or stripped.startswith("."):
            raise ValueError("A file name must be a plain name, not a location")
        return stripped
