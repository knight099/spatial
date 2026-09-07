"""Where a production record's bytes live — which is deliberately not here.

`core/` does no I/O and nothing writes to the host except through `DoGateway` (CLAUDE.md), so a
repository that opened a directory inside this package would break both rules at once. Stage 5
answered this shape once already for image bytes; this is the same answer for documents:

- **`RecordBackend`** is the port — `read`, `write`, `names`. Keyed by a plain name, because the
  only backend that can write on this desk is a file broker and a broker's display name is a
  plain name. `names` rather than `keys`: this is not a mapping, and a method called `keys` on a
  non-mapping reads as one to a human as well as to a linter.
- **`InMemoryRecords`** is what the suite and every desk run today. Durability is an open item,
  not a silent assumption.
- **`BrokeredRecords`** is the one authorised write path: `core.do.brokers.files.FileBroker`, on
  a session's authority, reached from a skill handler. It is expressible because `surface`
  re-mints handles for whatever is in the root — so a session can read a record another session
  wrote, which is what a repository needs and what the plan's revision item 5 flagged as the
  thing to check. The broker is injected; nothing here constructs one, and nothing here holds a
  `Path`.

`ProductionRecordStore` is the repository over that port. It **refuses to overwrite a sealed
record with different bytes** — the one rule that makes the append-only guarantee in
`record.py` survive a round trip through storage. It does not refuse to re-save an identical
sealed record: that is idempotence, not mutation.
"""

from __future__ import annotations

import json
from typing import Protocol

from core.do.brokers.files import FileBroker
from core.verify.record import ProductionRecord

# A record's key is derived from its id and nothing else, so two processes writing the same
# record cannot land on two names for it.
_SUFFIX = ".record.json"


class RecordConflict(RuntimeError):
    """A stored sealed record would have been replaced by a different one."""


class RecordBackend(Protocol):
    """Documents in, documents out, keyed by a plain name."""

    def read(self, key: str) -> bytes | None: ...

    def write(self, key: str, data: bytes) -> None: ...

    def names(self) -> tuple[str, ...]: ...


class InMemoryRecords:
    """The backend every desk runs today. Durability is a named open item."""

    def __init__(self) -> None:
        self._documents: dict[str, bytes] = {}

    def read(self, key: str) -> bytes | None:
        return self._documents.get(key)

    def write(self, key: str, data: bytes) -> None:
        self._documents[key] = data

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._documents))


class BrokeredRecords:
    """A `RecordBackend` over Stage 3's file broker, on one session's authority.

    Cross-session reads work because `surface` mints a fresh handle for every file in the root:
    a handle is per-session, but the *file* is not, which is exactly what a repository needs.
    """

    def __init__(self, broker: FileBroker, session_id: str) -> None:
        self._broker = broker
        self._session_id = session_id

    def read(self, key: str) -> bytes | None:
        handle_id = self._handle_id(key)
        if handle_id is None:
            return None
        return self._broker.read(self._session_id, handle_id)

    def write(self, key: str, data: bytes) -> None:
        handle_id = self._handle_id(key)
        if handle_id is None:
            self._broker.create(self._session_id, key, data)
            return
        self._broker.write(self._session_id, handle_id, data)

    def names(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                handle.display_name
                for handle in self._broker.surface(self._session_id)
                if handle.display_name.endswith(_SUFFIX)
            )
        )

    def _handle_id(self, key: str) -> str | None:
        for handle in self._broker.surface(self._session_id):
            if handle.display_name == key:
                return handle.id
        return None


class ProductionRecordStore:
    """Saves and loads records over a `RecordBackend`. Never edits one."""

    def __init__(self, backend: RecordBackend | None = None) -> None:
        self._backend: RecordBackend = InMemoryRecords() if backend is None else backend

    def save(self, record: ProductionRecord) -> None:
        """Write the record. Refuses to replace a *sealed* record with a different one."""
        key = self.key_for(record.id)
        stored = self._backend.read(key)
        if stored is not None:
            existing = self._decode(stored, key)
            if existing.sealed and existing != record:
                raise RecordConflict(
                    f"record {record.id!r} is sealed in storage; refusing to replace it. "
                    "A correction is a new entry on an open record, or a new record."
                )
        self._backend.write(key, self._encode(record))

    def load(self, record_id: str) -> ProductionRecord:
        key = self.key_for(record_id)
        stored = self._backend.read(key)
        if stored is None:
            raise KeyError(f"no production record stored for {record_id!r}")
        return self._decode(stored, key)

    def load_by_serial(self, unit_serial: str) -> tuple[ProductionRecord, ...]:
        """Every record for one unit, oldest first. A reworked unit has more than one."""
        matching = [
            record for record in self.load_all() if record.unit_serial == unit_serial
        ]
        return tuple(sorted(matching, key=lambda record: (record.started_at_s, record.id)))

    def load_all(self) -> tuple[ProductionRecord, ...]:
        records = []
        for key in self._backend.names():
            if not key.endswith(_SUFFIX):
                continue
            stored = self._backend.read(key)
            if stored is None:
                continue
            records.append(self._decode(stored, key))
        return tuple(records)

    @staticmethod
    def key_for(record_id: str) -> str:
        if "/" in record_id or "\\" in record_id or record_id in {"", ".", ".."}:
            raise ValueError(f"a record id must be a plain name, not a location: {record_id!r}")
        return f"{record_id}{_SUFFIX}"

    @staticmethod
    def _encode(record: ProductionRecord) -> bytes:
        return json.dumps(record.model_dump(mode="json"), sort_keys=True).encode("utf-8")

    @staticmethod
    def _decode(stored: bytes, key: str) -> ProductionRecord:
        try:
            return ProductionRecord.model_validate_json(stored)
        except ValueError as exc:
            raise ValueError(f"stored record {key!r} is not a production record: {exc}") from exc


__all__ = [
    "BrokeredRecords",
    "InMemoryRecords",
    "ProductionRecordStore",
    "RecordBackend",
    "RecordConflict",
]
