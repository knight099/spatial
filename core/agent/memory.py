"""What the desk remembers, and the one thing it can do that a production record cannot: forget.

Two horizons live here, and a third deliberately does not:

- **`MemoryKind.episodic`** — what happened at this bench, summarised *out of*
  `core.world.timeline` by deterministic code. The timeline is bounded by count and by age and
  has exactly three writers (perception, touch, the audited gateway); this package is not one of
  them. A summary is derived from events and never a widening of them, so `summarise_timeline`
  reads and writes records, and the timeline's own length is unchanged by it.
- **`MemoryKind.spatial`** — where things live on this desk. This is the whole of what the
  pre-stage `core/memory/spatial_memory.py` held, which is why that module is gone rather than
  standing beside this one: two ways to remember where the screwdriver lives is the bug
  CLAUDE.md's reuse rule exists to prevent.
- **Turn memory is not here.** It lives in `AgentLoop` for the duration of one turn, in memory,
  and there is no durable kind for it. A conversation that outlives the conversation is a
  transcript, and a transcript is exactly what spec §13 says this desk does not keep.

**A record may hold model-authored prose, and it is marked.** That settles §21 item 2:
`Authorship` distinguishes `summariser` (deterministic code), `model` (a language model's own
words) and `operator` (a person's). `recall` carries the marking through, `SpatialContext` shows
it, and nothing downstream may treat a `model`-authored line as anything but context. There is
nowhere here to write an `Outcome`: remembering that a step failed is not a verdict, and a
verdict lives in a `ProductionRecord` under a seal.

**Bytes leave `core/` over a port**, exactly as `RecordBackend` and `ContentBackend` do — no
`Path`, no filename, no open file. `MemoryBackend` adds one method those two do not have:
`delete`. That asymmetry is the point. A production record is evidence about a *unit* and an
auditor's whole case rests on its being unalterable; a memory is about a *person*, so somebody
must be able to say "forget that" and have it be true. Forgetting goes through
`memory.forget`, which is `consequential`, so the gateway asks first and audits either way.

**That asymmetry cannot reach the pilot telemetry file**, which by §13 has no delete path at all.
This settles §21 item 6: every key `MemoryStore` hands to `read`, `write` or `delete` is suffixed
`.memory.json`, so a backend rooted at a directory holding a telemetry file could not name it even
if somebody built one; the two modules import neither each other nor a common path; and `Settings`
has no memory path field to point at one. `tests/test_retention_boundary.py` is where each of those
is falsifiable, and it is the file that tells the author of the first filesystem `MemoryBackend` the
one path it may not be given.

**A remembered image is a hash this store did not author.** `content_hashes` holds SHA-256 hex
of bytes somebody else stored; the store refuses anything that is not hash-shaped, and there is
no field anywhere here that could hold image bytes, audio or an array.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.world.timeline import EventKind, TimelineEvent

#: The subject of a record nobody was signed in for. The station's own memory is not a
#: person's. The same string `core.telemetry.pilot` uses, duplicated rather than imported:
#: that module reads `core.verify`, and this package may not name an `Outcome`.
UNATTRIBUTED = "0" * 12

#: A remembered line is prose, and prose that a model reads has to be bounded like anything
#: else that reaches a prompt.
MAX_MEMORY_TEXT_CHARS = 2_000

_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SUFFIX = ".memory.json"


class MemoryKind(StrEnum):
    """Two horizons. See the module docstring for the third, which is absent on purpose."""

    episodic = "episodic"
    spatial = "spatial"


class Authorship(StrEnum):
    """Who wrote the words. §21 item 2, settled: prose is allowed, and it is marked."""

    #: Deterministic code — `summarise_timeline`. The only authorship that is a measurement.
    summariser = "summariser"
    #: A language model's own words about this bench. Context, never evidence.
    model = "model"
    #: What a person said or typed about their own desk.
    operator = "operator"


class MemoryRecord(BaseModel):
    """One remembered thing. Frozen, and every field is a string, a number or a tuple."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    kind: MemoryKind
    #: A pseudonym under §13's rules when pilot telemetry is on, `UNATTRIBUTED` otherwise.
    #: Never a principal id, never a name.
    subject: str = Field(default=UNATTRIBUTED, min_length=1)
    text: str = Field(min_length=1, max_length=MAX_MEMORY_TEXT_CHARS)
    authored_by: Authorship
    #: Timeline event keys or content hashes this record was derived from, so a reader can go
    #: back to what it was made of. Empty for something an operator simply said.
    derived_from: tuple[str, ...] = ()
    written_at_s: float = Field(ge=0.0)
    #: SHA-256 hex of bytes some other store holds. Never the bytes.
    content_hashes: tuple[str, ...] = ()

    @field_validator("content_hashes")
    @classmethod
    def _hashes_are_hashes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not _HASH_PATTERN.match(item):
                raise ValueError(
                    f"{item[:16]!r} is not a SHA-256 hex digest; a memory holds the hash of an "
                    f"image somebody else stored, never the image"
                )
        return value


class MemoryBackend(Protocol):
    """Documents in, documents out, keyed by a plain name — and `delete`.

    `delete` is what distinguishes this port from `core.verify.persistence.RecordBackend`, and
    the reason is in the module docstring: a unit's record must not be alterable, and a
    person's memory must be.
    """

    def read(self, key: str) -> bytes | None: ...

    def write(self, key: str, data: bytes) -> None: ...

    def names(self) -> tuple[str, ...]: ...

    def delete(self, key: str) -> bool: ...


class InMemoryMemories:
    """The backend every desk runs today. Durability is a named open item, not an assumption."""

    def __init__(self) -> None:
        self._documents: dict[str, bytes] = {}

    def read(self, key: str) -> bytes | None:
        return self._documents.get(key)

    def write(self, key: str, data: bytes) -> None:
        self._documents[key] = data

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._documents))

    def delete(self, key: str) -> bool:
        return self._documents.pop(key, None) is not None


class Forgotten(BaseModel):
    """What `forget` did, so a skill can say it truthfully.

    `existed` is `False` when there was nothing to forget, which is not the same as having
    forgotten something — a desk that reported success either way would be unfalsifiable.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str = Field(min_length=1)
    at_s: float = Field(ge=0.0)
    existed: bool


def event_key(event: TimelineEvent) -> str:
    """A stable name for one timeline event.

    `TimelineEvent` carries no id — it is a bounded numeric buffer, not a document store — so
    a key is derived from the fields that identify a transition. Deterministic, so a summary
    written twice from the same window names the same events both times.
    """
    subject = event.object_id or event.region_id or event.step_id or "-"
    return f"{event.kind}:{subject}:{event.at_s:.3f}"


class MemoryStore:
    """Remember, recall, forget — over a port, with nothing here that touches a disk."""

    def __init__(self, backend: MemoryBackend, *, subject: str = UNATTRIBUTED) -> None:
        self._backend = backend
        self._subject = subject

    @property
    def subject(self) -> str:
        return self._subject

    def remember(self, record: MemoryRecord) -> MemoryRecord:
        self._backend.write(_key(record.id), record.model_dump_json().encode("utf-8"))
        return record

    def all(self) -> tuple[MemoryRecord, ...]:
        """Every record the backend holds, newest first. Unreadable bytes are skipped."""
        records: list[MemoryRecord] = []
        for name in self._backend.names():
            if not name.endswith(_SUFFIX):
                continue
            data = self._backend.read(name)
            if data is None:
                continue
            try:
                records.append(MemoryRecord.model_validate_json(data))
            except ValueError:
                # A document this store cannot read is not a memory. Skipped rather than
                # raised: one corrupt line must not make a desk unable to remember anything.
                continue
        return tuple(sorted(records, key=lambda item: -item.written_at_s))

    def recall(
        self,
        query: str = "",
        *,
        limit: int = 8,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """Records whose text contains `query`, newest first, at most `limit` of them.

        Substring matching, deliberately: an embedding search is a provider, and a provider in
        `core/` would make remembering something depend on a model being reachable.
        """
        needle = query.strip().lower()
        matched = [
            record
            for record in self.all()
            if (kind is None or record.kind is kind) and (not needle or needle in record.text.lower())
        ]
        return tuple(matched[: max(0, limit)])

    def forget(self, record_id: str, *, at_s: float) -> Forgotten:
        """Remove one record. There is no tombstone: a forgotten memory leaves nothing."""
        existed = self._backend.delete(_key(record_id))
        return Forgotten(record_id=record_id, at_s=at_s, existed=existed)

    def summarise_timeline(
        self,
        events: Sequence[TimelineEvent],
        *,
        now_s: float,
        record_id: str | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """Turn a window of timeline events into at most one episodic record.

        Reads the events; writes a record. The timeline is untouched — this module holds no
        reference to a `Timeline` and cannot append to one.
        """
        if not events:
            # No events is no memory. A record saying "nothing happened" would be a claim
            # about a window this function was never shown.
            return ()
        counts: dict[EventKind, int] = {}
        for event in events:
            counts[event.kind] = counts.get(event.kind, 0) + 1
        phrases = ", ".join(f"{count}× {kind}" for kind, count in sorted(counts.items()))
        span = events[-1].at_s - events[0].at_s
        record = MemoryRecord(
            id=record_id or f"episode-{events[0].at_s:.3f}-{events[-1].at_s:.3f}",
            kind=MemoryKind.episodic,
            subject=self._subject,
            text=f"Over {span:.1f}s at this bench: {phrases}.",
            authored_by=Authorship.summariser,
            derived_from=tuple(event_key(event) for event in events),
            written_at_s=now_s,
        )
        return (self.remember(record),)


def _key(record_id: str) -> str:
    return f"{record_id}{_SUFFIX}"


__all__ = [
    "MAX_MEMORY_TEXT_CHARS",
    "UNATTRIBUTED",
    "Authorship",
    "Forgotten",
    "InMemoryMemories",
    "MemoryBackend",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "event_key",
]
