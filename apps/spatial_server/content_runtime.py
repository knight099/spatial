"""Where a reference photograph and an evidence crop live after a restart.

Until now they did not. `core.guidance.content.ContentBackend` shipped exactly one
implementation, `InMemoryContent`, so a photograph from the paper SOP and the crop a verdict
rested on both survived only as long as the process — Stage 5 carry-forward item 6, and Stage
5.5's for evidence. This module is the other implementation, and it is here rather than in
`core/` for the reason that carry-forward states: **`core/` does no I/O**, and a filesystem
backend inside the package that decides whether a unit may ship would break that rule and put a
path in a package whose whole point is that there is not one.

Four things are deliberate.

- **Bytes are kept through `core.do.brokers.files.FileBroker`, not through `Path`.** Nothing
  here resolves a location, joins a directory or opens a file: the broker does, and it is the
  one object in this system that knows where files are. What that buys is not tidiness — it is
  that a content hash cannot become a route. `write` refuses anything that is not 64 lowercase
  hex characters, and `FileBroker._bare_name` refuses a name that is not bare, so a traversal
  is two independent refusals away rather than one validation away.

- **This is the desk's own bookkeeping, and it is not a skill.** `DoGateway` governs actions
  taken on somebody's authority; an evidence crop is written *by* the desk to substantiate a
  verdict the desk reached, in the same sense that `AuditLog` and
  `core.telemetry.pilot.MetricsSink` are written by the desk and reach the disk at the edge
  with no gateway between them. So the broker here is the desk's, over `content_root`, and it
  is **not** the gateway's `files` broker: a `files.read` handle must not resolve to a
  station's evidence, and a session must not be able to delete it.

  What has *not* changed is customer-authored ingest: `ContentStore.put` validates and
  re-encodes an image somebody handed the desk, that is an action on a caller's authority, and
  `tests/test_stage5_architecture.py` still asserts nothing under `apps/spatial_server/` calls
  it. This module offers a place to put bytes; it never decides that some arrived.

- **Two roots, not one.** A customer's photograph and a crop the desk kept are both
  content-addressed, and sharing a directory would dedupe them into one namespace where an
  auditor could no longer tell which was which. `REFERENCE_DIR` and `EVIDENCE_DIR` are the
  answer, under one `content_root`.

- **Off by default.** Retention is the customer's decision, which is why `EvidenceStore` has no
  `delete` and why this is a setting rather than the default. With
  `content_persistence_enabled` off, both builders return the in-memory backend and the desk
  behaves exactly as it did — a restart serves `404` for every hash and the renderer falls back
  to the caption.

`.content`, not `.png`, is the suffix: `EvidenceStore.store_window` keeps the canonical JSON of
a timeline window under the same backend, and a filename claiming PNG would mislabel it.
"""

from __future__ import annotations

from core.config import settings
from core.do.brokers.files import FileBroker
from core.guidance.content import ContentBackend, ContentStore, InMemoryContent
from core.verify.evidence import EvidenceStore

#: What a stored blob's filename ends in. See the module docstring for why it is not `.png`.
CONTENT_SUFFIX = ".content"

#: The two directories under `content_root`. A customer's photograph is not an evidence crop.
REFERENCE_DIR = "reference"
EVIDENCE_DIR = "evidence"

#: The session id the desk's own broker mints handles under. A `FileBroker` scopes handles per
#: session so that one session's handle is worthless in another; this broker has exactly one
#: user — the station — so one constant is the whole of that dimension. It is not a principal
#: and it authorises nothing: no token, capability or role is read here, because writing the
#: bytes a verdict rests on is not an action taken on anybody's authority.
STATION_SESSION = "station-content"

_HASH_CHARS = frozenset("0123456789abcdef")
_HASH_LEN = 64


def is_content_hash(value: str) -> bool:
    """Whether this is a SHA-256 digest as `hashlib.hexdigest` writes one.

    The single gate between a caller's string and a filename. Lowercase hex only: an uppercase
    digest would be the same content under a second name on a case-insensitive filesystem and a
    different one on a case-sensitive one, which is two answers to "have we already got this".
    """
    return len(value) == _HASH_LEN and all(char in _HASH_CHARS for char in value)


class BrokeredContent:
    """A `ContentBackend` over one `FileBroker`. Holds no path, and mints no name it did not check.

    A read of a hash nobody stored is `None` and a `has` of one is `False` — the same answers
    `InMemoryContent` gives, so a caller cannot tell a cold store from a missing blob and does
    not have to. A *write* of something that is not a hash raises: inventing a filename for it
    would put a caller's string in a directory listing, and there is no honest name to use.
    """

    def __init__(self, broker: FileBroker) -> None:
        self._broker = broker

    def read(self, content_hash: str) -> bytes | None:
        if not is_content_hash(content_hash):
            return None
        handle_id = self._handle_id(content_hash)
        if handle_id is None:
            return None
        return self._broker.read(STATION_SESSION, handle_id)

    def write(self, content_hash: str, data: bytes) -> None:
        if not is_content_hash(content_hash):
            raise ValueError(
                f"{content_hash!r} is not a content hash, so there is no name to store it under"
            )
        handle_id = self._handle_id(content_hash)
        if handle_id is None:
            self._broker.create(STATION_SESSION, _name_for(content_hash), data)
            return
        # Content-addressed, so the same hash is the same bytes: an overwrite is idempotence
        # rather than an edit, and the broker's size bound applies either way.
        self._broker.write(STATION_SESSION, handle_id, data)

    def has(self, content_hash: str) -> bool:
        return is_content_hash(content_hash) and self._handle_id(content_hash) is not None

    def _handle_id(self, content_hash: str) -> str | None:
        """The handle for this hash, minted fresh from what is actually in the root.

        `surface` re-lists rather than trusting a remembered handle, the way
        `core.verify.persistence.BrokeredRecords` does: a blob another process wrote is
        readable, and a blob deleted underneath us stops being.
        """
        name = _name_for(content_hash)
        for handle in self._broker.surface(STATION_SESSION):
            if handle.display_name == name:
                return handle.id
        return None


def _name_for(content_hash: str) -> str:
    return f"{content_hash}{CONTENT_SUFFIX}"


def content_backend(kind: str) -> ContentBackend:
    """The backend for one kind of content: durable if this desk was told to keep bytes.

    `kind` is `REFERENCE_DIR` or `EVIDENCE_DIR`, and it is a directory name rather than a path
    for the same reason everything else here is: the only place a location is assembled is the
    broker's root, and it is assembled from a setting and a constant.
    """
    if not settings.content_persistence_enabled:
        return InMemoryContent()
    return BrokeredContent(FileBroker(settings.content_root / kind))


def guidance_content_store() -> ContentStore:
    """What `GuidanceRuntime.content` is built from."""
    return ContentStore(content_backend(REFERENCE_DIR))


def evidence_store() -> EvidenceStore:
    """What `VerifyRuntime.evidence` is built from."""
    return EvidenceStore(content_backend(EVIDENCE_DIR))


__all__ = [
    "CONTENT_SUFFIX",
    "EVIDENCE_DIR",
    "REFERENCE_DIR",
    "STATION_SESSION",
    "BrokeredContent",
    "content_backend",
    "evidence_store",
    "guidance_content_store",
    "is_content_hash",
]
