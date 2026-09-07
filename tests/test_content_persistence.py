"""Bytes that outlive the process: the durable `ContentBackend`, and what it refuses.

Stage 5 shipped one implementation of `core.guidance.content.ContentBackend` and said so out
loud: a reference photograph and, from Stage 5.5, an evidence crop lived only as long as the
server. `apps/spatial_server/content_runtime.py` is the second implementation, and everything
here is about the three claims it makes.

**A restart is the test, not a filename.** Nothing below asserts a path. Every persistence
assertion is two stores over the same root — the second built exactly the way the server builds
one — and the paired negative is the same two stores with the setting off, where the second sees
nothing. So a change that quietly stopped writing fails, and so does one that quietly started.

**A content hash is the only name a blob can have.** `write` refuses anything that is not 64
lowercase hex characters, and the refusal is asserted alongside the directory staying empty:
"it raised" and "it wrote nothing" are two facts, and a validation that raised after creating
the file would satisfy only the first.

**A customer's photograph and a crop the desk kept are not one namespace.** Two stores, two
directories, and each is asserted not to see the other's hash — with both hashes asserted
present in their own store, so the isolation cannot pass by both stores being empty.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from apps.spatial_server.content_runtime import (
    CONTENT_SUFFIX,
    EVIDENCE_DIR,
    REFERENCE_DIR,
    BrokeredContent,
    content_backend,
    evidence_store,
    guidance_content_store,
    is_content_hash,
)
from core.config import settings
from core.do.brokers.files import FileBroker
from core.guidance.content import InMemoryContent
from core.world.timeline import EventKind, TimelineEvent

#: A hash-shaped string that never names anything stored here, and its uppercase twin.
ABSENT = "0" * 64
SHOUTED = "A" * 64


def photograph() -> bytes:
    """A small PNG `ContentStore.put` will accept: 8x6, three channels, not uniform."""
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[2:4, 3:6] = 200
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return bytes(encoded.tobytes())


def crop() -> NDArray[np.uint8]:
    """A different picture, so its hash differs from the photograph's."""
    image = np.full((5, 5, 3), 40, dtype=np.uint8)
    image[0, 0] = 255
    return image


@pytest.fixture
def durable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A desk told to keep bytes, under a root this test owns."""
    root = tmp_path / "content"
    monkeypatch.setattr(settings, "content_persistence_enabled", True)
    monkeypatch.setattr(settings, "content_root", root)
    return root


@pytest.fixture
def forgetful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The default desk: the setting off, with a root it would have used."""
    root = tmp_path / "content"
    monkeypatch.setattr(settings, "content_persistence_enabled", False)
    monkeypatch.setattr(settings, "content_root", root)
    return root


def blobs(root: Path, kind: str) -> list[str]:
    directory = root / kind
    if not directory.exists():
        return []
    return sorted(entry.name for entry in directory.iterdir())


# --- the setting -----------------------------------------------------------------------


def test_the_setting_is_off_and_chooses_the_backend(forgetful: Path, durable: Path) -> None:
    """Both branches of the one decision, and the default is the one Stage 5 shipped."""
    # `durable` runs second, so read the default off a fresh `Settings` rather than the patched
    # singleton: what is asserted is what a desk nobody configured does.
    from core.config import Settings

    assert Settings().content_persistence_enabled is False
    assert Settings().content_root == Path("configs/content")

    assert isinstance(content_backend(REFERENCE_DIR), BrokeredContent)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "content_persistence_enabled", False)
        assert isinstance(content_backend(EVIDENCE_DIR), InMemoryContent)


def test_a_desk_that_keeps_nothing_forgets_a_photograph(forgetful: Path) -> None:
    """The paired negative for every persistence test below: no root, and nothing found."""
    store = guidance_content_store()
    content_hash = store.put(photograph())
    # The store that ingested it can still serve it, so this is about durability rather than
    # about an ingest that failed.
    assert store.has(content_hash) is True
    assert len(store.get(content_hash)) > 0

    assert guidance_content_store().has(content_hash) is False
    assert not forgetful.exists()


# --- surviving a restart ---------------------------------------------------------------


def test_a_photograph_survives_a_restart(durable: Path) -> None:
    """The second store is built the way the server builds one, and finds the same bytes."""
    before = guidance_content_store()
    content_hash = before.put(photograph())
    assert is_content_hash(content_hash)

    after = guidance_content_store()
    assert after.has(content_hash) is True
    assert after.get(content_hash) == before.get(content_hash)
    assert after.size_px(content_hash) == (8, 6)

    # Exactly one blob, named by its hash and nothing else. Both halves: a store that wrote two
    # files per blob, or none, would fail here.
    assert blobs(durable, REFERENCE_DIR) == [f"{content_hash}{CONTENT_SUFFIX}"]


def test_an_evidence_crop_survives_a_restart(durable: Path) -> None:
    """`EvidenceStore` over the same backend, and its dimensions come back with it."""
    before = evidence_store()
    ref = before.store(crop(), "observation_crop", 4.0)
    assert (ref.width, ref.height) == (5, 5)
    assert ref.bytes_len > 0

    after = evidence_store()
    assert after.exists(ref.hash) is True
    assert after.load(ref) == before.load(ref)
    assert blobs(durable, EVIDENCE_DIR) == [f"{ref.hash}{CONTENT_SUFFIX}"]


def test_a_timeline_window_is_kept_and_is_not_called_a_png(durable: Path) -> None:
    """The one evidence kind that is not an image, under the same suffix and readable."""
    events = (
        TimelineEvent(kind=EventKind.step_started, at_s=1.0, step_id="s1"),
        TimelineEvent(kind=EventKind.hand_left, at_s=2.0),
    )
    ref = evidence_store().store_window(events, 3.0)
    assert ref.event_count == 2
    assert (ref.width, ref.height) == (None, None)

    kept = evidence_store().load(ref)
    assert kept.startswith(b"[") and b"step_started" in kept
    # Not PNG, which is why the suffix does not say PNG.
    assert not kept.startswith(b"\x89PNG")
    assert blobs(durable, EVIDENCE_DIR) == [f"{ref.hash}{CONTENT_SUFFIX}"]


def test_a_photograph_and_a_crop_are_two_namespaces(durable: Path) -> None:
    """Neither store can see the other's hash, and each can see its own."""
    photo_hash = guidance_content_store().put(photograph())
    crop_ref = evidence_store().store(crop(), "full_frame", 1.0)
    assert photo_hash != crop_ref.hash

    reference = guidance_content_store()
    evidence = evidence_store()
    assert reference.has(photo_hash) is True
    assert evidence.exists(crop_ref.hash) is True
    assert reference.has(crop_ref.hash) is False
    assert evidence.exists(photo_hash) is False

    assert blobs(durable, REFERENCE_DIR) == [f"{photo_hash}{CONTENT_SUFFIX}"]
    assert blobs(durable, EVIDENCE_DIR) == [f"{crop_ref.hash}{CONTENT_SUFFIX}"]


# --- what a hash may be ----------------------------------------------------------------


def test_only_a_hash_becomes_a_filename(tmp_path: Path) -> None:
    """A write refuses, and refuses *before* creating anything."""
    root = tmp_path / "reference"
    backend = BrokeredContent(FileBroker(root))
    for name in ("../../etc/passwd", "", "photo.png", ABSENT[:63], ABSENT + "0", SHOUTED):
        with pytest.raises(ValueError, match="not a content hash"):
            backend.write(name, b"bytes")
        assert backend.read(name) is None
        assert backend.has(name) is False
    assert blobs(tmp_path, "reference") == []

    # The paired positive over the same backend: a real hash is written, found and read back.
    payload = photograph()
    import hashlib

    real = hashlib.sha256(payload).hexdigest()
    backend.write(real, payload)
    assert backend.has(real) is True
    assert backend.read(real) == payload
    assert blobs(tmp_path, "reference") == [f"{real}{CONTENT_SUFFIX}"]


def test_is_content_hash_is_the_gate_and_not_a_guess() -> None:
    """Length and alphabet, both directions."""
    assert is_content_hash(ABSENT) is True
    assert is_content_hash("a" * 64) is True
    for value in ("", "a" * 63, "a" * 65, SHOUTED, "g" * 64, "a" * 63 + "/"):
        assert is_content_hash(value) is False


def test_writing_the_same_hash_twice_keeps_one_blob(tmp_path: Path) -> None:
    """Content-addressed, so a second write is idempotence — and it goes through the handle."""
    import hashlib

    payload = photograph()
    content_hash = hashlib.sha256(payload).hexdigest()
    backend = BrokeredContent(FileBroker(tmp_path / "evidence"))
    backend.write(content_hash, payload)
    backend.write(content_hash, payload)
    assert blobs(tmp_path, "evidence") == [f"{content_hash}{CONTENT_SUFFIX}"]
    assert backend.read(content_hash) == payload


def test_a_blob_another_process_wrote_is_readable(tmp_path: Path) -> None:
    """The listing is re-read on every lookup, so a store is not a cache of its own writes."""
    root = tmp_path / "evidence"
    backend = BrokeredContent(FileBroker(root))
    assert backend.has(ABSENT) is False

    root.mkdir(parents=True, exist_ok=True)  # `has` above already listed it
    (root / f"{ABSENT}{CONTENT_SUFFIX}").write_bytes(b"written elsewhere")
    assert backend.has(ABSENT) is True
    assert backend.read(ABSENT) == b"written elsewhere"
