"""Reference images, addressed by what they contain.

A work instruction that cannot show the photo from the paper SOP it replaces will not replace
it. So a step may name images — and the bytes never travel with the document: a procedure
holds an image *id*, the image holds a *content hash*, and the hash is what everything else
carries. Procedures stay diffable, reviewable and small, and two operators can prove they saw
the same photograph.

**Validated and re-encoded on ingest.** Whatever a customer's authoring tool produces, what
reaches the renderer is a normalised PNG within `MAX_IMAGE_PX` and `MAX_IMAGE_BYTES`. An
unusual input format, a 40-megapixel phone photo and a renamed text file are all caught here,
where the answer can be a named refusal rather than a blank panel mid-procedure.

**The hash is of the re-encoded bytes**, not of the input. Two uploads of the same photograph
in different formats are the same image, and nothing downstream can be handed bytes whose hash
it cannot verify.

**Where the bytes live is not this module's business.** `core/` does no I/O (CLAUDE.md), and
nothing writes to the host except through `DoGateway` and its brokers — an image store that
opened a file here would break both rules at once. So `ContentStore` is written against a
`ContentBackend` port and ships with the in-memory implementation the suite uses. A
filesystem backend is deliberately absent: no caller ingests an image on this desk yet, and
when one exists it belongs at the edge, over `core.do.brokers.files`, on a session's
authority. This is recorded in the Stage 5 plan's revision block and its carry-forward.

**Delivery.** The renderer puts `CONTENT_URL_PREFIX + hash` in a `background-image`, so the
browser fetches bytes by hash and decides nothing. That prefix and the route that serves it
(Task 8) must change together.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_PX = (2048, 2048)

# Kept in step with `apps/spatial_server/routes/guidance.py` (Stage 5 Task 8). A hash is the
# whole path segment: nothing a customer authored ever becomes part of a URL.
CONTENT_URL_PREFIX = "/api/guidance/content/"

# What a step's photograph is allowed to occupy on the desk, before aspect ratio. Larger than
# the instruction panel is not more legible — it is just further from the operator's hands.
REFERENCE_IMAGE_MM = (120.0, 90.0)


class ImageRejected(ValueError):
    """An image that will not be stored, with the reason named."""


class NotAnImage(ImageRejected):
    """Bytes OpenCV cannot decode. A renamed text file, or a truncated upload."""


class ImageTooLarge(ImageRejected):
    """Beyond `MAX_IMAGE_PX` or `MAX_IMAGE_BYTES`, with the measured size named."""


@dataclass(frozen=True)
class ReferenceImage:
    """A photograph a step may show. There is no path field, deliberately.

    `caption` is what the desk falls back to when the bytes are not there. A photo that
    cannot be shown must not stop a running unit, and "check the paper copy, figure 4" is a
    usable instruction where an empty rectangle is not.
    """

    id: str
    content_hash: str
    size_px: tuple[int, int]
    caption: str


class ContentBackend(Protocol):
    """Bytes in, bytes out, keyed by hash. Deliberately not a filesystem."""

    def read(self, content_hash: str) -> bytes | None: ...

    def write(self, content_hash: str, data: bytes) -> None: ...

    def has(self, content_hash: str) -> bool: ...


class InMemoryContent:
    """The only backend that exists today. See this module's docstring for why."""

    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    def read(self, content_hash: str) -> bytes | None:
        return self._blobs.get(content_hash)

    def write(self, content_hash: str, data: bytes) -> None:
        self._blobs[content_hash] = data

    def has(self, content_hash: str) -> bool:
        return content_hash in self._blobs


def _decode(data: bytes) -> NDArray[np.uint8]:
    if not data:
        raise NotAnImage("the upload is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageTooLarge(
            f"the upload is {len(data)} bytes, over the {MAX_IMAGE_BYTES}-byte limit"
        )
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise NotAnImage(f"OpenCV cannot decode these {len(data)} bytes as an image")
    return np.asarray(decoded, dtype=np.uint8)


class ContentStore:
    """Validates, re-encodes and addresses reference images."""

    def __init__(self, backend: ContentBackend | None = None) -> None:
        self._backend: ContentBackend = InMemoryContent() if backend is None else backend

    def put(self, data: bytes) -> str:
        """Validate and store, returning the hash of the *re-encoded* bytes."""
        image = _decode(data)
        height, width = image.shape[:2]
        if width > MAX_IMAGE_PX[0] or height > MAX_IMAGE_PX[1]:
            raise ImageTooLarge(
                f"the image is {width}x{height} px, over the "
                f"{MAX_IMAGE_PX[0]}x{MAX_IMAGE_PX[1]} px limit"
            )
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise NotAnImage(f"the {width}x{height} image could not be re-encoded as PNG")
        payload = bytes(encoded.tobytes())
        content_hash = hashlib.sha256(payload).hexdigest()
        self._backend.write(content_hash, payload)
        return content_hash

    def get(self, content_hash: str) -> bytes:
        payload = self._backend.read(content_hash)
        if payload is None:
            raise KeyError(f"no content stored for {content_hash!r}")
        return payload

    def has(self, content_hash: str) -> bool:
        return self._backend.has(content_hash)

    def size_px(self, content_hash: str) -> tuple[int, int]:
        """The stored image's dimensions, read back from the stored bytes."""
        image = _decode(self.get(content_hash))
        height, width = image.shape[:2]
        return (int(width), int(height))

    def reference(self, image_id: str, data: bytes, caption: str) -> ReferenceImage:
        """Ingest one image and describe it. The caption is authored, not derived."""
        content_hash = self.put(data)
        return ReferenceImage(
            id=image_id,
            content_hash=content_hash,
            size_px=self.size_px(content_hash),
            caption=caption,
        )


def content_url(content_hash: str) -> str:
    return f"{CONTENT_URL_PREFIX}{content_hash}"


def fitted_size_mm(size_px: tuple[int, int], box_mm: tuple[float, float]) -> tuple[float, float]:
    """The largest rectangle with the image's aspect ratio that fits in `box_mm`.

    Fitting server-side rather than leaving it to `background-size` means the element's own
    bounds are the picture's bounds, so placement reasons about the space the photograph
    actually occupies instead of a box with empty margins inside it.
    """
    width_px, height_px = size_px
    if width_px <= 0 or height_px <= 0:
        return box_mm
    scale = min(box_mm[0] / width_px, box_mm[1] / height_px)
    return (width_px * scale, height_px * scale)


EMPTY_IMAGES: Mapping[str, ReferenceImage] = MappingProxyType({})
