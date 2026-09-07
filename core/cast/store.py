"""A pane's current picture, addressed by the hash of its bytes and forgotten shortly after.

Three decisions, and the third is the one that matters:

**Down to what the desk can show, never up.** A 3840 x 2160 window inside a 300 mm pane is
sent at the pane's projected pixel size — about 900 px across — because the extra 3000 columns are
detail the projector cannot resolve and bytes the transport has to carry ten times a second.
Upscaling is refused rather than done: a 200 px window blown up to 900 does not become more
readable, it becomes a blurry 900 px window costing five times as much.

**A byte-identical frame is a no-op.** The hash is of the encoded PNG, so a window nobody is typing
in produces the same address every time and the scene element does not change — which is what makes
a static cast pane cost nothing at all, rather than one scene update per grab.

**This store is bounded and forgets, and that is the opposite of `core.guidance.ContentStore`.**
That store may never delete, because a reference image is what an operator can prove they saw.
A cast frame is the opposite kind of thing: it is superseded ten times a second, it is nobody's
evidence, and it is a photograph of a customer's screen — mail, a password field, whatever was
open. Retaining those would be a slow memory leak whose contents are the worst thing in the
building to retain. So this holds `RETAINED_PER_PANE` frames per pane and drops the rest, and it
holds them in memory rather than over a `ContentBackend`: the one backend that exists cannot
delete, and a store that had to grow forever is not the store for this.

`RETAINED_PER_PANE` is 2 rather than 1 because the browser fetches by hash *after* the diff
arrives, so the frame it is asking for may already have been replaced by the next grab.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import cv2
import numpy as np
from numpy.typing import NDArray

from core.cast.pane import MAX_PANES, TooManyPanes

#: How many past frames of one pane stay fetchable. See the module docstring.
RETAINED_PER_PANE = 2

#: What one encoded pane frame may weigh. A frame over this is a sign the target size was wrong,
#: and the store says so rather than putting it on the wire.
MAX_FRAME_BYTES = 512 * 1024


class FrameTooLarge(ValueError):
    """An encoded frame beyond `MAX_FRAME_BYTES`, with the measured size named."""


def downscale(image: NDArray[np.uint8], target_px: tuple[int, int]) -> NDArray[np.uint8]:
    """`image` at no more than `target_px`, keeping its aspect ratio. Never enlarged."""
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError(f"a frame cannot be {width}x{height} px")
    factor = min(target_px[0] / width, target_px[1] / height, 1.0)
    if factor >= 1.0:
        return image
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    # `INTER_AREA` because this is always a reduction, and it is the only interpolation that
    # averages the pixels being discarded — text in a cast window survives it where the default
    # bilinear filter drops whole strokes.
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def encode(image: NDArray[np.uint8]) -> tuple[str, bytes]:
    """PNG bytes and the SHA-256 of *those* bytes, so nothing downstream holds an unverifiable hash."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        height, width = image.shape[:2]
        raise ValueError(f"the {width}x{height} frame could not be encoded as PNG")
    payload = bytes(encoded.tobytes())
    if len(payload) > MAX_FRAME_BYTES:
        raise FrameTooLarge(
            f"the encoded frame is {len(payload)} bytes, over the {MAX_FRAME_BYTES}-byte limit"
        )
    return (hashlib.sha256(payload).hexdigest(), payload)


class PaneImageStore:
    """The frames panes are currently showing, and the one before each, addressed by hash."""

    def __init__(self, *, max_panes: int = MAX_PANES, retained: int = RETAINED_PER_PANE) -> None:
        if max_panes < 1 or retained < 1:
            raise ValueError("a store holds at least one frame of at least one pane")
        self._max_panes = max_panes
        self._retained = retained
        self._current: dict[str, str] = {}
        # Insertion-ordered so the oldest frame is the one dropped, and keyed by hash so two panes
        # showing an identical frame — two empty terminals, say — share one blob.
        self._blobs: OrderedDict[str, bytes] = OrderedDict()

    @property
    def panes(self) -> int:
        return len(self._current)

    def put(self, pane_id: str, image: NDArray[np.uint8], target_px: tuple[int, int]) -> str:
        """Store one frame of one pane at no more than `target_px`, returning its hash."""
        if pane_id not in self._current and len(self._current) >= self._max_panes:
            raise TooManyPanes(
                f"this store holds {self._max_panes} panes and pane {pane_id!r} would be another"
            )
        content_hash, payload = encode(downscale(image, target_px))
        self._current[pane_id] = content_hash
        # Re-inserted rather than left where it was: a frame a pane is *still showing* must not be
        # the oldest thing in the store just because it has not changed for a minute.
        self._blobs.pop(content_hash, None)
        self._blobs[content_hash] = payload
        self._trim()
        return content_hash

    def get(self, content_hash: str) -> bytes:
        payload = self._blobs.get(content_hash)
        if payload is None:
            raise KeyError(f"no pane frame is stored for {content_hash!r}")
        return payload

    def has(self, content_hash: str) -> bool:
        return content_hash in self._blobs

    def hash_for(self, pane_id: str) -> str | None:
        return self._current.get(pane_id)

    def evict(self, pane_id: str) -> None:
        """Forget a closed pane. Its bytes go with it unless another pane shows the same frame."""
        gone = self._current.pop(pane_id, None)
        if gone is not None and gone not in self._current.values():
            self._blobs.pop(gone, None)

    def _trim(self) -> None:
        """Drop the oldest frames past the bound, oldest first, never one a pane is showing.

        The bound yields rather than blanking a live pane — `keep` is at least `max_panes`, so
        there is always room for every pane's current frame.
        """
        keep = self._max_panes * self._retained
        shown = set(self._current.values())
        for content_hash in list(self._blobs):
            if len(self._blobs) <= keep:
                return
            if content_hash in shown:
                continue
            self._blobs.pop(content_hash, None)


__all__ = [
    "MAX_FRAME_BYTES",
    "RETAINED_PER_PANE",
    "FrameTooLarge",
    "PaneImageStore",
    "downscale",
    "encode",
]
