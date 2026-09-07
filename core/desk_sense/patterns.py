"""Projector calibration patterns.

Each blob blinks on its own balanced binary code rather than simply appearing.
Detection then correlates the observed brightness at a candidate location against
the known code, so only light that came from *our projector* correlates. A window
reflection, a ceiling lamp or a phone screen on the desk does not blink in our
sequence and is rejected — which is what makes calibration work in a lit factory
instead of only in a dark room. (Spec §4.5.)
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from numpy.typing import NDArray

BLOB_GRID_COLS = 7
BLOB_GRID_ROWS = 5
CODE_LENGTH = 12
DEFAULT_MARGIN_FRAC = 0.08
DEFAULT_BLOB_RADIUS_PX = 9

BLOB_COUNT = BLOB_GRID_COLS * BLOB_GRID_ROWS


def blob_grid(
    projector_size: tuple[int, int],
    *,
    margin_frac: float = DEFAULT_MARGIN_FRAC,
) -> tuple[tuple[float, float], ...]:
    width, height = projector_size
    if width <= 0 or height <= 0:
        raise ValueError("projector_size must be positive")
    if not 0.0 <= margin_frac < 0.5:
        raise ValueError("margin_frac must be in [0, 0.5)")
    xs = np.linspace(width * margin_frac, width * (1.0 - margin_frac), BLOB_GRID_COLS)
    ys = np.linspace(height * margin_frac, height * (1.0 - margin_frac), BLOB_GRID_ROWS)
    return tuple((float(x), float(y)) for y in ys for x in xs)


# Two balanced codes this far apart correlate at (length - 2*distance) / length once
# centred: distance 4 over length 12 gives 0.33, comfortably under decode's
# MIN_CORRELATION of 0.55. The plan's original stride-through-combinations selection
# left some pairs only 2 apart, which correlates at 0.67 — above the threshold, so a
# blob the camera could not see was answered by its neighbour's light. This is the
# separation the whole decoder rests on; `tests/test_stage2_patterns.py` pins it.
MIN_CODE_DISTANCE = 4


def balanced_codes(length: int) -> tuple[tuple[int, ...], ...]:
    """All balanced codes of the given length, deterministically ordered.

    Balanced (equal ones and zeros) means every blob contributes the same total
    light, so correlation is not biased by duty cycle.
    """
    ones = length // 2
    codes: list[tuple[int, ...]] = []
    for positions in combinations(range(length), ones):
        code = [0] * length
        for position in positions:
            code[position] = 1
        codes.append(tuple(code))
    return tuple(codes)


def _hamming(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    return sum(a != b for a, b in zip(left, right, strict=True))


def _select_codes(length: int, count: int) -> tuple[tuple[int, ...], ...]:
    """Greedily pick `count` balanced codes that stay far apart.

    First-fit greedy over the combinatorial order is deterministic and, for the
    35 blobs of a 12-step sequence, fills the set at distance 4 exactly. If a
    caller asks for more codes than the distance allows, the requirement relaxes
    by two at a time rather than silently returning a short list — a shorter grid
    is a calibration that cannot fit a homography.
    """
    pool = balanced_codes(length)
    for minimum in range(MIN_CODE_DISTANCE, 1, -2):
        selected: list[tuple[int, ...]] = []
        for candidate in pool:
            if all(_hamming(candidate, chosen) >= minimum for chosen in selected):
                selected.append(candidate)
            if len(selected) == count:
                return tuple(selected)
    raise ValueError(f"cannot select {count} distinct balanced codes of length {length}")


_CODES = _select_codes(CODE_LENGTH, BLOB_COUNT)


def temporal_code(index: int, length: int = CODE_LENGTH) -> tuple[int, ...]:
    codes = _CODES if length == CODE_LENGTH else _select_codes(length, BLOB_COUNT)
    if not 0 <= index < len(codes):
        raise ValueError(f"code index {index} out of range")
    return codes[index]


def _render(
    projector_size: tuple[int, int],
    centres: Sequence[tuple[float, float]],
    codes: Sequence[Sequence[int]],
    step: int,
    blob_radius_px: int,
) -> NDArray[np.uint8]:
    width, height = projector_size
    frame: NDArray[np.uint8] = np.zeros((height, width), dtype=np.uint8)
    for (x, y), code in zip(centres, codes, strict=True):
        if code[step % len(code)]:
            cv2.circle(frame, (round(x), round(y)), blob_radius_px, 255, -1)
    return frame


def pattern_frame(
    projector_size: tuple[int, int],
    step: int,
    *,
    blob_radius_px: int = DEFAULT_BLOB_RADIUS_PX,
    margin_frac: float = DEFAULT_MARGIN_FRAC,
) -> NDArray[np.uint8]:
    centres = blob_grid(projector_size, margin_frac=margin_frac)
    codes = [temporal_code(index) for index in range(len(centres))]
    return _render(projector_size, centres, codes, step, blob_radius_px)


@dataclass(frozen=True)
class PatternSequence:
    projector_size: tuple[int, int]
    blob_centres: tuple[tuple[float, float], ...]
    codes: tuple[tuple[int, ...], ...]
    blob_radius_px: int = DEFAULT_BLOB_RADIUS_PX

    @property
    def length(self) -> int:
        return len(self.codes[0])

    def frames(self) -> Iterator[NDArray[np.uint8]]:
        """Render this sequence's own blobs and codes.

        A sequence carrying a subset of the grid, or shorter codes, must project
        exactly what the decoder will look for. Deferring to the module-level
        `pattern_frame` would silently draw the full 35-blob pattern instead, and the
        drift probe would then correlate the wrong light against the wrong code.
        """
        for step in range(self.length):
            yield _render(
                self.projector_size, self.blob_centres, self.codes, step, self.blob_radius_px
            )


def build_sequence(projector_size: tuple[int, int]) -> PatternSequence:
    centres = blob_grid(projector_size)
    return PatternSequence(
        projector_size=projector_size,
        blob_centres=centres,
        codes=tuple(temporal_code(index) for index in range(len(centres))),
    )
