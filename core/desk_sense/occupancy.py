"""What is physically on the desk.

Compares current albedo against a clear-desk reference — on *normalized* imagery
only, so our own projected UI cannot masquerade as a coffee cup (spec §4.4, §4.6).

Two conservative rules shape the behaviour:

- Hysteresis. Reserving takes about a second of persistent evidence; releasing
  takes about two. Layout that flickers with every passing shadow is worse than
  layout that is slightly stale.
- Hands are excluded. A hand reaching across the desk is not clutter, so cells
  under a hand go `unknown` and their timers freeze rather than accumulating
  evidence for occupancy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.models import Occupancy, SurfaceRegion
from core.desk_sense.normalize import NormalizedFrame
from core.interaction.models import HandState

RESERVE_AFTER_S = 1.0
RELEASE_AFTER_S = 2.0
ALBEDO_DELTA = 0.18
MIN_RELIABLE_FRAC = 0.5
HAND_RADIUS_M = 0.09

# The joints a hand-masking radius should be anchored to. `HandState` has no "palm"
# landmark — the palm is a separate `palm_position_2d` field — so the wrist and the
# middle knuckle stand in for the body of the hand, with the fingertip for the reach.
HAND_MASK_JOINTS = ("wrist", "middle_mcp", "index_tip", "thumb_tip")


class _Cell:
    __slots__ = ("clear_since_s", "evidence_since_s", "occupancy")

    def __init__(self) -> None:
        self.occupancy: Occupancy = Occupancy.unknown
        self.evidence_since_s: float | None = None
        self.clear_since_s: float | None = None


class OccupancyGrid:
    def __init__(
        self,
        calibration: PlanarCalibration,
        desk_size_m: tuple[float, float],
        *,
        cols: int = 8,
        rows: int = 5,
        reserve_after_s: float = RESERVE_AFTER_S,
        release_after_s: float = RELEASE_AFTER_S,
        albedo_delta: float = ALBEDO_DELTA,
    ) -> None:
        if cols <= 0 or rows <= 0:
            raise ValueError("grid must have positive extent")
        self.calibration = calibration
        self.desk_size_m = desk_size_m
        self.cols = cols
        self.rows = rows
        self.reserve_after_s = reserve_after_s
        self.release_after_s = release_after_s
        self.albedo_delta = albedo_delta
        self._reference_frame: NormalizedFrame | None = None
        self._desk_cache: (
            tuple[
                tuple[tuple[int, ...], tuple[int, int]],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
            | None
        ) = None
        self._cells = {(col, row): _Cell() for row in range(rows) for col in range(cols)}

    @property
    def has_reference(self) -> bool:
        """Whether a clear-desk reference has been recorded."""
        return self._reference_frame is not None

    @property
    def reference(self) -> NormalizedFrame | None:
        """The clear-desk frame every occupancy decision is measured against.

        Public because verification asks the same question of a smaller patch — "does this
        rectangle differ from the empty desk?" — and a second stored reference would be a
        second answer to "what does this desk look like with nothing on it".
        """
        return self._reference_frame

    def desk_coordinates(
        self, shape: tuple[int, ...], camera_resolution: tuple[int, int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Public accessor so callers need not reach into the grid's internals."""
        return self._desk_coordinates(shape, camera_resolution)

    def set_reference(self, frame: NormalizedFrame) -> None:
        self._reference_frame = NormalizedFrame(
            albedo=frame.albedo.copy(),
            reliable=frame.reliable.copy(),
            illumination=frame.illumination.copy(),
        )

    def reset(self) -> None:
        for cell in self._cells.values():
            cell.occupancy = Occupancy.unknown
            cell.evidence_since_s = None
            cell.clear_since_s = None

    def cell_bounds_m(self, col: int, row: int) -> tuple[float, float, float, float]:
        width = self.desk_size_m[0] / self.cols
        height = self.desk_size_m[1] / self.rows
        return (col * width, row * height, width, height)

    def regions(self) -> tuple[SurfaceRegion, ...]:
        return tuple(
            SurfaceRegion(
                id=f"cell-{col}-{row}",
                bounds_m=self.cell_bounds_m(col, row),
                occupancy=self._cells[(col, row)].occupancy,
                legibility=0.0,
            )
            for row in range(self.rows)
            for col in range(self.cols)
        )

    def observe(
        self,
        frame: NormalizedFrame,
        hands: Sequence[HandState],
        camera_resolution: tuple[int, int],
        t_s: float,
    ) -> tuple[tuple[SurfaceRegion, ...], tuple[tuple[str, Occupancy], ...]]:
        """`update`, plus which regions changed occupancy in this observation.

        The comparison happens here because this is the only object that knows the
        previous state. A caller diffing two `regions()` snapshots would have to keep
        its own copy, and two definitions of "the occupancy changed" is one too many.
        """
        previous = {region.id: region.occupancy for region in self.regions()}
        regions = self.update(frame, hands, camera_resolution, t_s)
        transitions = tuple(
            (region.id, region.occupancy)
            for region in regions
            if previous.get(region.id) is not region.occupancy
        )
        return regions, transitions

    def update(
        self,
        frame: NormalizedFrame,
        hands: Sequence[HandState],
        camera_resolution: tuple[int, int],
        t_s: float,
    ) -> tuple[SurfaceRegion, ...]:
        reference = self._reference_frame
        if reference is None:
            return self.regions()

        hand_points = self._hand_desk_points(hands, camera_resolution)
        desk_x, desk_y = self._desk_coordinates(frame.albedo.shape, camera_resolution)

        for (col, row), cell in self._cells.items():
            x, y, width, height = self.cell_bounds_m(col, row)
            mask = (desk_x >= x) & (desk_x < x + width) & (desk_y >= y) & (desk_y < y + height)
            if not mask.any():
                cell.occupancy = Occupancy.unknown
                continue

            if self._hand_covers((x, y, width, height), hand_points):
                # Freeze timers: a hand is not evidence either way.
                cell.occupancy = Occupancy.unknown
                continue

            usable = mask & frame.reliable & reference.reliable
            if usable.sum() < mask.sum() * MIN_RELIABLE_FRAC:
                cell.occupancy = Occupancy.unknown
                continue

            difference = float(np.abs(frame.albedo[usable] - reference.albedo[usable]).mean())
            self._advance(cell, difference >= self.albedo_delta, t_s)

        return self.regions()

    def _advance(self, cell: _Cell, has_evidence: bool, t_s: float) -> None:
        if has_evidence:
            cell.clear_since_s = None
            if cell.evidence_since_s is None:
                cell.evidence_since_s = t_s
            if t_s - cell.evidence_since_s >= self.reserve_after_s:
                cell.occupancy = Occupancy.occupied
            elif cell.occupancy is not Occupancy.occupied:
                cell.occupancy = Occupancy.free
            return

        cell.evidence_since_s = None
        if cell.clear_since_s is None:
            cell.clear_since_s = t_s
        if cell.occupancy is Occupancy.occupied:
            if t_s - cell.clear_since_s >= self.release_after_s:
                cell.occupancy = Occupancy.free
        else:
            cell.occupancy = Occupancy.free

    def _hand_desk_points(
        self, hands: Sequence[HandState], camera_resolution: tuple[int, int]
    ) -> list[tuple[float, float]]:
        width, height = camera_resolution
        homography = self.calibration.camera_to_desk()
        points: list[tuple[float, float]] = []
        for hand in hands:
            pixels = [hand.landmarks_2d[joint] for joint in HAND_MASK_JOINTS
                      if joint in hand.landmarks_2d]
            if hand.palm_position_2d is not None:
                pixels.append(hand.palm_position_2d)
            points.extend(
                homography.apply((point[0] * width, point[1] * height)) for point in pixels
            )
        return points

    @staticmethod
    def _hand_covers(
        bounds_m: tuple[float, float, float, float],
        hand_points: Sequence[tuple[float, float]],
    ) -> bool:
        """Whether any hand landmark comes within `HAND_RADIUS_M` of this cell's area.

        Distance to the *rectangle*, not to its centre: a cell is 15 cm by 14 cm, so
        half its diagonal already exceeds the hand radius and a centre test would let a
        hand sitting squarely inside a cell go unmasked.
        """
        x, y, width, height = bounds_m
        for point_x, point_y in hand_points:
            dx = max(x - point_x, 0.0, point_x - (x + width))
            dy = max(y - point_y, 0.0, point_y - (y + height))
            if float(np.hypot(dx, dy)) <= HAND_RADIUS_M:
                return True
        return False

    def _desk_coordinates(
        self, shape: tuple[int, ...], camera_resolution: tuple[int, int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-pixel desk coordinates, computed once per grid instance."""
        cached = self._desk_cache
        if cached is not None and cached[0] == (shape, camera_resolution):
            return cached[1], cached[2]

        rows, cols = shape[0], shape[1]
        ys, xs = np.mgrid[0:rows, 0:cols]
        matrix = np.asarray(self.calibration.camera_to_desk_matrix, dtype=np.float64)
        homogeneous = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0)
        mapped = matrix @ homogeneous
        w = np.where(np.abs(mapped[2]) < 1e-12, 1e-12, mapped[2])
        desk_x = (mapped[0] / w).reshape(rows, cols)
        desk_y = (mapped[1] / w).reshape(rows, cols)
        self._desk_cache = ((shape, camera_resolution), desk_x, desk_y)
        return desk_x, desk_y
