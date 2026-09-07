"""Desk Sense as one object the server holds.

Owns the current calibration, the occupancy grid, the normalizer and the state
snapshot. Deliberately stateful and deliberately single-threaded: the perception
loop is its only writer.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.calibration.persistence import PlanarCalibrationRepository
from core.desk_sense.autocal import AutoCalibrator, CaptureFn
from core.desk_sense.drift import check_drift as run_drift_check
from core.desk_sense.models import (
    BoundsM,
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.normalize import NormalizedFrame, ProjectorNormalizer
from core.desk_sense.occupancy import OccupancyGrid
from core.desk_sense.placement import PlacementDecision, PlacementRequest, place
from core.desk_sense.scale import apply_scale, assumed_scale, scale_from_measurement
from core.desk_sense.usable_area import annotate_legibility, usable_polygon
from core.interaction.models import HandState
from core.world.timeline import EventKind, Timeline, TimelineEvent

# Which transition each occupancy state is reported as. The mapping lives here because
# the grid speaks occupancy and the timeline speaks transitions, and one of the two has
# to translate; doing it in the service keeps both of them ignorant of the other.
_TRANSITION_KIND = {
    Occupancy.occupied: EventKind.region_occupied,
    Occupancy.free: EventKind.region_released,
    Occupancy.unknown: EventKind.region_unknown,
}


class DeskSenseNotCalibrated(RuntimeError):
    """Raised when a caller needs geometry the desk does not have yet."""


class DeskSenseService:
    def __init__(
        self,
        calibrator: AutoCalibrator,
        repository: PlanarCalibrationRepository,
        *,
        desk_id: str,
        camera_id: str,
        projector_id: str,
        camera_size: tuple[int, int],
        projector_size: tuple[int, int],
        desk_size_m: tuple[float, float],
        grid_cols: int = 8,
        grid_rows: int = 5,
        min_legibility: float = 0.5,
        timeline: Timeline | None = None,
    ) -> None:
        self.calibrator = calibrator
        self.repository = repository
        self.desk_id = desk_id
        self.camera_id = camera_id
        self.projector_id = projector_id
        self.camera_size = camera_size
        self.projector_size = projector_size
        self.desk_size_m = desk_size_m
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.min_legibility = min_legibility
        self.timeline = timeline

        self.state: DeskSenseState | None = None
        # What the last calibration pass actually saw. Reported by the API because
        # "it converged" and "it converged on three of forty blobs" are different
        # answers, and only the second one explains a desk that drifts by tomorrow.
        self.last_observation_count = 0
        self.last_rejected_count = 0
        # The normalized frame the last observation actually read. Kept so a second
        # reader — marker detection, in Stage 5 — sees the same imagery the occupancy
        # grid did, rather than paying for a second `ProjectorNormalizer` pass and
        # answering about a slightly different moment.
        self.last_frame: NormalizedFrame | None = None
        self._calibration: PlanarCalibration | None = None
        self._normalizer: ProjectorNormalizer | None = None
        self._grid: OccupancyGrid | None = None
        self._scale_source = ScaleSource.assumed
        self._accuracy = assumed_scale(desk_size_m).accuracy

    @property
    def reference_frame(self) -> NormalizedFrame | None:
        """The clear-desk reference the occupancy grid recorded, or `None` before one.

        Exposed for the same reason as `last_frame`: verification asks "does this rectangle
        differ from the empty desk?", which is the occupancy question over a smaller patch,
        and a second stored reference would be a second answer to it.
        """
        return self._grid.reference if self._grid is not None else None

    def calibrate(self, capture: CaptureFn) -> DeskSenseState:
        result = self.calibrator.run(
            capture,
            calibration_id=f"{self.desk_id}-autocal",
            camera_id=self.camera_id,
            desk_id=self.desk_id,
            projector_id=self.projector_id,
            projector_size=self.projector_size,
            desk_size_m=self.desk_size_m,
        )
        self.repository.save(result.calibration)
        self.last_observation_count = result.observation_count
        self.last_rejected_count = result.rejected_count
        self._install(result.calibration, result.accuracy, ScaleSource.assumed)
        return self._snapshot(regions=(), polygon=(), drift_mm=0.0, needs_recalibration=False)

    def set_scale_from_measurement(
        self,
        observed_span_m: float,
        reference_points_camera: tuple[tuple[float, float], tuple[float, float]],
    ) -> DeskSenseState:
        calibration = self._require_calibration()
        scale = scale_from_measurement(
            calibration,
            observed_span_m=observed_span_m,
            reference_points_camera=reference_points_camera,
        )
        rescaled = apply_scale(calibration, scale.scale_factor)
        self.repository.save(rescaled)
        self.desk_size_m = scale.desk_size_m
        self._install(rescaled, scale.accuracy, scale.source)
        return self._snapshot(regions=(), polygon=(), drift_mm=0.0, needs_recalibration=False)

    def observe(
        self,
        camera_frame: NDArray[np.uint8],
        projector_image: NDArray[np.uint8],
        hands: Sequence[HandState],
        t_s: float,
    ) -> DeskSenseState:
        self._require_calibration()
        normalizer, grid = self._normalizer, self._grid
        if normalizer is None or grid is None:  # pragma: no cover - _install sets both
            raise DeskSenseNotCalibrated("The desk has no normalizer or occupancy grid.")

        frame = normalizer.normalize(camera_frame, projector_image)
        self.last_frame = frame
        if not grid.has_reference:  # the first observation defines the clear-desk reference
            grid.set_reference(frame)

        regions, transitions = grid.observe(frame, hands, self.camera_size, t_s)
        desk_x, desk_y = grid.desk_coordinates(frame.albedo.shape, self.camera_size)
        annotated = annotate_legibility(regions, frame, desk_x, desk_y)
        polygon = usable_polygon(annotated, min_legibility=self.min_legibility)
        self._record(transitions, t_s)
        previous = self.state
        return self._snapshot(
            regions=annotated,
            polygon=polygon,
            transitions=transitions,
            drift_mm=previous.drift_score if previous else 0.0,
            needs_recalibration=previous.needs_recalibration if previous else False,
        )

    def check_drift(self, capture: CaptureFn) -> DeskSenseState:
        calibration = self._require_calibration()
        report = run_drift_check(capture, calibration, self.projector_size)
        previous = self.state
        # Nothing is appended to the timeline: drift is a property of the calibration,
        # not a transition on the desk, and a verifier reading region history must not
        # have to step over it.
        return self._snapshot(
            regions=previous.regions if previous else (),
            polygon=previous.usable_polygon_m if previous else (),
            drift_mm=report.drift_mm,
            needs_recalibration=report.needs_recalibration,
        )

    def place_panel(
        self,
        request: PlacementRequest,
        occupied_by_others: Sequence[BoundsM] = (),
    ) -> PlacementDecision:
        if self.state is None:
            return PlacementDecision(
                request.panel_id,
                None,
                False,
                "The desk has not been set up yet. Say 'calibrate the desk' to start.",
            )
        return place(request, self.state, occupied_by_others=occupied_by_others)

    def _record(self, transitions: Sequence[tuple[str, Occupancy]], t_s: float) -> None:
        """One timeline event per *changed* region, and none for an unchanged frame.

        Recording every frame would fill a 4096-event window in a couple of minutes at
        perception rate, which is the same as having no window at all.
        """
        if self.timeline is None:
            return
        for region_id, occupancy in transitions:
            self.timeline.append(
                TimelineEvent(
                    kind=_TRANSITION_KIND[occupancy],
                    at_s=t_s,
                    region_id=region_id,
                )
            )

    def _install(
        self,
        calibration: PlanarCalibration,
        accuracy: CalibrationAccuracy,
        scale_source: ScaleSource,
    ) -> None:
        self._calibration = calibration
        self._accuracy = accuracy
        self._scale_source = scale_source
        self._normalizer = ProjectorNormalizer(calibration, self.camera_size)
        self._grid = OccupancyGrid(
            calibration,
            self.desk_size_m,
            cols=self.grid_cols,
            rows=self.grid_rows,
        )

    def _require_calibration(self) -> PlanarCalibration:
        if self._calibration is None:
            raise DeskSenseNotCalibrated(
                "The desk has not been calibrated yet. Run desk calibration first."
            )
        return self._calibration

    def _snapshot(
        self,
        *,
        regions: Sequence[SurfaceRegion],
        polygon: Sequence[tuple[float, float]],
        drift_mm: float,
        needs_recalibration: bool,
        transitions: Sequence[tuple[str, Occupancy]] = (),
    ) -> DeskSenseState:
        calibration = self._require_calibration()
        self.state = DeskSenseState(
            desk_id=self.desk_id,
            calibration_id=calibration.id,
            accuracy=self._accuracy,
            scale_source=self._scale_source,
            regions=tuple(regions),
            transitions=tuple(transitions),
            usable_polygon_m=tuple(polygon),
            drift_score=drift_mm,
            needs_recalibration=needs_recalibration,
        )
        return self.state
