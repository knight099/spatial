from datetime import datetime

import numpy as np
from pydantic import BaseModel, Field

from core.calibration.models import CameraExtrinsics, CameraIntrinsics
from core.room.depth_projection import (
    DepthFrame,
    DepthFrameProjector,
    DepthProjectionResult,
)
from devices.sensors.base import Observation


class DepthIngestionDiagnostics(BaseModel):
    """Runtime diagnostics for opt-in calibrated depth observation ingestion."""

    enabled: bool
    interval_ms: int = Field(ge=0)
    registered_frame_count: int = 0
    skipped_no_depth_count: int = 0
    skipped_non_metric_count: int = 0
    skipped_throttled_count: int = 0
    skipped_uncalibrated_count: int = 0
    rejected_frame_count: int = 0
    last_sensor_id: str | None = None
    last_error: str | None = None


class CalibratedDepthObservationIngestor:
    """Converts explicitly metric, calibrated depth observations into room points."""

    def __init__(
        self,
        enabled: bool = False,
        interval_ms: int = 1_000,
        sample_stride_px: int = 4,
    ) -> None:
        if interval_ms < 0 or sample_stride_px <= 0:
            raise ValueError("Depth ingestion limits are invalid")
        self.enabled = enabled
        self.interval_ms = interval_ms
        self.sample_stride_px = sample_stride_px
        self._last_ingested_at: dict[str, datetime] = {}
        self._diagnostics = DepthIngestionDiagnostics(
            enabled=enabled,
            interval_ms=interval_ms,
        )

    def ingest(
        self,
        observation: Observation,
        intrinsics: CameraIntrinsics | None,
        extrinsics: CameraExtrinsics | None,
    ) -> DepthProjectionResult | None:
        self._diagnostics.last_sensor_id = observation.sensor_id
        if not self.enabled:
            return None
        if observation.depth is None:
            self._diagnostics.skipped_no_depth_count += 1
            return None
        if observation.metadata.get("depth_unit") != "m":
            self._diagnostics.skipped_non_metric_count += 1
            self._diagnostics.last_error = "Depth observation must declare depth_unit=m"
            return None
        captured_at = observation.capture_timestamp or observation.timestamp
        if self._is_throttled(observation.sensor_id, captured_at):
            self._diagnostics.skipped_throttled_count += 1
            return None
        if intrinsics is None or extrinsics is None or extrinsics.world_frame != "WORLD":
            self._diagnostics.skipped_uncalibrated_count += 1
            self._diagnostics.last_error = "Depth observation requires intrinsics and WORLD extrinsics"
            return None
        values = np.asarray(observation.depth, dtype=float)
        if values.ndim != 2:
            self._diagnostics.rejected_frame_count += 1
            self._diagnostics.last_error = "Depth observation must be a two-dimensional grid"
            return None
        depth_m = [[float(value) for value in row.tolist()] for row in values]
        try:
            result = DepthFrameProjector().project_with_diagnostics(
                DepthFrame(
                    sensor_id=observation.sensor_id,
                    frame_id=f"depth-{captured_at.isoformat()}",
                    depth_m=depth_m,
                    sample_stride_px=self.sample_stride_px,
                    rectified=observation.metadata.get("depth_rectified") is True,
                    captured_at=captured_at,
                ),
                intrinsics,
                extrinsics.camera_to_world(),
            )
        except ValueError as error:
            self._diagnostics.rejected_frame_count += 1
            self._diagnostics.last_error = str(error)
            return None
        self._last_ingested_at[observation.sensor_id] = captured_at
        self._diagnostics.registered_frame_count += 1
        self._diagnostics.last_error = None
        return result

    def diagnostics(self) -> DepthIngestionDiagnostics:
        return self._diagnostics.model_copy()

    def _is_throttled(self, sensor_id: str, captured_at: datetime) -> bool:
        previous = self._last_ingested_at.get(sensor_id)
        if previous is None:
            return False
        return (captured_at - previous).total_seconds() * 1_000 < self.interval_ms
