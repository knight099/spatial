from datetime import datetime

import numpy as np
from pydantic import BaseModel, Field

from core.calibration.models import SensorExtrinsics
from core.room.point_cloud import RoomPointCloudFrame, RoomPointCloudRegistrar
from core.world.models import Vector3
from devices.sensors.base import Observation


class PointCloudIngestionDiagnostics(BaseModel):
    """Runtime diagnostics for opt-in native metric point-cloud ingestion."""

    enabled: bool
    interval_ms: int = Field(ge=0)
    registered_frame_count: int = 0
    skipped_no_point_cloud_count: int = 0
    skipped_non_metric_count: int = 0
    skipped_missing_coordinate_frame_count: int = 0
    skipped_throttled_count: int = 0
    skipped_uncalibrated_count: int = 0
    rejected_frame_count: int = 0
    last_sensor_id: str | None = None
    last_error: str | None = None


class NativePointCloudObservationIngestor:
    """Registers explicit metric native point-cloud observations into WORLD."""

    def __init__(self, enabled: bool = False, interval_ms: int = 1_000) -> None:
        if interval_ms < 0:
            raise ValueError("Point-cloud ingestion interval must be non-negative")
        self.enabled = enabled
        self.interval_ms = interval_ms
        self._last_ingested_at: dict[str, datetime] = {}
        self._diagnostics = PointCloudIngestionDiagnostics(enabled=enabled, interval_ms=interval_ms)

    def ingest(
        self,
        observation: Observation,
        extrinsics: SensorExtrinsics | None,
    ) -> RoomPointCloudFrame | None:
        self._diagnostics.last_sensor_id = observation.sensor_id
        if not self.enabled:
            return None
        if observation.point_cloud is None:
            self._diagnostics.skipped_no_point_cloud_count += 1
            return None
        if observation.metadata.get("point_cloud_unit") != "m":
            self._diagnostics.skipped_non_metric_count += 1
            self._diagnostics.last_error = "Point-cloud observation must declare point_cloud_unit=m"
            return None
        coordinate_frame = observation.metadata.get("point_cloud_coordinate_frame")
        if not isinstance(coordinate_frame, str) or not coordinate_frame:
            self._diagnostics.skipped_missing_coordinate_frame_count += 1
            self._diagnostics.last_error = "Point-cloud observation must declare point_cloud_coordinate_frame"
            return None
        captured_at = observation.capture_timestamp or observation.timestamp
        if self._is_throttled(observation.sensor_id, captured_at):
            self._diagnostics.skipped_throttled_count += 1
            return None
        values = np.asarray(observation.point_cloud, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3 or not 1 <= len(values) <= 50_000 or not np.isfinite(values).all():
            self._diagnostics.rejected_frame_count += 1
            self._diagnostics.last_error = "Point-cloud observation must contain 1 to 50000 finite XYZ points"
            return None
        frame = RoomPointCloudFrame(
            sensor_id=observation.sensor_id,
            frame_id=f"point-cloud-{captured_at.isoformat()}",
            coordinate_frame=coordinate_frame,
            captured_at=captured_at,
            points=[Vector3(x=float(point[0]), y=float(point[1]), z=float(point[2])) for point in values],
        )
        if coordinate_frame == "WORLD":
            if observation.metadata.get("point_cloud_world_registered") is not True:
                self._diagnostics.skipped_uncalibrated_count += 1
                self._diagnostics.last_error = "WORLD point-cloud observations must declare point_cloud_world_registered=true"
                return None
            registered = frame
        else:
            if extrinsics is None or extrinsics.world_frame != "WORLD" or extrinsics.coordinate_frame != coordinate_frame:
                self._diagnostics.skipped_uncalibrated_count += 1
                self._diagnostics.last_error = "Point-cloud observation requires matching sensor extrinsics targeting WORLD"
                return None
            try:
                registered = RoomPointCloudRegistrar().register(frame, extrinsics.sensor_to_world())
            except ValueError as error:
                self._diagnostics.rejected_frame_count += 1
                self._diagnostics.last_error = str(error)
                return None
        self._last_ingested_at[observation.sensor_id] = captured_at
        self._diagnostics.registered_frame_count += 1
        self._diagnostics.last_error = None
        return registered

    def diagnostics(self) -> PointCloudIngestionDiagnostics:
        return self._diagnostics.model_copy()

    def _is_throttled(self, sensor_id: str, captured_at: datetime) -> bool:
        previous = self._last_ingested_at.get(sensor_id)
        if previous is None:
            return False
        return (captured_at - previous).total_seconds() * 1_000 < self.interval_ms
