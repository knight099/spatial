from collections.abc import Mapping
from datetime import datetime
from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class SensorCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True)
    rgb: bool = False
    depth: bool = False
    imu: bool = False
    point_cloud: bool = False
    audio: bool = False


class Observation(BaseModel):
    """Normalized sensor output; world/perception code does not know sensor vendors."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    sensor_id: str
    timestamp: datetime
    sensor_timestamp: datetime | None = None
    capture_timestamp: datetime | None = None
    processing_timestamp: datetime | None = None
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    point_cloud: np.ndarray | None = None
    imu: np.ndarray | None = None
    audio: np.ndarray | None = None
    metadata: Mapping[str, str | int | float | bool] = Field(default_factory=dict)

    @property
    def has_depth(self) -> bool:
        return self.depth is not None


class Sensor(Protocol):
    id: str
    capabilities: SensorCapabilities

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def get_observation(self) -> Observation | None: ...
