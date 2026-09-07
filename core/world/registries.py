from datetime import datetime

from pydantic import BaseModel, Field

from devices.sensors.base import SensorCapabilities


class SensorDescriptor(BaseModel):
    id: str
    type: str
    capabilities: SensorCapabilities
    calibration_id: str | None = None
    pose: object | None = None
    connected: bool = False
    last_timestamp: datetime | None = None
    health: dict[str, str | float | int | bool] = Field(default_factory=dict)


class ProjectorDescriptor(BaseModel):
    id: str
    resolution: tuple[int, int]
    refresh_rate: float | None = None
    calibration_id: str | None = None
    pose: object | None = None
    connected: bool = False
    visibility: float | None = Field(default=None, ge=0, le=1)
    health: dict[str, str | float | int | bool] = Field(default_factory=dict)


class SensorRegistry:
    def __init__(self) -> None:
        self._items: dict[str, SensorDescriptor] = {}

    def register(self, descriptor: SensorDescriptor) -> SensorDescriptor:
        self._items[descriptor.id] = descriptor
        return descriptor

    def remove(self, sensor_id: str) -> SensorDescriptor | None:
        return self._items.pop(sensor_id, None)

    def get(self, sensor_id: str) -> SensorDescriptor | None:
        return self._items.get(sensor_id)

    def all(self) -> list[SensorDescriptor]:
        return list(self._items.values())

    def update_health(self, sensor_id: str, **health: str | float | bool) -> None:
        item = self._items[sensor_id]
        self._items[sensor_id] = item.model_copy(update={"health": {**item.health, **health}})


class ProjectorRegistry:
    def __init__(self) -> None:
        self._items: dict[str, ProjectorDescriptor] = {}

    def register(self, descriptor: ProjectorDescriptor) -> ProjectorDescriptor:
        self._items[descriptor.id] = descriptor
        return descriptor

    def remove(self, projector_id: str) -> ProjectorDescriptor | None:
        return self._items.pop(projector_id, None)

    def get(self, projector_id: str) -> ProjectorDescriptor | None:
        return self._items.get(projector_id)

    def all(self) -> list[ProjectorDescriptor]:
        return list(self._items.values())
