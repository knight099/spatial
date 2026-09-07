from datetime import datetime

from pydantic import BaseModel, Field


class Metric(BaseModel):
    name: str
    value: float
    unit: str | None = None
    timestamp: datetime | None = None


class DeviceHealth(BaseModel):
    device_id: str
    connected: bool
    status: str = "unknown"
    metrics: list[Metric] = Field(default_factory=list)


class SystemHealth(BaseModel):
    status: str
    devices: list[DeviceHealth] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
