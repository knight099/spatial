from datetime import datetime, timedelta
from typing import Protocol


class ClockSynchronizer(Protocol):
    def normalize(self, sensor_id: str, timestamp: datetime) -> datetime: ...


class TimeSynchronizer:
    def __init__(self, offsets: dict[str, timedelta] | None = None) -> None:
        self.offsets = offsets or {}

    def normalize(self, sensor_id: str, timestamp: datetime) -> datetime:
        return timestamp + self.offsets.get(sensor_id, timedelta())
