from datetime import datetime

from pydantic import BaseModel


class ObservationTiming(BaseModel):
    sensor_timestamp: datetime
    capture_timestamp: datetime
    processing_timestamp: datetime | None = None

