from datetime import UTC, datetime

from pydantic import BaseModel, Field


class CalibrationVersion(BaseModel):
    id: str
    scope: str
    version: int = Field(gt=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, object] = Field(default_factory=dict)


class CalibrationStore:
    def __init__(self) -> None:
        self._versions: dict[str, list[CalibrationVersion]] = {}

    def save(self, calibration: CalibrationVersion) -> CalibrationVersion:
        self._versions.setdefault(calibration.scope, []).append(calibration)
        return calibration

    def latest(self, scope: str) -> CalibrationVersion | None:
        versions = self._versions.get(scope, [])
        return versions[-1] if versions else None
