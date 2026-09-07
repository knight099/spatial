from pathlib import Path

from core.calibration.models import (
    CameraExtrinsics,
    CameraIntrinsics,
    PlanarCalibration,
    SensorExtrinsics,
)


class CameraIntrinsicsRepository:
    """JSON persistence for camera-only calibration that precedes projector setup."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, intrinsics: CameraIntrinsics) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{intrinsics.camera_id}.intrinsics.json"
        path.write_text(intrinsics.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, camera_id: str) -> CameraIntrinsics:
        path = self.directory / f"{camera_id}.intrinsics.json"
        return CameraIntrinsics.model_validate_json(path.read_text(encoding="utf-8"))

    def load_optional(self, camera_id: str) -> CameraIntrinsics | None:
        path = self.directory / f"{camera_id}.intrinsics.json"
        return None if not path.exists() else self.load(camera_id)


class CameraExtrinsicsRepository:
    """JSON persistence for a camera pose in a common calibrated world frame."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, extrinsics: CameraExtrinsics) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{extrinsics.camera_id}.extrinsics.json"
        path.write_text(extrinsics.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, camera_id: str) -> CameraExtrinsics:
        path = self.directory / f"{camera_id}.extrinsics.json"
        return CameraExtrinsics.model_validate_json(path.read_text(encoding="utf-8"))

    def load_optional(self, camera_id: str) -> CameraExtrinsics | None:
        path = self.directory / f"{camera_id}.extrinsics.json"
        return None if not path.exists() else self.load(camera_id)


class SensorExtrinsicsRepository:
    """JSON persistence for a native non-camera sensor pose in a common world frame."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, extrinsics: SensorExtrinsics) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{extrinsics.sensor_id}.sensor-extrinsics.json"
        path.write_text(extrinsics.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, sensor_id: str) -> SensorExtrinsics:
        path = self.directory / f"{sensor_id}.sensor-extrinsics.json"
        return SensorExtrinsics.model_validate_json(path.read_text(encoding="utf-8"))

    def load_optional(self, sensor_id: str) -> SensorExtrinsics | None:
        path = self.directory / f"{sensor_id}.sensor-extrinsics.json"
        return None if not path.exists() else self.load(sensor_id)


class PlanarCalibrationRepository:
    """JSON persistence for a calibrated camera/desk/projector chain."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, calibration: PlanarCalibration) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{calibration.id}.json"
        path.write_text(calibration.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, calibration_id: str) -> PlanarCalibration:
        path = self.directory / f"{calibration_id}.json"
        return PlanarCalibration.model_validate_json(path.read_text(encoding="utf-8"))

    def load_all(self) -> list[PlanarCalibration]:
        if not self.directory.exists():
            return []
        calibrations = [
            PlanarCalibration.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.directory.glob("*.json"))
            if not path.name.endswith((".intrinsics.json", ".extrinsics.json", ".sensor-extrinsics.json"))
        ]
        return sorted(calibrations, key=lambda item: item.created_at)
