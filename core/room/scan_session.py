from typing import Literal

from pydantic import BaseModel

from core.room.point_cloud import RoomPointCloudFrame


class RoomScanSessionDiagnostics(BaseModel):
    """Bounded captured scan evidence; it does not imply reconstruction success."""

    scan_id: str | None = None
    status: Literal["idle", "active"] = "idle"
    captured_frame_count: int = 0
    source_count: int = 0
    total_point_count: int = 0
    skipped_duplicate_frame_count: int = 0


class RoomScanSnapshot(BaseModel):
    """Persistable bounded scan evidence captured in the WORLD frame."""

    scan_id: str
    frames: list[RoomPointCloudFrame]
    skipped_duplicate_frame_count: int = 0


class RoomPointCloudScanStore:
    """Stores a bounded sequence of explicitly captured WORLD point-cloud frames."""

    def __init__(self, max_frames: int = 32, max_points: int = 100_000) -> None:
        if max_frames <= 0 or max_points <= 0:
            raise ValueError("Room scan limits must be positive")
        self.max_frames = max_frames
        self.max_points = max_points
        self._scan_id: str | None = None
        self._frames: list[RoomPointCloudFrame] = []
        self._skipped_duplicate_frame_count = 0

    def start(self, scan_id: str) -> RoomScanSessionDiagnostics:
        if not scan_id.strip():
            raise ValueError("Room scan ID must not be blank")
        self._scan_id = scan_id
        self._frames = []
        self._skipped_duplicate_frame_count = 0
        return self.diagnostics()

    def capture(self, frames: list[RoomPointCloudFrame]) -> RoomScanSessionDiagnostics:
        if self._scan_id is None:
            raise ValueError("Start a room scan before capturing point clouds")
        existing_keys = {(frame.sensor_id, frame.frame_id) for frame in self._frames}
        unique_frames: list[RoomPointCloudFrame] = []
        for frame in frames:
            if frame.coordinate_frame != "WORLD":
                raise ValueError("Only WORLD-framed point clouds may be captured")
            key = (frame.sensor_id, frame.frame_id)
            if key in existing_keys:
                self._skipped_duplicate_frame_count += 1
                continue
            existing_keys.add(key)
            unique_frames.append(frame.model_copy(deep=True))
        if len(self._frames) + len(unique_frames) > self.max_frames:
            raise ValueError("Room scan exceeds the maximum captured-frame limit")
        total_point_count = sum(len(frame.points) for frame in self._frames)
        total_point_count += sum(len(frame.points) for frame in unique_frames)
        if total_point_count > self.max_points:
            raise ValueError("Room scan exceeds the maximum point limit")
        self._frames.extend(unique_frames)
        return self.diagnostics()

    def frames(self) -> list[RoomPointCloudFrame]:
        return list(self._frames)

    def snapshot(self) -> RoomScanSnapshot:
        if self._scan_id is None:
            raise ValueError("Start a room scan before saving it")
        return RoomScanSnapshot(
            scan_id=self._scan_id,
            frames=[frame.model_copy(deep=True) for frame in self._frames],
            skipped_duplicate_frame_count=self._skipped_duplicate_frame_count,
        )

    def restore(self, snapshot: RoomScanSnapshot) -> RoomScanSessionDiagnostics:
        if not snapshot.scan_id.strip():
            raise ValueError("Room scan ID must not be blank")
        if len(snapshot.frames) > self.max_frames:
            raise ValueError("Saved room scan exceeds the maximum captured-frame limit")
        if any(frame.coordinate_frame != "WORLD" for frame in snapshot.frames):
            raise ValueError("Saved room scan contains a non-WORLD point cloud")
        keys = [(frame.sensor_id, frame.frame_id) for frame in snapshot.frames]
        if len(keys) != len(set(keys)):
            raise ValueError("Saved room scan contains duplicate sensor/frame IDs")
        if sum(len(frame.points) for frame in snapshot.frames) > self.max_points:
            raise ValueError("Saved room scan exceeds the maximum point limit")
        self._scan_id = snapshot.scan_id
        self._frames = [frame.model_copy(deep=True) for frame in snapshot.frames]
        self._skipped_duplicate_frame_count = snapshot.skipped_duplicate_frame_count
        return self.diagnostics()

    def diagnostics(self) -> RoomScanSessionDiagnostics:
        return RoomScanSessionDiagnostics(
            scan_id=self._scan_id,
            status="active" if self._scan_id is not None else "idle",
            captured_frame_count=len(self._frames),
            source_count=len({frame.sensor_id for frame in self._frames}),
            total_point_count=sum(len(frame.points) for frame in self._frames),
            skipped_duplicate_frame_count=self._skipped_duplicate_frame_count,
        )
