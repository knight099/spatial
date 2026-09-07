from pydantic import BaseModel, Field


class CameraDiagnostics(BaseModel):
    camera_id: str
    connected: bool
    resolution: tuple[int, int] = (0, 0)
    fps: float = Field(ge=0)
    dropped_frames: int = Field(ge=0, default=0)
    capture_latency_ms: float = Field(ge=0, default=0)
    consecutive_failures: int = Field(ge=0, default=0)
    reconnect_count: int = Field(ge=0, default=0)
    last_error: str | None = None
    # Where the frames come from, for a camera that is not addressed by a device index.
    # Any credential in it is already removed: this is rendered into an HTTP payload.
    source: str | None = None
