from core.projection.models import ProjectionCommand


class BrowserProjector:
    """A calibrated display profile rendered by a browser on an external projector display."""

    def __init__(
        self,
        projector_id: str = "browser-projector",
        resolution: tuple[int, int] = (1920, 1080),
    ) -> None:
        self.id = projector_id
        self.resolution = resolution
        self.last_content: ProjectionCommand | None = None

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def get_resolution(self) -> tuple[int, int]:
        return self.resolution

    async def project(self, command: ProjectionCommand) -> None:
        self.last_content = command

    async def clear(self) -> None:
        self.last_content = None
