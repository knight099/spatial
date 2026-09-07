from collections.abc import Awaitable, Callable

from core.events.models import ObjectMovedEvent
from core.projection.models import ProjectionCommand


class ProjectionFollowController:
    """Non-AI event consumer that recalculates semantic projection targets."""

    def __init__(self, emit: Callable[[ProjectionCommand], Awaitable[None]]) -> None:
        self._emit = emit

    async def on_object_moved(self, event: ObjectMovedEvent, command: ProjectionCommand) -> None:
        if event.object_id == command.target.object_id:
            await self._emit(command.model_copy(deep=True))
