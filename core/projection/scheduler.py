from typing import Protocol

from core.projection.models import ProjectionCommand
from core.world.registries import ProjectorDescriptor


class ProjectionScheduler(Protocol):
    def select(self, command: ProjectionCommand, projectors: list[ProjectorDescriptor]) -> list[str]: ...


class FirstVisibleProjectorScheduler:
    """Deterministic baseline; quality-aware selection belongs to multi-projector phase."""

    def select(self, command: ProjectionCommand, projectors: list[ProjectorDescriptor]) -> list[str]:
        del command
        return [item.id for item in projectors if item.connected and (item.visibility is None or item.visibility > 0)]
