from enum import StrEnum
from typing import Protocol


class TaskState(StrEnum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class SpatialTask(Protocol):
    id: str
    state: TaskState

    async def run(self) -> None: ...
