import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator, Callable

from core.events.models import Event


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[Event]]] = defaultdict(set)
        self._event_sink: Callable[[Event], None] | None = None

    def set_event_sink(self, sink: Callable[[Event], None]) -> None:
        self._event_sink = sink

    async def publish(self, event: Event) -> None:
        if self._event_sink is not None:
            self._event_sink(event)
        for queue in self._queues_for(event):
            await queue.put(event)

    def publish_nowait(self, event: Event) -> None:
        """Publish from synchronous state adapters without blocking the producer."""
        if self._event_sink is not None:
            self._event_sink(event)
        for queue in self._queues_for(event):
            queue.put_nowait(event)

    def _queues_for(self, event: Event) -> set[asyncio.Queue[Event]]:
        return self._subscribers.get(event.type, set()) | self._subscribers.get("*", set())

    async def subscribe(self, event_type: str = "*") -> AsyncIterator[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._subscribers[event_type].add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers[event_type].discard(queue)
