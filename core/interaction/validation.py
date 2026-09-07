from datetime import UTC, datetime

from core.events.models import Event, EventType


class PlanarInteractionValidation:
    """Records local interaction evidence for a physical projector validation run."""

    def __init__(self, interaction_budget_ms: float = 20.0) -> None:
        if interaction_budget_ms <= 0:
            raise ValueError("Interaction budget must be positive")
        self.interaction_budget_ms = interaction_budget_ms
        self.active = False
        self.started_at: datetime | None = None
        self.update_count = 0
        self.hover_count = 0
        self.click_count = 0
        self.last_update_ms: float | None = None
        self.max_update_ms = 0.0

    def start(self) -> None:
        self.reset()
        self.active = True
        self.started_at = datetime.now(UTC)

    def reset(self) -> None:
        self.active = False
        self.started_at = None
        self.update_count = 0
        self.hover_count = 0
        self.click_count = 0
        self.last_update_ms = None
        self.max_update_ms = 0.0

    def stop(self) -> None:
        self.active = False

    def observe(self, events: list[Event], update_ms: float) -> None:
        if not self.active:
            return
        if update_ms < 0:
            raise ValueError("Interaction update time cannot be negative")
        self.update_count += 1
        self.last_update_ms = update_ms
        self.max_update_ms = max(self.max_update_ms, update_ms)
        self.hover_count += sum(event.type == EventType.pointer_enter for event in events)
        self.click_count += sum(event.type == EventType.pointer_click for event in events)

    def snapshot(self) -> dict[str, object]:
        software_signal_passed = (
            self.hover_count > 0
            and self.click_count > 0
            and self.max_update_ms <= self.interaction_budget_ms
        )
        return {
            "active": self.active,
            "started_at": None if self.started_at is None else self.started_at.isoformat(),
            "update_count": self.update_count,
            "hover_count": self.hover_count,
            "click_count": self.click_count,
            "last_update_ms": self.last_update_ms,
            "max_update_ms": self.max_update_ms,
            "interaction_budget_ms": self.interaction_budget_ms,
            "software_signal_passed": software_signal_passed,
        }
