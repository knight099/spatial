from core.events.models import Event, EventType
from core.interaction.validation import PlanarInteractionValidation


def test_planar_interaction_validation_records_hover_click_and_update_budget():
    validation = PlanarInteractionValidation(interaction_budget_ms=20.0)
    validation.start()
    validation.observe(
        [
            Event(type=EventType.pointer_enter),
            Event(type=EventType.pointer_click),
        ],
        update_ms=1.5,
    )
    validation.stop()

    assert validation.started_at is not None
    assert validation.snapshot() == {
        "active": False,
        "started_at": validation.started_at.isoformat(),
        "update_count": 1,
        "hover_count": 1,
        "click_count": 1,
        "last_update_ms": 1.5,
        "max_update_ms": 1.5,
        "interaction_budget_ms": 20.0,
        "software_signal_passed": True,
    }

    validation.start()
    assert validation.snapshot()["software_signal_passed"] is False
