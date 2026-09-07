"""One consequential host action at a time, per session.

The lock's expiry is *counted*, not silent: a station whose adapter hangs and
whose lock quietly expires looks exactly like a station with no problem, and the
counter is the difference.
"""

from __future__ import annotations

from core.computer.serialize import ACTION_IN_FLIGHT, ActionLock


def test_the_first_action_takes_the_lock() -> None:
    lock = ActionLock(timeout_s=5.0)
    assert lock.begin("session-a", 100.0) is None
    assert lock.holder == "session-a"


def test_a_second_action_while_one_is_in_flight_is_refused() -> None:
    lock = ActionLock(timeout_s=5.0)
    assert lock.begin("session-a", 100.0) is None
    refusal = lock.begin("session-a", 100.1)
    assert refusal == ACTION_IN_FLIGHT
    assert lock.refusals == 1
    assert lock.holder == "session-a"


def test_another_session_is_refused_too() -> None:
    # The desk has one mouse. Two sessions serialise against each other, or a
    # click from one races a drag from the other.
    lock = ActionLock(timeout_s=5.0)
    assert lock.begin("session-a", 100.0) is None
    assert lock.begin("session-b", 100.1) == ACTION_IN_FLIGHT
    assert lock.refusals == 1


def test_ending_releases_it() -> None:
    lock = ActionLock(timeout_s=5.0)
    lock.begin("session-a", 100.0)
    lock.end("session-a")
    assert lock.holder is None
    assert lock.begin("session-b", 100.2) is None
    assert lock.refusals == 0


def test_another_session_cannot_release_a_lock_it_does_not_hold() -> None:
    lock = ActionLock(timeout_s=5.0)
    lock.begin("session-a", 100.0)
    lock.end("session-b")
    assert lock.holder == "session-a"


def test_a_stuck_lock_expires_and_the_expiry_is_counted() -> None:
    lock = ActionLock(timeout_s=5.0)
    lock.begin("session-a", 100.0)
    assert lock.begin("session-b", 104.9) == ACTION_IN_FLIGHT
    assert lock.expiries == 0
    assert lock.begin("session-b", 105.1) is None
    assert lock.expiries == 1
    assert lock.holder == "session-b"


def test_the_boundary_is_asserted_from_both_sides() -> None:
    lock = ActionLock(timeout_s=1.0)
    lock.begin("a", 0.0)
    assert lock.begin("b", 1.0) == ACTION_IN_FLIGHT
    assert lock.begin("b", 1.0001) is None


def test_the_lock_reads_no_clock_of_its_own() -> None:
    from pathlib import Path

    source = Path("core/computer/serialize.py").read_text(encoding="utf-8")
    assert "import time" not in source
    assert "monotonic" not in source


def test_clearing_drops_a_held_lock_and_counts_nothing() -> None:
    # Task 7's emergency stop calls this. It is not an expiry and not a refusal.
    lock = ActionLock(timeout_s=5.0)
    lock.begin("session-a", 100.0)
    lock.clear()
    assert lock.holder is None
    assert lock.expiries == 0
    assert lock.refusals == 0


def test_lock_built_even_when_runtime_already_built() -> None:
    """The lock is built before `if self.built: return self.model`, so it exists
    even on a desk where `ensure()` ran once and returned early ever after."""
    from unittest.mock import MagicMock

    from apps.spatial_server.computer_runtime import ComputerRuntime

    runtime = ComputerRuntime()
    runtime.built = True  # Force early return
    runtime.ensure(MagicMock())
    assert runtime.lock is not None
    assert runtime.lock.holder is None
    assert runtime.lock.expiries == 0
    assert runtime.lock.refusals == 0


def test_computer_state_route_publishes_lock_counters_but_not_session_id() -> None:
    """B2: the route publishes holder presence as a bool and counters, never the session id."""
    import asyncio
    from unittest.mock import Mock

    from apps.spatial_server.routes.computer import computer_state
    from core.computer.commissioning import CommissioningRecord

    # Build a lock
    lock = ActionLock(timeout_s=5.0)

    # Minimal stubs
    context = Mock()
    context.computer.ensure = Mock(return_value=None)
    context.computer.model = None
    context.computer.tree = None
    context.computer.mapping = None
    context.computer.commissioning = CommissioningRecord()
    context.computer.display_host = None
    context.computer.tree_unavailable = None
    context.computer.unavailable = None
    context.computer.last_observed_at_s = None
    context.computer.observations = 0
    context.computer.unknowns = 0
    context.computer.throttled = 0
    context.computer.tree_reads = 0
    context.computer.last_snapshot = None
    context.computer.lock = lock

    session = Mock()
    session.principal.role.value = "admin"

    # First: unheld lock
    payload = asyncio.run(computer_state(context, session))
    assert payload["action_lock"] == {"held": False, "expiries": 0, "refusals": 0}

    # Second: held lock, and session id must not appear anywhere
    lock.begin("session-a", 100.0)
    payload = asyncio.run(computer_state(context, session))
    action_lock_payload = payload["action_lock"]
    assert isinstance(action_lock_payload, dict)
    assert action_lock_payload["held"] is True
    assert "session-a" not in repr(payload)


def test_computer_state_route_publishes_emergency_stop_payload() -> None:
    """Task 7: the route publishes the emergency stop state and counters."""
    import asyncio
    from unittest.mock import Mock

    from apps.spatial_server.routes.computer import computer_state
    from core.computer.commissioning import CommissioningRecord
    from core.computer.revoke import EmergencyStop, StopSource

    # Build a lock and stop
    lock = ActionLock(timeout_s=5.0)
    stop = EmergencyStop(lock=lock)

    # Minimal stubs
    context = Mock()
    context.computer.ensure = Mock(return_value=None)
    context.computer.model = None
    context.computer.tree = None
    context.computer.mapping = None
    context.computer.commissioning = CommissioningRecord()
    context.computer.display_host = None
    context.computer.tree_unavailable = None
    context.computer.unavailable = None
    context.computer.last_observed_at_s = None
    context.computer.observations = 0
    context.computer.unknowns = 0
    context.computer.throttled = 0
    context.computer.tree_reads = 0
    context.computer.last_snapshot = None
    context.computer.lock = lock
    context.computer.stop = stop

    session = Mock()
    session.principal.role.value = "admin"

    # First: fresh stop, assert whole dict
    payload = asyncio.run(computer_state(context, session))
    assert payload["emergency_stop"] == {
        "stopped": False,
        "stopped_at_s": None,
        "stopped_by": None,
        "engagements": 0,
    }

    # Second: engaged stop, assert field by field
    stop.engage(100.0, StopSource.spoken)
    payload = asyncio.run(computer_state(context, session))
    block = payload["emergency_stop"]
    assert isinstance(block, dict)
    assert block["stopped"] is True
    assert block["stopped_at_s"] == 100.0
    assert block["stopped_by"] == "spoken"  # the value, not the repr of the enum
    assert block["engagements"] == 1
    assert "StopSource" not in repr(payload)  # a member, not the enum object
