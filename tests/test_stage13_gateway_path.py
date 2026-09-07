"""Milestone 1: the pieces connect, and the gateway is the only way in.

Nothing here is a unit test. Each case drives a real `DoGateway.execute` and then
asserts on `FakePointer.injections`, because the only claim worth making is about
what reached the sink — a refusal that still injected would pass any assertion
about a return value.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from apps.spatial_server.computer_runtime import ComputerRuntime
from core.computer.commissioning import CommissioningCheck, CommissioningRecord
from core.computer.mapping import (
    MAPPING_UNKNOWN,
    MappingBasis,
    PointerMapping,
    unknown_mapping,
)
from core.computer.observation import STALE_OBSERVATION, ScreenVersioner
from core.computer.outcome import ActionOutcome, OutcomeSink, UnobservedReason
from core.computer.pointer import (
    CLICK_SKILL,
    OUTSIDE_TARGET,
    REVOKE_SKILL,
    UNKNOWN_TARGET,
    FakePointer,
    PointerBroker,
    PointerTarget,
    register,
)
from core.computer.revoke import EmergencyStop
from core.computer.serialize import ACTION_IN_FLIGHT, ActionLock
from core.do.audit import AuditLog
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine, SkillGate
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal

DISPLAY = PointerTarget(id="display-0", kind="display", width_px=1920, height_px=1080)

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"


class _TargetHost:
    """The `TargetHost` shape: what is on the host's screen right now."""

    def __init__(self, targets: tuple[PointerTarget, ...]) -> None:
        self._targets = targets

    def targets(self) -> tuple[PointerTarget, ...]:
        return self._targets


class Bench:
    """One commissioned station: a real gateway, a fake sink, one display."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        role: Role = Role.admin,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
        mapping: PointerMapping | None = None,
        lock: ActionLock | None = None,
        sink: FakePointer | None = None,
        outcomes: OutcomeSink | None = None,
        gate: SkillGate | None = None,
    ) -> None:
        # Default to an identity mapping that permits clicks, so existing tests work
        if mapping is None:
            mapping = PointerMapping(
                basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
            )
        # Default to a lock with reasonable timeout, so existing tests work
        if lock is None:
            lock = ActionLock(timeout_s=5.0)
        self.lock = lock
        # Create an unheld stop that permits everything by default
        self.stop = EmergencyStop(lock=lock)
        self.sink = sink if sink is not None else FakePointer()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        record = CommissioningRecord()
        for check in CommissioningCheck:
            record.record(check, 1.0)

        # Build the registry, policy, credentials and collaborators exactly
        # the way test_stage10_pointer.py and test_stage3_gateway.py do.
        self.registry = SkillRegistry()
        register(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed, gate=gate)

        salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
        credentials = HashedCredentialStore(
            {
                "who": CredentialRecord(
                    salt_hex=salt_hex,
                    hash_hex=hash_hex,
                    role=role,
                    display_name="Who",
                    iterations=CHEAP,
                )
            }
        )

        # Screen versioner for observation freshness tests (Task 3)
        self.versioner = ScreenVersioner()
        self._observation_count = 0
        self._last_hash: str | None = None

        self.broker = PointerBroker(
            self.sink,
            self.policy,
            _TargetHost((DISPLAY,)),
            commissioning=record,
            observations=self.versioner,
            mapping=mapping,
            lock=self.lock,
            stop=self.stop,
            outcomes=outcomes,
        )
        self.journal = UndoJournal()
        self.gateway = DoGateway(
            SessionStore(credentials),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            {"computer_pointer": self.broker},
            self.audit,
            self.journal,
        )

        self.session = self.gateway.login("who", SECRET, 0.0)
        self.session_id = self.session.id
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

        # Surface the targets to get handles for this session
        self.handles = {
            target.id: handle for handle, target in self.broker.surface(self.session_id)
        }

    @property
    def handle(self) -> str:
        """The handle for display-0."""
        return self.handles[DISPLAY.id]

    def observe(self, *, changed: bool = False) -> None:
        """Simulate a screen observation, moving the version if changed."""
        self._observation_count += 1
        # Generate a hash: same hash if not changed, different if changed
        if changed or self._last_hash is None:
            hash_value = f"hash-{self._observation_count}"
            self._last_hash = hash_value
        else:
            # Use the hash from the last observation (same content)
            hash_value = self._last_hash
        self.versioner.next(hash_value)

    def screen_version(self) -> int:
        """Return the current screen version."""
        return self.versioner.current

    def new_session(self) -> str:
        """Create a second session for cross-session handle tests."""
        session = self.gateway.login("who", SECRET, 100.0)
        return session.id

    def click(self, **arguments: str | bool | float) -> SkillResult:
        """Mint a confirmation, then `execute`. Returns the `SkillResult`."""
        # Auto-add screen_version if not provided (for tests written before Task 3; don't mutate)
        args = dict(arguments)
        if "screen_version" not in args:
            if self.versioner.current == 0:
                self.observe()  # Create first observation
            args["screen_version"] = self.versioner.current
        request = SkillRequest(skill=CLICK_SKILL, arguments=args)
        confirmation_id = self.gateway.request_confirmation(self.session_id, request, 1.0)
        confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
        return self.gateway.execute(self.wire, confirmed, 2.0)

    def click_without_confirmation(self, **arguments: str | bool | float) -> SkillResult:
        """Execute a click without a confirmation to test the refusal."""
        # Auto-add screen_version if not provided (don't mutate)
        args = dict(arguments)
        if "screen_version" not in args:
            if self.versioner.current == 0:
                self.observe()
            args["screen_version"] = self.versioner.current
        request = SkillRequest(skill=CLICK_SKILL, arguments=args)
        return self.gateway.execute(self.wire, request, 1.0)

    def confirm(self, **arguments: str | bool | float) -> str:
        """Mint a confirmation and return its id."""
        # Auto-add screen_version if not provided (don't mutate)
        args = dict(arguments)
        if "screen_version" not in args:
            if self.versioner.current == 0:
                self.observe()
            args["screen_version"] = self.versioner.current
        request = SkillRequest(skill=CLICK_SKILL, arguments=args)
        return self.gateway.request_confirmation(self.session_id, request, 1.0)

    def execute_with(
        self, confirmation_id: str, **arguments: str | bool | float
    ) -> SkillResult:
        """Execute a click with an explicit confirmation id."""
        # Auto-add screen_version if not provided (don't mutate)
        args = dict(arguments)
        if "screen_version" not in args:
            if self.versioner.current == 0:
                self.observe()
            args["screen_version"] = self.versioner.current
        request = SkillRequest(
            skill=CLICK_SKILL, arguments=args, confirmation_id=confirmation_id
        )
        return self.gateway.execute(self.wire, request, 2.0)

    def revoke(self) -> SkillResult:
        """Revoke the session's computer control authority."""
        request = SkillRequest(skill=REVOKE_SKILL)
        return self.gateway.execute(self.wire, request, 3.0)

    def swap_sink(self, new_sink: FakePointer) -> None:
        """Replace the sink (for testing recovery after a sink that raises)."""
        self.sink = new_sink
        self.broker._sink = new_sink


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


def test_a_valid_click_reaches_the_sink_exactly_once(bench: Bench) -> None:
    result = bench.click(target=bench.handle, x_px=100, y_px=200)
    assert result.ok is True
    assert bench.sink.injections == 1
    assert bench.sink.clicks[0] == ((100, 200), DISPLAY.id)


def test_a_handle_for_a_target_this_station_does_not_have_is_refused(bench: Bench) -> None:
    # A handle for a non-existent target is refused.
    result = bench.click(target="invented-handle", x_px=10, y_px=10)
    assert result.ok is False
    assert result.summary == UNKNOWN_TARGET
    assert bench.sink.injections == 0

    # And a handle minted for another session does not resolve either.
    other_session = bench.new_session()
    other_handles = {
        target.id: handle for handle, target in bench.broker.surface(other_session)
    }
    other_handle = other_handles[DISPLAY.id]
    result = bench.click(target=other_handle, x_px=10, y_px=10)
    assert result.ok is False
    assert result.summary == UNKNOWN_TARGET
    assert bench.sink.injections == 0


def test_a_click_outside_the_display_is_refused_before_it_actuates(bench: Bench) -> None:
    result = bench.click(target=bench.handle, x_px=1920, y_px=540)
    assert result.ok is False
    assert result.summary == OUTSIDE_TARGET
    assert bench.sink.injections == 0
    # 1919 is inside; the boundary is exclusive and asserted from both sides.
    inside = bench.click(target=bench.handle, x_px=1919, y_px=1079)
    assert inside.ok is True
    assert bench.sink.injections == 1


def test_a_session_without_the_capability_is_refused(tmp_path: Path) -> None:
    bench = Bench(tmp_path, licensed=EVERY_CAPABILITY - {Capability.computer_control})
    result = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is False
    # The gateway refuses before the handler runs, so the message is the gateway's.
    assert "computer.control" in result.summary
    assert bench.sink.injections == 0


def test_a_click_with_no_confirmation_is_refused(bench: Bench) -> None:
    result = bench.click_without_confirmation(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is False
    # The gateway refuses before the handler runs, so the message is the gateway's.
    assert "confirm" in result.summary.lower()
    assert bench.sink.injections == 0


def test_a_confirmation_is_single_use(bench: Bench) -> None:
    confirmation = bench.confirm(target=bench.handle, x_px=10, y_px=10)
    first = bench.execute_with(confirmation, target=bench.handle, x_px=10, y_px=10)
    second = bench.execute_with(confirmation, target=bench.handle, x_px=10, y_px=10)
    assert first.ok is True
    assert second.ok is False
    assert bench.sink.injections == 1


def test_a_revoked_session_cannot_click_again(bench: Bench) -> None:
    assert bench.click(target=bench.handle, x_px=10, y_px=10).ok is True
    bench.revoke()
    after = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert after.ok is False
    assert bench.sink.injections == 1


def test_every_attempt_is_audited_whether_it_landed_or_not(bench: Bench) -> None:
    bench.click(target=bench.handle, x_px=10, y_px=10)
    bench.click(target=bench.handle, x_px=5000, y_px=10)
    # Look for the pointer-level audit events: computer.click and computer.refused.
    all_entries = bench.audit.read_all()
    click_events = [e for e in all_entries if e.get("event") == "computer.click"]
    refused_events = [e for e in all_entries if e.get("event") == "computer.refused"]
    # One succeeded, one was refused at the pointer level.
    assert len(click_events) == 1
    assert click_events[0]["allowed"] is True
    assert len(refused_events) == 1
    assert refused_events[0]["allowed"] is False
    assert refused_events[0]["reason"] == OUTSIDE_TARGET


def test_a_click_quoting_a_superseded_observation_never_reaches_the_sink(tmp_path: Path) -> None:
    """The stale demo. Observation 1 authorised the coordinate; the screen is at
    2; the gateway refuses and the sink is NOT CALLED."""
    bench = Bench(tmp_path)
    handle = bench.handle
    bench.observe()  # -> version 1 on this bench's versioner
    quoted = bench.screen_version()
    bench.observe(changed=True)  # -> 2
    result = bench.click(target=handle, x_px=100, y_px=200, screen_version=quoted)
    assert result.ok is False
    assert STALE_OBSERVATION in result.summary
    assert bench.sink.injections == 0
    # And the fresh version still works, so the refusal is about staleness and
    # not about the argument being present at all.
    fresh = bench.click(
        target=handle, x_px=100, y_px=200, screen_version=bench.screen_version()
    )
    assert fresh.ok is True
    assert bench.sink.injections == 1

    # B2: A coordinate that is BOTH stale AND outside the target must be refused
    # for staleness, not geometry. This pins the freshness-before-geometry ordering.
    stale_and_outside = bench.click(
        target=handle, x_px=5000, y_px=10, screen_version=quoted
    )
    assert stale_and_outside.ok is False
    # Freshness is asked before geometry: an out-of-target stale click must be
    # reported as stale, not as out-of-target.
    assert STALE_OBSERVATION in stale_and_outside.summary
    assert OUTSIDE_TARGET not in stale_and_outside.summary
    assert bench.sink.injections == 1  # unchanged from the fresh click above


def test_omitting_screen_version_is_refused_before_the_handler_runs(tmp_path: Path) -> None:
    """B1(a): A click without screen_version is refused by the policy layer."""
    bench = Bench(tmp_path)
    # Manually build a request without screen_version to bypass the Bench helper's auto-injection
    request = SkillRequest(
        skill=CLICK_SKILL,
        arguments={"target": bench.handle, "x_px": 10, "y_px": 10},
    )
    confirmation_id = bench.gateway.request_confirmation(bench.session_id, request, 1.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    result = bench.gateway.execute(bench.wire, confirmed, 2.0)
    assert result.ok is False
    assert "Missing argument" in result.summary
    assert "screen_version" in result.summary
    assert bench.sink.injections == 0


def test_a_direct_drive_with_no_screen_version_refuses_as_never_observed(tmp_path: Path) -> None:
    """B1(b): GatedPointer.drive with screen_version=None and observations present."""
    from core.computer.observation import StaleObservation
    from core.computer.pointer import GatedPointer, PointerTarget
    from core.do.audit import AuditLog
    from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
    from core.do.policy import PolicyEngine
    from core.do.registry import SkillRegistry
    from core.do.session import SessionStore

    sink = FakePointer()
    versioner = ScreenVersioner()
    versioner.next("initial")  # Create an observation so observations source is not None

    registry = SkillRegistry()
    register(registry)
    policy = PolicyEngine(registry, licensed=EVERY_CAPABILITY)

    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    credentials = HashedCredentialStore({
        "test": CredentialRecord(
            salt_hex=salt_hex, hash_hex=hash_hex, role=Role.admin,
            display_name="Test", iterations=CHEAP
        )
    })
    sessions = SessionStore(credentials)
    session = sessions.login("test", SECRET, 0.0)

    audit = AuditLog(tmp_path / "direct-audit.jsonl")

    gate = GatedPointer(
        sink, policy, session=session, audit=audit, observations=versioner
    )

    target = PointerTarget(id="display-0", kind="display", width_px=1920, height_px=1080)
    # Create a confirmation so _may_act passes through to the observation check
    request = SkillRequest(skill=CLICK_SKILL, arguments={"target": "handle-1"})
    confirmation_id = policy.confirmations.issue(session.id, request, 1.0)
    confirmed_request = request.model_copy(update={"confirmation_id": confirmation_id})

    refusal = gate.drive(
        confirmed_request, 1.0, target=target, action="click", path_px=((100, 200),), screen_version=None
    )

    assert refusal is not None
    assert StaleObservation.never_observed.value in refusal
    assert sink.injections == 0


def test_bench_observe_helper_keeps_version_stable_across_repeated_unchanged_observations(
    tmp_path: Path,
) -> None:
    """The Bench.observe() helper must not spuriously bump the version on the third observation.

    This pins the N1 fix: the original hash derivation `f"hash-{self._observation_count - 1}"`
    only coincided with the stored hash while every prior observation was changed. On the third
    unchanged observation it would spuriously move the version.
    """
    bench = Bench(tmp_path)
    # First observation
    bench.observe()
    assert bench.screen_version() == 1

    # Second observation, unchanged — version must stay 1
    bench.observe()
    assert bench.screen_version() == 1

    # Changed observation — version moves to 2
    bench.observe(changed=True)
    assert bench.screen_version() == 2

    # Fourth observation, unchanged — version must stay 2 (this is where the bug lived)
    bench.observe()
    assert bench.screen_version() == 2


def test_a_click_on_a_station_with_no_verified_mapping_does_not_actuate(tmp_path: Path) -> None:
    bench = Bench(tmp_path, mapping=unknown_mapping())
    result = bench.click(target=bench.handle, x_px=100, y_px=200)
    assert result.ok is False
    assert result.summary == MAPPING_UNKNOWN
    assert bench.sink.injections == 0


def test_a_click_with_mapping_none_refuses_before_calling_device_path(tmp_path: Path) -> None:
    """C2: the mapping=None branch is reachable and refuses without calling mapping methods.

    This is the state of every desk in this repository today: no broker passes a mapping.
    The gate must refuse with MAPPING_UNKNOWN rather than calling device_path on None.
    """
    from core.computer.pointer import (
        CLICK_SKILL,
        FakePointer,
        GatedPointer,
        PointerTarget,
        register,
    )
    from core.do.audit import AuditLog
    from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
    from core.do.policy import PolicyEngine
    from core.do.registry import SkillRegistry, SkillRequest
    from core.do.session import SessionStore
    from core.do.tokens import Capability

    # Build the gate directly with mapping=None (not unknown_mapping)
    sink = FakePointer()
    registry = SkillRegistry()
    register(registry)
    policy = PolicyEngine(registry, licensed=frozenset({Capability.computer_control}))
    salt_hex, hash_hex = hash_secret("secret", iterations=12)
    store = SessionStore(
        HashedCredentialStore(
            {
                "who": CredentialRecord(
                    salt_hex=salt_hex,
                    hash_hex=hash_hex,
                    role=Role.admin,
                    display_name="Who",
                    iterations=12,
                )
            }
        )
    )
    session = store.login("who", "secret", 0.0)
    audit = AuditLog(tmp_path / "audit.jsonl")

    gate = GatedPointer(
        sink, policy, session=session, audit=audit, mapping=None
    )

    # Build the request with a confirmation
    target = PointerTarget(id="window-1", kind="window", width_px=800, height_px=600)
    arguments = {"target": "handle-1"}
    request = SkillRequest(skill=CLICK_SKILL, arguments=arguments)
    confirmation_id = policy.confirmations.issue(session.id, request, 1.0)
    confirmed_request = SkillRequest(
        skill=CLICK_SKILL, arguments=arguments, confirmation_id=confirmation_id
    )

    # Drive the gate
    refusal = gate.drive(
        confirmed_request, 2.0, target=target, action="click", path_px=[(100, 100)]
    )

    # Must refuse with MAPPING_UNKNOWN
    assert refusal is not None
    assert refusal == MAPPING_UNKNOWN
    # The proof that matters: the sink was never reached
    assert sink.injections == 0


def test_a_verified_mapping_scales_the_point_that_reaches_the_sink(tmp_path: Path) -> None:
    bench = Bench(
        tmp_path,
        mapping=PointerMapping(
            basis=MappingBasis.configured_scale, scale=2.0, accuracy_px=0.5
        ),
    )
    assert bench.click(target=bench.handle, x_px=100, y_px=200).ok is True
    assert bench.sink.clicks[0] == ((200, 400), DISPLAY.id)


def test_observation_freshness_is_checked_before_mapping(tmp_path: Path) -> None:
    """B2: staleness must be reported before mapping_unknown, pinning the gate order.

    A click that is BOTH stale AND on a station with no verified mapping must be
    refused for staleness, not for the missing mapping. This pins the ordering:
    freshness before mapping.
    """
    bench = Bench(tmp_path, mapping=unknown_mapping())
    handle = bench.handle
    # Take an observation and quote it
    bench.observe()
    quoted_version = bench.screen_version()
    # Supersede that observation
    bench.observe(changed=True)
    # Click with the superseded version
    result = bench.click(target=handle, x_px=100, y_px=200, screen_version=quoted_version)
    # Must be refused for staleness, not for mapping
    assert result.ok is False
    assert STALE_OBSERVATION in result.summary
    assert MAPPING_UNKNOWN not in result.summary
    assert bench.sink.injections == 0


def test_a_sink_that_raises_does_not_leave_the_lock_held(tmp_path: Path) -> None:
    """The finally block ensures the lock is released even when the sink raises."""

    class _RaisingPointer(FakePointer):
        def click(self, point_px: tuple[int, int], target_id: str) -> None:
            raise RuntimeError("Sink failed")

    bench = Bench(tmp_path, sink=_RaisingPointer())
    with pytest.raises(RuntimeError):
        bench.click(target=bench.handle, x_px=10, y_px=10)
    assert bench.lock.holder is None
    # And the next click is not refused as in-flight.
    bench.swap_sink(FakePointer())
    assert bench.click(target=bench.handle, x_px=10, y_px=10).ok is True


def test_a_reentrant_click_from_inside_a_sink_is_refused(tmp_path: Path) -> None:
    """The only way to observe interleaving on a synchronous gateway: a sink that
    calls back in. It stands in for the async adapter Task 9 introduces."""

    class _ReentrantPointer(FakePointer):
        def __init__(self, bench: Bench) -> None:
            super().__init__()
            self.bench = bench
            self.inner: list[SkillResult] = []

        def click(self, point_px: tuple[int, int], target_id: str) -> None:
            super().click(point_px, target_id)
            # Try to click again while we're still in the first click
            self.inner.append(self.bench.click(target=self.bench.handle, x_px=1, y_px=1))

    bench = Bench(tmp_path)
    reentrant_sink = _ReentrantPointer(bench)
    bench.swap_sink(reentrant_sink)
    outer = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert outer.ok is True
    assert len(reentrant_sink.inner) == 1
    assert reentrant_sink.inner[0].ok is False
    assert reentrant_sink.inner[0].summary == ACTION_IN_FLIGHT


def test_an_earlier_refusal_leaves_the_lock_untouched(tmp_path: Path) -> None:
    """The lock is checked last, so a click refused by any earlier gate must never
    have touched it. This pins the ordering: if the lock block is moved above the
    mapping block, `refusals` rises from 0 to 1."""
    bench = Bench(tmp_path, mapping=unknown_mapping())
    result = bench.click(target=bench.handle, x_px=100, y_px=200)
    assert result.summary == MAPPING_UNKNOWN
    assert bench.lock.holder is None
    assert bench.lock.refusals == 0
    assert bench.sink.injections == 0


def test_a_stopped_station_refuses_a_click_and_the_sink_is_not_reached(tmp_path: Path) -> None:
    """Task 7: A stopped station refuses clicks."""
    from core.computer.revoke import REVOKED_MESSAGE, StopSource

    bench = Bench(tmp_path)
    # First click succeeds
    assert bench.click(target=bench.handle, x_px=10, y_px=10).ok is True
    assert bench.sink.injections == 1
    # Stop the station
    bench.stop.engage(200.0, StopSource.spoken)
    # Second click is refused
    after = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert after.ok is False
    assert after.summary == REVOKED_MESSAGE
    # Sink was not reached
    assert bench.sink.injections == 1


def test_a_revoke_skill_engages_the_station_stop_as_well_as_the_sink(tmp_path: Path) -> None:
    """Task 7: Revoking engages the emergency stop."""
    from core.computer.revoke import StopSource

    bench = Bench(tmp_path)
    result = bench.revoke()
    assert result.ok is True
    assert bench.stop.engaged is True
    assert bench.stop.engaged_by is StopSource.skill
    assert bench.sink.revocations == 1


def test_a_stopped_station_still_accepts_a_revoke(tmp_path: Path) -> None:
    """Task 7: Stopping twice is permitted."""
    from core.computer.revoke import StopSource

    bench = Bench(tmp_path)
    bench.stop.engage(1.0, StopSource.spoken)
    assert bench.revoke().ok is True
    assert bench.stop.engagements == 2


def test_the_stop_is_checked_before_commissioning(tmp_path: Path) -> None:
    """Task 7: The stop is checked first, even before commissioning."""
    from core.computer.commissioning import NOT_COMMISSIONED, CommissioningRecord
    from core.computer.revoke import REVOKED_MESSAGE, StopSource

    # Create a stopped, uncommissioned station
    bench = Bench(tmp_path)
    # Replace commissioning with an empty one (not commissioned)
    bench.broker._commissioning = CommissioningRecord()
    bench.stop.engage(1.0, StopSource.spoken)
    # Click should be refused as REVOKED, not NOT_COMMISSIONED
    result = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is False
    assert result.summary == REVOKED_MESSAGE
    assert NOT_COMMISSIONED not in result.summary


def test_engaging_the_stop_drops_a_held_lock(tmp_path: Path) -> None:
    """Task 7: Engaging the stop drops the action lock."""
    from core.computer.revoke import StopSource

    bench = Bench(tmp_path)
    # Begin a lock manually
    bench.lock.begin(bench.session_id, 10.0)
    assert bench.lock.holder is not None
    # Engage the stop
    bench.stop.engage(11.0, StopSource.spoken)
    # Lock is dropped
    assert bench.lock.holder is None
    assert bench.lock.expiries == 0  # Not an expiry, a deliberate drop


def test_the_gateway_is_the_only_entry_point_to_the_sink() -> None:
    """No module outside `core/computer/pointer.py` may call a `PointerSink` method.

    `ast`, not grep: a docstring mentioning `.click(` would satisfy a grep.
    Detection is by METHOD NAME ALONE — any receiver can call these methods, so a call via
    `self._driver.click(...)` is caught just as surely as `sink.click(...)`.
    """
    repo_root = Path(__file__).resolve().parents[1]

    # R2-2: Read the PointerSink protocol methods from the Protocol definitions
    # PointerSink in core/computer/pointer.py + HostInputSink in core/input/host.py
    def read_protocol_methods(module_path: Path, class_name: str) -> set[str]:
        """Extract method names from a Protocol class definition."""
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or node.name != class_name:
                continue
            methods = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and not item.name.startswith("_"):
                    methods.add(item.name)
            return methods
        return set()

    pointer_methods = read_protocol_methods(
        repo_root / "core" / "computer" / "pointer.py", "PointerSink"
    )
    host_methods = read_protocol_methods(repo_root / "core" / "input" / "host.py", "HostInputSink")
    sink_methods = pointer_methods | host_methods

    # The derived set must be non-empty and contain the expected core methods
    assert 3 <= len(sink_methods) <= 10, f"Expected 3-10 methods, got {len(sink_methods)}: {sink_methods}"
    assert {"move", "click", "drag"} <= sink_methods, f"Missing core methods in {sink_methods}"

    # R2-1/R3: Explicit allowlist of legitimate call sites with expected counts
    # Each entry: (file, method) -> count, with a comment explaining why it's legitimate
    ALLOWLIST: dict[tuple[str, str], int] = {
        # GatedPointer._sink calls in core/computer/pointer.py
        ("core/computer/pointer.py", "move"): 1,  # GatedPointer.drive for move action
        ("core/computer/pointer.py", "click"): 1,  # GatedPointer.drive for click action
        ("core/computer/pointer.py", "drag"): 1,  # GatedPointer.drive for drag action
        ("core/computer/pointer.py", "press_combination"): 1,  # GatedPointer.press
        ("core/computer/pointer.py", "revoke"): 2,  # GatedPointer.revoke + handler (L286, L483)
        # GatedHost._sink calls in core/input/host.py (Stage 7 host input)
        ("core/input/host.py", "type_text"): 2,  # GatedHost.type_text + handler (L189, L333)
        ("core/input/host.py", "click"): 2,  # GatedHost.click + handler (L210, L355)
        ("core/input/host.py", "revoke"): 2,  # GatedHost.revoke + handler (L227, L370)
        # False positives: method names that appear in other contexts, not sink calls
        ("apps/spatial_server/cast_runtime.py", "move"): 1,  # controller.move for cast panes
        ("apps/spatial_server/do_runtime.py", "revoke"): 2,  # LicenceState.revoke for safe mode
        ("core/input/feedback.py", "click"): 1,  # interaction feedback, not host input
        ("core/shell/controller.py", "move"): 1,  # shell window operations
        ("core/shell/skills.py", "move"): 1,  # shell skills calling controller
        ("core/computer/browser.py", "click"): 2,  # BrowserAdapter operations, not pointer sink
        ("core/interaction/three_d.py", "move"): 1,  # 3D gesture operations
    }
    # The allowlist must not be empty
    assert 1 <= len(ALLOWLIST) <= 20, f"Expected 1-20 allowlist entries, got {len(ALLOWLIST)}"

    # R2-3: Scan directories, asserting each exists and yields files
    directories = ["apps", "ai", "providers", "devices", "transport", "core"]
    files_by_directory: dict[str, int] = {}
    observed_counts: dict[tuple[str, str], int] = {}
    offenders: list[str] = []

    for directory in directories:
        dir_path = repo_root / directory
        # R2-3: Assert directory exists, do not silently skip
        assert dir_path.exists(), f"Expected directory {directory} to exist at {dir_path}"
        files_in_dir = 0

        for path in dir_path.rglob("*.py"):
            files_in_dir += 1
            relative = str(path.relative_to(repo_root))
            tree = ast.parse(path.read_text(encoding="utf-8"))

            for node in ast.walk(tree):
                # Look for calls to any of the sink methods
                if not isinstance(node, ast.Call):
                    continue
                if not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr not in sink_methods:
                    continue

                # Found a call to a sink method - check if it's in the allowlist
                call_site = (relative, node.func.attr)
                if call_site in ALLOWLIST:
                    observed_counts[call_site] = observed_counts.get(call_site, 0) + 1
                else:
                    # This is an unauthorized call
                    offenders.append(f"{relative}:{node.lineno} ({node.func.attr})")

        # R2-3: Each directory must have yielded at least one file
        assert files_in_dir >= 1, f"Directory {directory} yielded no Python files"
        files_by_directory[directory] = files_in_dir

    # R3: Assert observed counts match expected counts exactly
    for call_site, expected_count in ALLOWLIST.items():
        observed = observed_counts.get(call_site, 0)
        assert observed == expected_count, (
            f"Count mismatch for {call_site}: expected {expected_count}, observed {observed}"
        )

    # The core assertion: no unauthorized calls
    assert offenders == [], f"Unauthorized sink calls found: {offenders}"

    # Per-directory file counts as positive verification
    assert all(count >= 1 for count in files_by_directory.values()), (
        f"Some directories had zero files: {files_by_directory}"
    )


class _ScreenThatMoves(FakePointer):
    """A host whose screen changes as a consequence of the click, and is re-read.

    The one shape in which `worked` is reachable: the desk saw the version move
    between the reading it took before actuating and the one it took after.
    """

    def __init__(self, bench_holder: list[Bench]) -> None:
        super().__init__()
        self._bench_holder = bench_holder

    def click(self, point_px: tuple[int, int], source_id: str) -> None:
        super().click(point_px, source_id)
        self._bench_holder[0].observe(changed=True)


def test_an_unobservable_click_is_ok_with_an_unobserved_outcome(bench: Bench) -> None:
    """The case the whole module exists for: the click landed and nothing was seen.

    `ok` is whether the gateway allowed and performed the request, so this is an
    `ok: True` with a `data` a caller must read. `ok: False` here would be the
    collapse the three outcomes exist to prevent, and would make a caller click again.
    """
    result = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is True
    assert result.data is not None
    assert result.data["outcome"] == ActionOutcome.unobserved.value
    assert result.data["injected"] is True
    assert result.data["unobserved_reason"] == UnobservedReason.version_did_not_move.value
    # The proof it is not a failure: the input really reached the host.
    assert bench.sink.injections == 1


def test_a_click_whose_screen_moved_is_reported_as_worked(tmp_path: Path) -> None:
    holder: list[Bench] = []
    bench = Bench(tmp_path, sink=_ScreenThatMoves(holder))
    holder.append(bench)
    result = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is True
    assert result.data is not None
    assert result.data["outcome"] == ActionOutcome.worked.value
    assert result.data["injected"] is True
    # A `worked` outcome carries no reason, and the validator refuses one.
    assert "unobserved_reason" not in result.data
    assert bench.sink.injections == 1


def test_a_refused_click_is_the_one_honest_failure(bench: Bench) -> None:
    result = bench.click(target=bench.handle, x_px=5000, y_px=10)
    assert result.ok is False
    assert result.summary == OUTSIDE_TARGET
    assert result.data is not None
    assert result.data["outcome"] == ActionOutcome.failed.value
    assert result.data["injected"] is False
    assert bench.sink.injections == 0


def test_the_three_outcome_counters_move_apart(tmp_path: Path) -> None:
    """One action of each kind, through `DoGateway.execute`, over the real runtime.

    `ComputerRuntime` is the `OutcomeSink` a commissioned desk hands the broker, and
    the three counters are what `GET /api/computer/state` publishes. Counted apart on
    the `machine_pass` / `operator_resolved` precedent: merging `unobserved` into
    `failed` destroys the one number that says whether this desk can see what it does.
    """
    runtime = ComputerRuntime()
    holder: list[Bench] = []
    bench = Bench(tmp_path, sink=_ScreenThatMoves(holder), outcomes=runtime)
    holder.append(bench)
    counts = (runtime.actions_worked, runtime.actions_failed, runtime.actions_unobserved)
    assert counts == (0, 0, 0)

    # `worked`: the sink moves the screen's version, so the desk saw its own effect.
    assert bench.click(target=bench.handle, x_px=10, y_px=10).ok is True
    # `failed`: refused for geometry, so nothing was injected at all.
    assert bench.click(target=bench.handle, x_px=5000, y_px=10).ok is False
    # `unobserved`: it landed, and the screen did not move for us to see it.
    bench.swap_sink(FakePointer())
    assert bench.click(target=bench.handle, x_px=11, y_px=11).ok is True

    assert (
        runtime.actions_worked,
        runtime.actions_failed,
        runtime.actions_unobserved,
    ) == (1, 1, 1)


def test_a_caller_without_the_capability_is_refused_before_the_station_stop(tmp_path: Path) -> None:
    """The gateway evaluates policy before it reaches any handler, so a capability
    refusal precedes the stop — deliberately. A principal with no authority over the
    pointer must not learn whether this station's stop is engaged."""
    from core.computer.revoke import REVOKED_MESSAGE, StopSource
    from core.do.tokens import Capability

    # Build a bench without the capability AND stopped
    bench = Bench(tmp_path, licensed=EVERY_CAPABILITY - {Capability.computer_control})
    bench.stop.engage(1.0, StopSource.spoken)
    result = bench.click(target=bench.handle, x_px=10, y_px=10)
    assert result.ok is False
    # Gateway refuses for capability, not stop
    assert "computer.control" in result.summary
    assert REVOKED_MESSAGE not in result.summary
    # Sink was not reached
    assert bench.sink.injections == 0
