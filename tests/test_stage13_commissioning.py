"""Commissioning is a state a station reaches, not a flag somebody sets.

Every assertion here is bounded from both sides: an empty record has *seven*
things missing, not "some", because "at least one" would stay green if a check
were deleted from the enum.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.computer.commissioning import (
    NOT_COMMISSIONED,
    CommissioningCheck,
    CommissioningRecord,
    CommissioningState,
)


def test_a_fresh_station_is_not_commissioned_and_says_what_is_missing() -> None:
    record = CommissioningRecord()
    assert record.state is CommissioningState.not_commissioned
    assert len(record.missing) == 7
    assert set(record.missing) == set(CommissioningCheck)


def test_recording_every_check_commissions_the_station() -> None:
    record = CommissioningRecord()
    for index, check in enumerate(CommissioningCheck):
        record.record(check, 100.0 + index)
    assert record.missing == ()
    assert record.state is CommissioningState.commissioned
    assert record.recorded_at(CommissioningCheck.hardware_present) == 100.0


def test_six_of_seven_is_still_not_commissioned() -> None:
    record = CommissioningRecord()
    checks = list(CommissioningCheck)
    for check in checks[:-1]:
        record.record(check, 10.0)
    assert len(record.missing) == 1
    assert record.missing == (checks[-1],)
    assert record.state is CommissioningState.not_commissioned


def test_an_uncommissioned_station_refuses_every_computer_skill_by_name() -> None:
    record = CommissioningRecord()
    refusal = record.permits("computer.click")
    assert refusal == NOT_COMMISSIONED
    assert record.permits("computer.move") == NOT_COMMISSIONED
    assert record.permits("computer.drag") == NOT_COMMISSIONED


def test_revocation_is_reachable_on_an_uncommissioned_station() -> None:
    # Turning something off must never need a commissioning step. A station that
    # cannot be stopped until it is fully commissioned is the wrong way round.
    record = CommissioningRecord()
    assert record.permits("computer.revoke") is None


def test_a_commissioned_station_permits_the_driving_skills() -> None:
    record = CommissioningRecord()
    for check in CommissioningCheck:
        record.record(check, 1.0)
    assert record.permits("computer.click") is None
    assert record.permits("computer.drag") is None


def test_recording_the_same_check_twice_keeps_the_first_moment() -> None:
    record = CommissioningRecord()
    record.record(CommissioningCheck.display_configured, 5.0)
    record.record(CommissioningCheck.display_configured, 9.0)
    assert record.recorded_at(CommissioningCheck.display_configured) == 5.0


def test_the_state_enum_has_no_third_value_that_could_read_as_permission() -> None:
    # A `partially_commissioned` or `pending` member is the defect this asserts
    # against: three values invite a caller to treat two of them as good enough.
    assert len(list(CommissioningState)) == 2
    assert {member.value for member in CommissioningState} == {
        "not_commissioned",
        "commissioned",
    }


def test_no_check_can_be_asserted_by_hand_from_the_server() -> None:
    """Every check is recorded by whatever proved it. A module under `apps/` that
    writes a check it did not verify would commission a station on a promise."""
    source = Path("core/computer/commissioning.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    methods = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    }
    assert "record" in methods
    for forbidden in ("commission", "force", "override", "assume", "skip"):
        assert forbidden not in methods


def test_the_record_takes_a_moment_rather_than_reading_a_clock() -> None:
    source = Path("core/computer/commissioning.py").read_text(encoding="utf-8")
    assert "import time" not in source
    assert "monotonic" not in source
    with pytest.raises(TypeError):
        CommissioningRecord().record(CommissioningCheck.hardware_present)  # type: ignore[call-arg]


def test_the_gated_pointer_refuses_a_click_on_an_uncommissioned_station(
    tmp_path: Path,
) -> None:
    from core.computer.mapping import MappingBasis, PointerMapping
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

    # Build the gate using the same harness pattern as test_stage10_pointer.py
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
    # Default mapping that would otherwise permit clicks
    mapping = PointerMapping(
        basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
    )

    gate = GatedPointer(
        sink, policy, session=session, audit=audit, commissioning=CommissioningRecord(), mapping=mapping
    )

    # Build the request with a confirmation
    target = PointerTarget(id="window-1", kind="window", width_px=800, height_px=600)
    arguments = {"target": "handle-1"}
    request = SkillRequest(skill=CLICK_SKILL, arguments=arguments)
    confirmation_id = policy.confirmations.issue(session.id, request, 1.0)
    confirmed_request = SkillRequest(
        skill=CLICK_SKILL, arguments=arguments, confirmation_id=confirmation_id
    )

    # Drive the gate and assert on the refusal
    refusal = gate.drive(
        confirmed_request, 2.0, target=target, action="click", path_px=[(100, 100)]
    )
    assert refusal == NOT_COMMISSIONED
    # The proof that matters: the sink was never reached.
    assert sink.injections == 0


def test_runtime_builds_a_commissioning_record_even_when_computer_use_is_off() -> None:
    """Finding 5: the runtime field must exist after ensure runs."""
    from unittest.mock import MagicMock

    from apps.spatial_server.computer_runtime import ComputerRuntime

    # Test with computer_use_enabled=False
    runtime = ComputerRuntime()
    mock_context = MagicMock()

    # Patch settings to have computer_use_enabled=False
    from unittest.mock import patch
    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None
        runtime.ensure(mock_context)

    assert runtime.commissioning is not None
    assert runtime.commissioning.state is CommissioningState.not_commissioned
    assert len(runtime.commissioning.missing) == 7


def test_always_permitted_is_exactly_revoke_and_nothing_else() -> None:
    """Finding 6: pin ALWAYS_PERMITTED membership."""
    from core.computer.commissioning import ALWAYS_PERMITTED
    from core.computer.pointer import CLICK_SKILL, REVOKE_SKILL

    assert ALWAYS_PERMITTED == frozenset({REVOKE_SKILL})
    assert CLICK_SKILL not in ALWAYS_PERMITTED


def test_commissioning_checks_are_pinned_by_name() -> None:
    """Finding 6: pin the seven check enum members."""
    assert len(CommissioningCheck) == 7
    assert set(CommissioningCheck) == {
        CommissioningCheck.hardware_present,
        CommissioningCheck.display_configured,
        CommissioningCheck.screen_capture_verified,
        CommissioningCheck.pointer_adapter_verified,
        CommissioningCheck.coordinate_mapping_verified,
        CommissioningCheck.revocation_verified,
        CommissioningCheck.operator_identity_configured,
    }


def test_computer_state_route_publishes_commissioning(tmp_path: Path) -> None:
    """Finding 5: the route calls GET /api/computer/state and publishes commissioning."""
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from apps.spatial_server.routes.computer import computer_state
    from core.do.identity import Principal
    from core.do.session import Session

    # Create a mock context with a real ComputerRuntime
    mock_context = MagicMock()
    runtime = ComputerRuntime()
    runtime.built = False  # Will be built by ensure
    mock_context.computer = runtime

    # Create a mock session
    from core.do.identity import Role
    principal = Principal(id="ada", display_name="Ada", role=Role.admin, active=True)
    session = Session(
        id="test-session",
        principal=principal,
        created_at_s=0.0,
        expires_at_s=1000.0,
        last_seen_at_s=0.0,
    )

    with (
        patch("apps.spatial_server.routes.computer.screen_view", return_value=None),
        patch("apps.spatial_server.routes.computer.settings") as mock_settings,
    ):
        mock_settings.computer_use_enabled = False
        mock_settings.computer_screen_interval_s = 1.0
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None

        # Call the route handler directly
        import asyncio
        result = asyncio.run(computer_state(mock_context, session))

    # Assert commissioning is in the payload
    assert isinstance(result, dict)
    payload: dict[str, object] = result
    assert "commissioning" in payload
    commissioning_data = payload["commissioning"]
    assert isinstance(commissioning_data, dict)
    assert commissioning_data["state"] == "not_commissioned"
    missing = commissioning_data["missing"]
    assert isinstance(missing, tuple)
    assert len(missing) == 7


def test_an_uncommissioned_station_refuses_app_and_browser_skills() -> None:
    """Finding 7: the gate covers apps.* and browser.* skills too."""
    import tempfile
    from pathlib import Path

    from core.computer.apps import LAUNCH_SKILL, AppBroker, FakeWindows
    from core.computer.browser import NAVIGATE_SKILL, BrowserBroker, FakeBrowser
    from core.computer.models import WindowInfo
    from core.do.audit import AuditLog
    from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
    from core.do.policy import PolicyEngine
    from core.do.registry import SkillContext, SkillRegistry, SkillRequest
    from core.do.session import SessionStore
    from core.do.tokens import Capability
    from core.do.untrusted import UntrustedText

    record = CommissioningRecord()
    registry = SkillRegistry()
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

    # Test apps broker
    from core.computer.apps import reauthorise as apps_reauthorise
    from core.do.untrusted import UntrustedSource
    window = WindowInfo(
        handle="w1",
        title=UntrustedText(value="test", source=UntrustedSource.host_screen),
        width_px=800,
        height_px=600,
        focused=False,
    )
    apps_broker = AppBroker(FakeWindows(window), policy, commissioning=record)
    with tempfile.TemporaryDirectory() as tmpdir:
        context = SkillContext(
            session=session,
            brokers={},
            audit=AuditLog(Path(tmpdir) / "audit.jsonl"),
            now_s=1.0,
        )
        launch_request = SkillRequest(skill=LAUNCH_SKILL, arguments={})
        refusal = apps_reauthorise(apps_broker, context, launch_request)
        assert refusal == NOT_COMMISSIONED

    # Test browser broker
    from core.computer.browser import reauthorise as browser_reauthorise
    browser_broker = BrowserBroker(FakeBrowser(), policy, commissioning=record)
    navigate_request = SkillRequest(skill=NAVIGATE_SKILL, arguments={})
    refusal = browser_reauthorise(browser_broker, context, navigate_request)
    assert refusal == NOT_COMMISSIONED


def test_the_gated_pointer_clicks_once_the_station_is_commissioned(
    tmp_path: Path,
) -> None:
    from core.computer.mapping import MappingBasis, PointerMapping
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

    record = CommissioningRecord()
    for check in CommissioningCheck:
        record.record(check, 1.0)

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
    # Default mapping that permits clicks
    mapping = PointerMapping(
        basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
    )

    gate = GatedPointer(sink, policy, session=session, audit=audit, commissioning=record, mapping=mapping)

    target = PointerTarget(id="window-1", kind="window", width_px=800, height_px=600)
    arguments = {"target": "handle-1"}
    request = SkillRequest(skill=CLICK_SKILL, arguments=arguments)
    confirmation_id = policy.confirmations.issue(session.id, request, 1.0)
    confirmed_request = SkillRequest(
        skill=CLICK_SKILL, arguments=arguments, confirmation_id=confirmation_id
    )

    refusal = gate.drive(
        confirmed_request, 2.0, target=target, action="click", path_px=[(100, 100)]
    )
    assert refusal is None
    assert sink.injections == 1
