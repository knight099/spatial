"""Phase one has a mouse, and nothing else.

The inventory assertion is the whole scope statement: keyboard, applications and
browser are excluded because they are *not registered*, not because a flag is off.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from core.computer.pointer import (
    CLICK_SKILL,
    DRAG_SKILL,
    MOVE_SKILL,
    REVOKE_SKILL,
    register_pointer,
)
from core.config import settings
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry
from core.do.tokens import EVERY_CAPABILITY

if TYPE_CHECKING:
    from apps.spatial_server.context import ServerContext

PHASE_ONE = {MOVE_SKILL, CLICK_SKILL, DRAG_SKILL, REVOKE_SKILL}

#: Repo-relative, like every sibling walk in the Stage 13 suite: a cwd-relative `Path` finds no
#: files when pytest is run from anywhere but the repository root, and an empty walk satisfies
#: every negative assertion inside it.
REPO = Path(__file__).resolve().parent.parent


def test_a_running_desk_registers_exactly_four_pointer_skills() -> None:
    registry = SkillRegistry()
    register_pointer(registry)
    names = set(registry.names())
    assert names == PHASE_ONE
    assert len(names) == 4


def test_no_keyboard_application_or_browser_skill_is_registered() -> None:
    registry = SkillRegistry()
    register_pointer(registry)
    # Every name here is a skill that really exists somewhere in the tree — three of them once
    # were not (`computer.press`, `computer.focus_app`, `computer.close_app` are no skill's
    # name), and an assertion that a non-existent name is unregistered holds however the code
    # changes. `computer.key_combination` is the one that matters: it is defined in the same
    # module as the four and excluded only by not being in `PHASE_ONE_SKILLS`.
    for absent in (
        "computer.key_combination",
        "input.type",
        "computer.focus_window",
        "computer.close_window",
        "computer.launch_app",
        "computer.list_windows",
        "browser.read",
        "browser.navigate",
        "browser.fill",
        "browser.click",
    ):
        assert absent not in set(registry.names())


def test_the_three_driving_skills_are_consequential_and_revoke_is_info() -> None:
    from core.do.risk import RiskTier

    registry = SkillRegistry()
    register_pointer(registry)
    for name in (MOVE_SKILL, CLICK_SKILL, DRAG_SKILL):
        spec = registry.get(name)
        assert spec.tier is RiskTier.consequential
        assert spec.reverser is None
    revoke = registry.get(REVOKE_SKILL)
    assert revoke.tier is RiskTier.info
    assert revoke.reverser is None


def test_the_existing_ten_skill_registration_is_untouched() -> None:
    # Stage 10's gate depends on `register` registering all five pointer skills.
    # `register_pointer` is additive; it must not have been implemented by editing
    # the other one.
    from core.computer.pointer import register

    registry = SkillRegistry()
    register(registry)
    assert len(set(registry.names())) == 5


def test_the_port_imports_with_no_platform_package_installed() -> None:
    from providers.pointer import base

    assert hasattr(base, "build_pointer")


def test_the_package_exports_the_two_names_it_declares() -> None:
    """`__all__` is a promise, and a name in it that the package cannot produce is a lie.

    Both are imported by their own module everywhere on this desk, so a missing re-export
    would have stayed latent until the first caller wrote the obvious import. Asserting the
    objects rather than `__all__` itself: comparing a list against a list would pass on a
    package that defines neither name.
    """
    import providers.pointer as package

    assert package.build_pointer is not None
    assert issubclass(package.PointerUnavailable, RuntimeError)
    assert sorted(package.__all__) == ["PointerUnavailable", "build_pointer"]


def test_an_unsupported_platform_refuses_rather_than_returning_a_fake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from providers.pointer import base

    monkeypatch.setattr(base.sys, "platform", "linux")
    with pytest.raises(base.PointerUnavailable):
        base.build_pointer()


def test_no_platform_package_is_imported_at_module_scope() -> None:
    files = 0
    for path in (REPO / "providers" / "pointer").rglob("*.py"):
        files += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            assert not isinstance(node, (ast.Import, ast.ImportFrom)) or all(
                not (alias.name or "").startswith(("Quartz", "AppKit", "objc"))
                for alias in getattr(node, "names", [])
            )
    assert files == 3


#: One fixed moment, so nothing here reads a clock it then asserts about.
_NOW_S = 1_000.0


def _policy() -> PolicyEngine:
    """A `PolicyEngine` standing in for the gateway's own. Identity is what the tests check."""
    return PolicyEngine(SkillRegistry(), licensed=EVERY_CAPABILITY)


def _attach_gateway(context: ServerContext, policy: PolicyEngine) -> None:
    """Give the context a gateway *after* `pointer_group` ran, as `build_gateway` does.

    `context` is a `Mock` at runtime; the cast is what lets a test write an attribute the real
    `DoRuntime` would only ever set itself.
    """
    cast(Mock, context).do.gateway = Mock(policy=policy)


def _context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool = True,
    adapter: bool = True,
    commissioned: bool = True,
    display: bool = True,
    gateway: bool = True,
) -> ServerContext:
    """A `ServerContext` stand-in with each of the four gates dialled independently."""
    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck
    from core.computer.pointer import FakePointer, PointerSink
    from providers.pointer import base

    if not display:
        # A station whose display source answers `()`: the two measured numbers are unset, which
        # is the state of every desk in this repository. `ensure` still builds a host, so the
        # refusal has to be about the *targets* rather than about the host being missing.
        monkeypatch.setattr(settings, "computer_display_width_px", None)
        monkeypatch.setattr(settings, "computer_display_height_px", None)
    else:
        monkeypatch.setattr(settings, "computer_display_width_px", 1920)
        monkeypatch.setattr(settings, "computer_display_height_px", 1080)
    context = Mock()
    runtime = ComputerRuntime()
    context.computer = runtime
    runtime.ensure(context, now_s=_NOW_S)
    assert runtime.commissioning is not None
    if commissioned:
        for check in CommissioningCheck:
            runtime.commissioning.record(check, _NOW_S)
    context.do.gateway = None
    if gateway:
        _attach_gateway(cast("ServerContext", context), _policy())
    monkeypatch.setattr(settings, "computer_pointer_enabled", enabled)

    def _refuse() -> PointerSink:
        raise base.PointerUnavailable("the `computer` extra is not installed in the suite")

    monkeypatch.setattr(base, "build_pointer", FakePointer if adapter else _refuse)
    return cast("ServerContext", context)


def _default_context() -> ServerContext:
    """The real runtimes this repository builds, with nothing dialled."""
    from apps.spatial_server.computer_runtime import ComputerRuntime
    from apps.spatial_server.do_runtime import DoRuntime

    context = Mock()
    context.computer = ComputerRuntime()
    context.do = DoRuntime()
    return cast("ServerContext", context)


def test_the_group_is_absent_unless_setting_adapter_commissioning_and_a_target_all_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Five cases, and only the last produces a group. Bounded from both sides: the
    # `is not None` case is what proves the other four are refusals rather than a
    # function that always returns None.
    from apps.spatial_server.pointer_runtime import pointer_group

    assert pointer_group(_context(monkeypatch, enabled=False)) is None
    assert pointer_group(_context(monkeypatch, adapter=False)) is None
    assert pointer_group(_context(monkeypatch, commissioned=False)) is None
    assert pointer_group(_context(monkeypatch, display=False)) is None
    assert pointer_group(_context(monkeypatch)) is not None


def test_the_broker_holds_the_gateways_own_policy_although_it_is_built_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bootstrap `build_gateway` really performs: no gateway exists while the group is built.

    `pointer_group(context)` is evaluated as an *argument* to `build_gateway`, so
    `context.do.gateway` is `None` at that moment. Reading `.policy` there raised
    `AttributeError` and stopped the desk booting. The policy must still end up being the
    gateway's own — a second `PolicyEngine` would hold a second confirmation store — so this is
    an identity assertion, not a truthiness one.
    """
    from apps.spatial_server.pointer_runtime import (
        LazyGatewayPolicy,
        PolicyNotReady,
        pointer_group,
    )

    context = _context(monkeypatch, gateway=False)
    group = pointer_group(context)
    assert group is not None
    source = group.broker.policy
    assert isinstance(source, LazyGatewayPolicy)
    with pytest.raises(PolicyNotReady):
        source.engine()
    policy = _policy()
    _attach_gateway(context, policy)
    assert source.engine() is policy
    assert source.licensed is policy.licensed
    assert source.confirmations is policy.confirmations


def test_the_adapter_check_is_recorded_by_the_adapter_that_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`pointer_adapter_verified` is recorded where it is proved, and only there.

    Two stations, and the check separates them: one whose `build_pointer` returned, and one
    whose raised. The other two Task 9 checks stay unrecorded on both, because neither can be
    measured without a bench.
    """
    from apps.spatial_server.pointer_runtime import pointer_group
    from core.computer.commissioning import CommissioningCheck

    built = _context(monkeypatch, commissioned=False)
    pointer_group(built)
    record = built.computer.commissioning
    assert record is not None
    at_s = record.recorded_at(CommissioningCheck.pointer_adapter_verified)
    assert at_s is not None
    # Bounded both ways: a zero or a moment in the future would both mean nothing measured it.
    assert 0.0 < at_s <= time.monotonic()
    assert record.recorded_at(CommissioningCheck.coordinate_mapping_verified) is None
    assert record.recorded_at(CommissioningCheck.revocation_verified) is None

    refused = _context(monkeypatch, commissioned=False, adapter=False)
    pointer_group(refused)
    unproved = refused.computer.commissioning
    assert unproved is not None
    assert unproved.recorded_at(CommissioningCheck.pointer_adapter_verified) is None


def test_this_repository_registers_no_pointer_skill_on_a_default_desk() -> None:
    # The honest state of the tree. If this ever fails, a desk somewhere gained the
    # ability to move a mouse without anybody deciding it should.
    from apps.spatial_server.pointer_runtime import pointer_group

    assert settings.computer_pointer_enabled is False
    assert pointer_group(_default_context()) is None
