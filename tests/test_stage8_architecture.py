"""Stage 8: the app boundary read off the source, and every prior stage's guarantee re-asserted.

Task 7 — the conformance suite — is deferred, and the plan's revision says why: a conformance gate is
what a *publisher* runs, and there is no publication path. What Task 7 also carried is **not**
deferred, and it is this file: the SDK cannot loosen Stage 0's budgets, Stage 5.5's verdict rules,
Stage 6A's edition boundary, Stage 6B's panels or Stage 7's input boundary without a red test here.

Read with `ast`, never with `grep`, for the reason the Stage 5.5 and 6A architecture tests are: a
grep reads a docstring as code, and this file's docstring names most of the things it forbids.

Every negative assertion is paired with a positive one over the same walk. A mistyped directory name
would otherwise satisfy "no module under `core/sdk/` imports `providers`" perfectly.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.do.registry import SkillRegistry, SkillSpec
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.editions.manifest import DEVELOPER, INDUSTRIAL, WORKSHOP
from core.sdk.manifest import (
    FORBIDDEN_CAPABILITIES,
    FORBIDDEN_PANEL_KINDS,
    GRANTABLE_CAPABILITIES,
)
from core.shell.models import PanelKind
from core.telemetry import STAGE0_BUDGETS

REPO = Path(__file__).resolve().parents[1]
SDK = REPO / "core" / "sdk"
ADAPTER = REPO / "providers" / "apps"

#: Every module the app boundary is made of. Counted, so a module added without being considered
#: here fails rather than being walked over.
SDK_MODULES = (
    "__init__.py",
    "bundle.py",
    "host.py",
    "limits.py",
    "manifest.py",
    "protocol.py",
    "signing.py",
)

#: What a verdict is called, in the three vocabularies it could arrive in.
VERDICT_WORDS = ("PASS", "FAIL", "UNCERTAIN", "Verdict", "Outcome", "ProductionRecord")

#: Names that would let third-party code be loaded into this process. `compile` is deliberately
#: absent: `re.compile` is spelled the same way and `core/sdk/manifest.py` uses it for the app-id
#: pattern, so forbidding the name would forbid a regex rather than a code path.
DYNAMIC_IMPORT = ("importlib", "runpy", "__import__", "exec", "eval", "load_module")


def modules(directory: Path) -> tuple[tuple[Path, ast.Module], ...]:
    parsed = tuple(
        (path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        for path in sorted(directory.rglob("*.py"))
    )
    assert parsed, f"nothing was parsed under {directory}"
    return parsed


def imported_names(tree: ast.Module) -> tuple[str, ...]:
    """Every module named by an import, at any scope — module level, function body or branch."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.append(node.module)
    return tuple(found)


def called_names(tree: ast.Module) -> tuple[str, ...]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return tuple(names)


def all_skills() -> tuple[SkillSpec, ...]:
    """Every skill this platform can register, from every package that registers one."""
    from core.cast import skills as cast_skills
    from core.do.skills import register_builtin_skills
    from core.guidance import skills as guidance_skills
    from core.input import host as input_host
    from core.shell import skills as shell_skills
    from core.verify import skills as verify_skills

    registry = SkillRegistry()
    register_builtin_skills(registry)
    for register in (
        verify_skills.register,
        guidance_skills.register,
        shell_skills.register,
        cast_skills.register,
        input_host.register,
    ):
        register(registry)
    specs = registry.specs()
    # A positive over the same walk: if a `register` stopped registering, the negatives below
    # would all pass over an empty set.
    assert len(specs) > 40, len(specs)
    return specs


# --- The boundary the SDK is ------------------------------------------------------------


def test_the_app_boundary_is_the_modules_this_file_walks() -> None:
    assert {path.name for path in SDK.glob("*.py")} == set(SDK_MODULES)
    assert {path.name for path in ADAPTER.glob("*.py")} == {"__init__.py", "subprocess.py"}


@pytest.mark.parametrize("forbidden", ["ai", "apps", "devices", "transport"])
def test_core_sdk_reaches_nothing_outside_core(forbidden: str) -> None:
    """At any scope: a deferred import inside a function is still an import."""
    seen = 0
    for path, tree in modules(SDK):
        for name in imported_names(tree):
            seen += 1
            assert name != forbidden and not name.startswith(f"{forbidden}."), f"{path}: {name}"
    # The paired positive: the walk found imports to judge.
    assert seen > 20, seen


def test_core_sdk_cannot_name_the_packages_that_hold_a_verdict() -> None:
    """An app cannot reach a verdict, and the guarantee is that the package cannot name one."""
    for path, tree in modules(SDK):
        for name in imported_names(tree):
            assert not name.startswith("core.verify"), f"{path}: {name}"
            assert not name.startswith("core.guidance"), f"{path}: {name}"
            assert not name.startswith("core.listen"), f"{path}: {name}"
    # And the paired positive: it does name the packages it is built on.
    every = {name for _, tree in modules(SDK) for name in imported_names(tree)}
    assert "core.do.tokens" in every
    assert "core.surface.scene" in every


@pytest.mark.parametrize("word", VERDICT_WORDS)
def test_no_verdict_vocabulary_exists_in_the_app_boundary(word: str) -> None:
    """Not by import, not by name, not as a string literal, in either half."""
    for path, tree in modules(SDK) + modules(ADAPTER):
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != word, f"{path}:{node.lineno}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != word, f"{path}:{node.lineno}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value != word, f"{path}:{node.lineno}"


@pytest.mark.parametrize("name", DYNAMIC_IMPORT)
def test_no_app_code_is_ever_loaded_into_this_process(name: str) -> None:
    """Apps run out-of-process. An in-process plugin makes every other guarantee advisory."""
    for path, tree in modules(SDK) + modules(ADAPTER):
        assert name not in imported_names(tree), f"{path}: imports {name}"
        assert name not in called_names(tree), f"{path}: calls {name}"


def test_the_supervision_policy_launches_nothing_itself() -> None:
    """`core/sdk/` holds the port; the child process is started in `providers/apps/`."""
    for path, tree in modules(SDK):
        names = imported_names(tree) + called_names(tree)
        for launcher in ("subprocess", "Popen", "create_subprocess_exec", "fork", "spawn"):
            assert launcher not in names, f"{path}: {launcher}"
    # The paired positive: the adapter that does launch one really does.
    adapter = {name for _, tree in modules(ADAPTER) for name in called_names(tree)}
    assert "create_subprocess_exec" in adapter


def test_the_child_environment_is_never_read_from_this_process() -> None:
    """A built environment, not a filtered copy: `os.environ` is not read in the adapter."""
    for path, tree in modules(ADAPTER):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "environ", f"{path}:{node.lineno}"
            if isinstance(node, ast.Name):
                assert node.id != "environ", f"{path}:{node.lineno}"
    # The paired positive: it does build one, with `PATH` in it.
    source = (ADAPTER / "subprocess.py").read_text(encoding="utf-8")
    assert "def app_environment" in source
    assert '"PATH"' in source


# --- Stage 6A: the edition boundary is absence, not a flag ------------------------------


def test_neither_half_of_the_app_boundary_ships_in_the_industrial_edition() -> None:
    for module in ("core.sdk", "core.sdk.host", "core.sdk.limits", "providers.apps"):
        assert INDUSTRIAL.excludes(module), module
    # And the paired positive: the desktop editions do carry it, so the exclusion is a decision
    # about one artefact rather than dead code nobody ships.
    for edition in (WORKSHOP, DEVELOPER):
        assert not edition.excludes("core.sdk.host"), edition.edition
        assert not edition.excludes("providers.apps.subprocess"), edition.edition


def test_no_runtime_branch_asks_which_edition_this_is() -> None:
    """The boundary is that the file is not copied. A flag cannot make "not present" true."""
    for path, tree in modules(SDK) + modules(ADAPTER):
        for name in imported_names(tree):
            assert not name.startswith("core.editions"), f"{path}: {name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in {"Edition", "current_edition", "read_stamp"}


# --- Stage 5.5: an app can never produce a verdict, three ways --------------------------


def test_the_unaskable_set_holds_every_capability_that_could_reach_a_verdict() -> None:
    assert Capability.verify_record in FORBIDDEN_CAPABILITIES
    assert Capability.sop_approve in FORBIDDEN_CAPABILITIES
    assert Capability.verify_record not in GRANTABLE_CAPABILITIES
    assert Capability.sop_approve not in GRANTABLE_CAPABILITIES
    # Partitioned, so nothing can be in neither set and be quietly grantable.
    assert GRANTABLE_CAPABILITIES | FORBIDDEN_CAPABILITIES == frozenset(Capability)
    assert GRANTABLE_CAPABILITIES & FORBIDDEN_CAPABILITIES == frozenset()


def test_no_grantable_capability_reaches_a_verification_or_approval_skill() -> None:
    """The registry is walked rather than the capability names being restated."""
    reachable = tuple(
        spec for spec in all_skills() if spec.capabilities <= GRANTABLE_CAPABILITIES
    )
    assert reachable, "no skill at all was reachable, so the assertion below proves nothing"
    for spec in reachable:
        assert not spec.name.startswith("verify."), spec.name
        assert not spec.name.startswith("input."), spec.name
        assert not spec.name.startswith("cast."), spec.name
        assert spec.name != "sop.approve", spec.name
        # And nothing prohibited: the registry refuses to register one, so this is the
        # belt-and-braces half rather than the only check.
        assert spec.tier is not RiskTier.prohibited, spec.name
    # The paired positive: a skill an app *can* be granted exists, so `reachable` is not the
    # empty set passing every assertion above.
    assert any(spec.name == "files.read" for spec in reachable)
    # And the skills an app cannot reach really are in the registry, unreachable.
    unreachable = {spec.name for spec in all_skills() if not spec.capabilities <= GRANTABLE_CAPABILITIES}
    assert "verify.seal" in unreachable
    assert "input.type" in unreachable


def test_the_app_boundary_holds_no_field_a_verdict_could_be_written_into() -> None:
    """No class in the boundary defines an attribute named like an outcome."""
    for path, tree in modules(SDK):
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assert node.target.id not in {"outcome", "verdict", "passed", "result_outcome"}, (
                    f"{path}:{node.lineno}"
                )


# --- Stage 6B and Stage 7: panels, keyboards and cast panes ------------------------------


def test_an_app_cannot_request_a_keyboard_or_a_cast_panel() -> None:
    assert FORBIDDEN_PANEL_KINDS == frozenset({PanelKind.keyboard, PanelKind.cast})
    # And the paired positive: the kinds that carry no host capability are askable.
    askable = frozenset(PanelKind) - FORBIDDEN_PANEL_KINDS
    assert PanelKind.status in askable
    assert PanelKind.note in askable
    assert len(askable) == len(PanelKind) - 2


def test_computer_control_is_unaskable_in_all_three_of_its_capabilities() -> None:
    for capability in (Capability.process_launch, Capability.input_inject, Capability.cast_panes):
        assert capability in FORBIDDEN_CAPABILITIES
        assert capability not in GRANTABLE_CAPABILITIES


# --- Stage 0: the budgets an app is not allowed to move ----------------------------------


def test_the_seven_stage_zero_budgets_are_unchanged_by_the_sdk() -> None:
    assert tuple((budget.name, budget.limit_ms) for budget in STAGE0_BUDGETS) == (
        ("scene_diff", 10.0),
        ("ws_transport", 10.0),
        ("browser_update", 10.0),
        ("projector_update", 30.0),
        ("end_to_end", 100.0),
        ("full_snapshot", 500.0),
        ("reconnect_resync", 1000.0),
    )
    # No app stage was added to the desk's own budgets: a third-party program is not in the
    # projector's path, and a slower app must not make a slower desk acceptable.
    names = {budget.name for budget in STAGE0_BUDGETS}
    assert not any("app" in name for name in names)


def test_an_app_read_is_longer_than_the_desk_frame_and_therefore_never_awaited() -> None:
    """The reason the host returns the previous frame instead of waiting, stated as numbers.

    A third-party program is allowed half a second to answer, which is five times the desk's
    whole end-to-end budget and sixteen times a projector frame. Both of those are true, and
    both are why `AppHost.tick` bounds its read rather than awaiting one: if the app budget
    ever became small enough to fit inside the desk frame, somebody would be tempted to
    await it, so the mismatch is asserted rather than tolerated.
    """
    from core.sdk.limits import AppLimits

    end_to_end = next(budget for budget in STAGE0_BUDGETS if budget.name == "end_to_end")
    projector = next(budget for budget in STAGE0_BUDGETS if budget.name == "projector_update")
    app_ms = AppLimits().call_timeout_s * 1000.0
    assert end_to_end.limit_ms < app_ms <= 2_000.0
    assert projector.limit_ms < app_ms


# --- Task 5 is deferred, and the absence is asserted -------------------------------------


def test_there_is_no_app_installation_route_yet() -> None:
    """Task 5 is deferred. An install flow with nothing to install is a UI with no user."""
    routes = REPO / "apps" / "spatial_server" / "routes"
    for path in sorted(routes.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "/api/apps" not in source, path
        assert "core.sdk" not in source, path
    # The paired positive: the route package really was read.
    assert (routes / "__init__.py").read_text(encoding="utf-8").count("_MODULES") >= 1


def test_nothing_under_apps_imports_the_app_boundary_yet() -> None:
    server = REPO / "apps" / "spatial_server"
    seen = 0
    for path, tree in modules(server):
        for name in imported_names(tree):
            seen += 1
            assert not name.startswith("core.sdk"), f"{path}: {name}"
            assert not name.startswith("providers.apps"), f"{path}: {name}"
    assert seen > 100, seen
