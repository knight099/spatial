"""Stage 9 Task 5 — one task, one model, and a refusal when there is none.

The two assertions that matter most here are both absences, so both are paired with a positive
over the same walk: there is no route to a safety decision (and there *are* five routes to the
five questions a model may be asked), and no vendor is named in `core/agent/` (and the four
ports that already exist in this tree *are*).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.agent.router import (
    ACCEPTABLE_PORTS,
    ROUTE_SETTING,
    ROUTE_TIMEOUT_CEILING_S,
    CostTier,
    ModelRouter,
    ModelTask,
    Port,
    Route,
    RouteSpecInvalid,
    RouteUnavailable,
    describe,
    parse_routes,
    routes_from_settings,
)
from core.config import Settings
from core.telemetry.latency import STAGE0_BUDGETS

MODULE = Path("core/agent/router.py")
PACKAGE = Path("core/agent")

#: Where each `Port` value is declared, so the names in the enum are checked against the tree
#: rather than merely spelled consistently with themselves.
PORT_DECLARATIONS = {
    Port.language_model: Path("providers/language/base.py"),
    Port.scene_understanding: Path("providers/vision/understanding.py"),
    Port.vision: Path("providers/vision/base.py"),
    Port.inference: Path("core/inference/runtime.py"),
}

FORBIDDEN_IN_A_TASK_NAME = (
    "verdict",
    "pass",
    "fail",
    "uncertain",
    "outcome",
    "tolerance",
    "capability",
    "seal",
    "licence",
    "license",
    "approve",
)


def _imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
            names.update(alias.name for alias in node.names)
    return modules, names


def test_there_is_no_route_to_a_safety_decision() -> None:
    members = {task.name for task in ModelTask} | {task.value for task in ModelTask}
    for word in FORBIDDEN_IN_A_TASK_NAME:
        assert not any(word in member for member in members), word

    modules, names = _imports(MODULE)
    assert not any(module.startswith("core.verify") for module in modules), sorted(modules)
    assert not any(module.startswith("core.editions") for module in modules), sorted(modules)
    for forbidden in ("Verdict", "Outcome", "Licence", "CapabilityToken", "seal"):
        assert forbidden not in names, forbidden

    # Paired positive: the five questions a model may be asked are all here, and one of them
    # really does resolve to a configured adapter.
    assert len(ModelTask) == 5
    assert {task.value for task in ModelTask} == {
        "language_understanding",
        "planning",
        "disambiguation",
        "scene_understanding",
        "long_visual_reasoning",
    }
    router = ModelRouter(
        parse_routes("planning=house-llm:LanguageModel:self_hosted", timeout_s=8.0)
    )
    assert router.adapter_for(ModelTask.planning) == "house-llm"
    assert set(ACCEPTABLE_PORTS) == set(ModelTask)


def test_an_unconfigured_route_refuses_with_a_reason() -> None:
    partly = ModelRouter(
        parse_routes("scene_understanding=bench-detector:VisionProvider:local", timeout_s=4.0)
    )
    assert partly.tasks == (ModelTask.scene_understanding,)

    with pytest.raises(RouteUnavailable) as raised:
        partly.adapter_for(ModelTask.long_visual_reasoning)
    assert raised.value.task is ModelTask.long_visual_reasoning
    assert "long_visual_reasoning" in raised.value.reason
    assert ROUTE_SETTING in raised.value.reason
    # Not a downgrade: the configured detector is *not* what came back.
    assert "bench-detector" not in raised.value.reason

    # An empty router refuses every task, and names each one.
    empty = ModelRouter()
    assert empty.tasks == ()
    for task in ModelTask:
        with pytest.raises(RouteUnavailable) as each:
            empty.route_for(task)
        assert task.value in each.value.reason

    # Paired positive: configure that same task and the same call returns it.
    configured = ModelRouter(
        parse_routes(
            "scene_understanding=bench-detector:VisionProvider:local,"
            "long_visual_reasoning=harness-reader:SceneUnderstandingProvider:hosted",
            timeout_s=4.0,
        )
    )
    assert configured.adapter_for(ModelTask.long_visual_reasoning) == "harness-reader"
    assert len(configured.tasks) == 2


def test_a_route_states_its_bound() -> None:
    spec = (
        "language_understanding=house-llm:LanguageModel:self_hosted,"
        "planning=house-llm:LanguageModel:self_hosted,"
        "disambiguation=tiny-local:InferenceRuntime:local,"
        "scene_understanding=bench-detector:VisionProvider:local,"
        "long_visual_reasoning=harness-reader:SceneUnderstandingProvider:hosted"
    )
    routes = parse_routes(spec, timeout_s=9.5)
    assert len(routes) == len(ModelTask) == 5
    for route in routes:
        assert 0.0 < route.timeout_s <= ROUTE_TIMEOUT_CEILING_S
        assert route.timeout_s == pytest.approx(9.5)

    # The ceiling bites, in both directions — and it is pinned by value, because a test that
    # only ever compares the constant with itself passes for any ceiling at all, including one
    # raised to five minutes.
    assert ROUTE_TIMEOUT_CEILING_S == 30.0
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:LanguageModel:local", timeout_s=30.1)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:LanguageModel:local", timeout_s=ROUTE_TIMEOUT_CEILING_S + 0.1)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:LanguageModel:local", timeout_s=0.0)
    assert parse_routes("planning=house-llm:LanguageModel:local", timeout_s=ROUTE_TIMEOUT_CEILING_S)

    # None of these bounds is a desk budget. Seven rows, seven values, and no agent among them.
    assert len(STAGE0_BUDGETS) == 7
    named = {budget.name for budget in STAGE0_BUDGETS}
    assert named == {
        "scene_diff",
        "ws_transport",
        "browser_update",
        "projector_update",
        "end_to_end",
        "full_snapshot",
        "reconnect_resync",
    }
    for route in routes:
        assert route.task.value not in named
    assert "agent_plan" not in named
    assert not any(budget.limit_ms == route.timeout_s * 1000.0 for budget in STAGE0_BUDGETS
                   for route in routes)

    # And what a state route may publish carries the bound and no secret.
    published = describe(routes)
    assert len(published) == 5
    assert published[0] == (
        "language_understanding",
        "house-llm",
        "LanguageModel",
        "self_hosted",
        pytest.approx(9.5),
    )


def test_no_vendor_is_named_in_core() -> None:
    vendors = ("google", "openai", "anthropic", "ultralytics", "genai", "mediapipe", "cv2")
    modules_seen: set[str] = set()
    files = sorted(PACKAGE.glob("*.py"))
    assert len(files) >= 6, [str(path) for path in files]
    for path in files:
        modules, _ = _imports(path)
        modules_seen |= modules
        source = path.read_text(encoding="utf-8")
        for vendor in vendors:
            assert not any(module.split(".")[0] == vendor for module in modules), (path, vendor)
            assert vendor not in source.lower(), (str(path), vendor)

    # Paired positive: the four ports that already exist in this tree are named, and each name
    # really is a Protocol somewhere else — so these are references, not invented labels.
    assert {port.value for port in Port} == {
        "LanguageModel",
        "SceneUnderstandingProvider",
        "VisionProvider",
        "InferenceRuntime",
    }
    for port, declaration in PORT_DECLARATIONS.items():
        tree = ast.parse(declaration.read_text(encoding="utf-8"))
        classes = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        }
        assert port.value in classes, (port, str(declaration))
    # And a port is a *string* here rather than an import, because `core/` may not reach them.
    assert not any(module.startswith("providers") for module in modules_seen), sorted(modules_seen)


def test_a_customers_own_endpoint_is_a_first_class_option() -> None:
    """Bring-your-own-key and an air-gapped bench are the same mechanism, not two paths."""
    hosted = parse_routes(
        "long_visual_reasoning=harness-reader:SceneUnderstandingProvider:hosted", timeout_s=6.0
    )
    mine = parse_routes(
        "long_visual_reasoning=lab-endpoint:SceneUnderstandingProvider:self_hosted", timeout_s=6.0
    )
    assert len(hosted) == len(mine) == 1
    # Identical in every field but the two that say whose machine it is.
    assert hosted[0].task is mine[0].task
    assert hosted[0].port is mine[0].port
    assert hosted[0].timeout_s == mine[0].timeout_s
    assert hosted[0].cost is CostTier.hosted
    assert mine[0].cost is CostTier.self_hosted

    for routes in (hosted, mine):
        router = ModelRouter(routes)
        route = router.route_for(ModelTask.long_visual_reasoning)
        assert router.adapter_for(ModelTask.long_visual_reasoning) == routes[0].adapter
        assert route.timeout_s == pytest.approx(6.0)

    # A wholly local station is the third case, and it resolves the same way.
    local = ModelRouter(parse_routes("disambiguation=tiny:InferenceRuntime:local", timeout_s=1.5))
    assert local.adapter_for(ModelTask.disambiguation) == "tiny"
    assert local.route_for(ModelTask.disambiguation).cost is CostTier.local


def test_a_misconfigured_route_is_refused_at_start_up() -> None:
    """Every way of getting it wrong raises here rather than answering with the wrong model."""
    with pytest.raises(RouteSpecInvalid) as unknown_task:
        parse_routes("verdict=house-llm:LanguageModel:local", timeout_s=5.0)
    assert ROUTE_SETTING in str(unknown_task.value)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:NotAPort:local", timeout_s=5.0)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:LanguageModel:free", timeout_s=5.0)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning=house-llm:LanguageModel", timeout_s=5.0)
    with pytest.raises(RouteSpecInvalid):
        parse_routes("planning", timeout_s=5.0)
    # A detector cannot plan, and saying so at start-up is cheaper than a plan of bounding boxes.
    with pytest.raises(RouteSpecInvalid) as wrong_port:
        parse_routes("planning=bench-detector:VisionProvider:local", timeout_s=5.0)
    assert "VisionProvider" in str(wrong_port.value)
    assert "LanguageModel" in str(wrong_port.value)
    with pytest.raises(ValueError):
        Route(
            task=ModelTask.long_visual_reasoning,
            adapter="tiny",
            port=Port.inference,
            cost=CostTier.local,
            timeout_s=1.0,
        )
    # Two models for one task is a fallback in disguise, so it is refused too.
    with pytest.raises(RouteSpecInvalid) as twice:
        ModelRouter(
            parse_routes(
                "planning=house-llm:LanguageModel:local,planning=tiny:InferenceRuntime:local",
                timeout_s=5.0,
            )
        )
    assert "twice" in str(twice.value)

    # Paired positive: an empty configuration is not an error, it is a desk with no routes, and
    # a default install is exactly that.
    assert parse_routes("", timeout_s=5.0) == ()
    assert parse_routes("  ,  ", timeout_s=5.0) == ()
    defaults = Settings()
    assert defaults.agent_model_routes == ""
    assert 0.0 < defaults.agent_route_timeout_s <= ROUTE_TIMEOUT_CEILING_S
    assert routes_from_settings(defaults.agent_model_routes, defaults.agent_route_timeout_s) == ()
    assert ModelRouter(
        routes_from_settings(
            "planning=house-llm:LanguageModel:self_hosted", defaults.agent_route_timeout_s
        )
    ).tasks == (ModelTask.planning,)
