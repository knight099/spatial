"""Stage 5 Task 8: the shape of `core/guidance/`, asserted by reading the source.

Stage 5's promises are mostly negative — no model in the guidance package, no mesh library
at import time, no procedure field ever evaluated, nothing on the fast loop, no write to the
content store from the server — and a negative promise rots quietly. So each is parsed with
`ast` where a grep would read a docstring or a comment as code.

Every negative assertion here is paired with a positive one over the same walk: a mistyped
directory, an import list that came back empty or a name set that matched nothing would
otherwise satisfy the whole file.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from core.guidance.controller import GuidanceController
from core.guidance.loader import load_procedure
from core.surface.store import SceneStore
from core.telemetry import STAGE0_BUDGETS, LatencyRecorder
from tests.test_stage5_controller import FIXTURE, CountingHub, FakeHost

REPO = Path(__file__).resolve().parent.parent
GUIDANCE = REPO / "core" / "guidance"
SERVER = REPO / "apps" / "spatial_server"
LOOPS = SERVER / "loops.py"
PERCEPTION = SERVER / "perception.py"

# Guidance is data and geometry. A model, a provider or a route reached from here would mean
# a procedure could be interpreted rather than drawn.
FORBIDDEN_ROOTS = ("ai", "providers", "apps", "transport", "devices")

# The four ways a string becomes code in Python. A procedure is authored data, so a field of
# one must never reach any of them — spec §6, and the reason `Procedure` forbids extras.
EVALUATORS = ("eval", "exec", "compile", "format_map", "Template", "literal_eval", "__import__")

MESH_PACKAGES = ("trimesh", "open3d", "pymeshlab")


def modules(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)


def parsed(directory: Path, minimum: int) -> list[tuple[Path, ast.Module]]:
    found = modules(directory)
    # A mistyped directory would otherwise make every walk below vacuously true.
    assert len(found) >= minimum, found
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in found]


def imported_roots(tree: ast.Module, *, module_scope_only: bool) -> set[str]:
    """The top-level package of every import, optionally only those at module scope."""
    roots: set[str] = set()
    nodes = tree.body if module_scope_only else list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def called_names(tree: ast.Module) -> set[str]:
    """Every name and attribute actually *called*, so a comment or a docstring cannot match."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def test_guidance_never_imports_ai_providers_or_apps() -> None:
    """`core/guidance/` is pure: procedures in, a scene out, no service on the way."""
    walked = parsed(GUIDANCE, 12)
    every_root: set[str] = set()
    for path, tree in walked:
        roots = imported_roots(tree, module_scope_only=False)
        every_root |= roots
        for forbidden in FORBIDDEN_ROOTS:
            assert forbidden not in roots, f"{path.name} imports {forbidden}"

    # The positive half: the walk really did read imports, and it found the ones guidance is
    # supposed to have. Without this, an `imported_roots` that returned `set()` would pass.
    assert "core" in every_root
    assert {"json", "hashlib"} & every_root


def test_guidance_never_imports_a_mesh_library_at_module_scope() -> None:
    """A CAD import must not cost the desk anything until someone loads a mesh."""
    walked = parsed(GUIDANCE, 12)
    for path, tree in walked:
        roots = imported_roots(tree, module_scope_only=True)
        for package in MESH_PACKAGES:
            assert package not in roots, f"{path.name} imports {package} at module scope"

    # The positive half: `trimesh` *is* named, inside exactly one function body. An assertion
    # that only looked for its absence would pass on a package that had lost mesh support.
    geometry = ast.parse((GUIDANCE / "geometry.py").read_text(encoding="utf-8"))
    function_scope = {
        alias.name
        for function in ast.walk(geometry)
        if isinstance(function, ast.FunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "trimesh" in function_scope


def test_guidance_is_absent_from_the_fast_loop() -> None:
    """Guidance rides the slow loop. The fast loop's budget is single-digit milliseconds."""
    fast = LOOPS.read_text(encoding="utf-8")
    assert "guidance" not in fast
    assert "render_guidance" not in fast

    # The positive half: it is on the slow loop, and named there. A `loops.py` that had been
    # renamed would pass the assertions above by reading an empty string.
    assert "async def fast_loop(" in fast
    slow = PERCEPTION.read_text(encoding="utf-8")
    assert "refresh_guidance(context, observed=observed)" in slow


def test_render_guidance_is_called_only_by_the_controller() -> None:
    """One caller in production, so one place decides what the desk shows."""
    callers = []
    for directory, minimum in ((GUIDANCE, 12), (SERVER, 30)):
        for path, tree in parsed(directory, minimum):
            if "render_guidance" in called_names(tree):
                callers.append(path.relative_to(REPO).as_posix())
    assert callers == ["core/guidance/controller.py"], callers


def test_no_procedure_field_is_ever_evaluated() -> None:
    """A procedure is data. No field of one is a template, a format string or code."""
    walked = parsed(GUIDANCE, 12)
    every_call: set[str] = set()
    for path, tree in walked:
        calls = called_names(tree)
        every_call |= calls
        for evaluator in EVALUATORS:
            assert evaluator not in calls, f"{path.name} calls {evaluator}"

    # The positive half: the walk found real calls, including the one that turns authored
    # JSON into a model. An empty `called_names` would satisfy the loop above.
    assert "model_validate" in every_call or "load_procedure" in every_call
    assert len(every_call) > 50


def test_nothing_in_the_server_writes_to_the_content_store() -> None:
    """`ContentStore.put` writes. Nothing under `apps/` may write on its own authority.

    Reference-image bytes reach the store through `core/`, over a broker, behind the gateway.
    A route that called `put` would be a second way to put bytes on this desk.
    """
    writes = ("put", "put_image")
    receivers = []
    for path, tree in parsed(SERVER, 30):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in writes:
                continue
            # `@router.put(...)` is an HTTP verb, not a store write, so the receiver decides.
            receiver = ast.unparse(node.func.value)
            receivers.append(receiver)
            assert "content" not in receiver, f"{path.name} writes to {receiver}"

    # The positive half: the walk really did find `.put(` calls to look at — the route
    # decorators. A matcher that found nothing would satisfy the loop above.
    assert any(receiver == "router" for receiver in receivers), receivers

    # The positive half: `put` exists and is called — in `core/guidance/`, where it belongs.
    content = ast.parse((GUIDANCE / "content.py").read_text(encoding="utf-8"))
    assert "put" in called_names(content)
    assert "put" in {
        node.name for node in ast.walk(content) if isinstance(node, ast.FunctionDef)
    }


@pytest.mark.asyncio
async def test_a_guidance_redraw_stays_inside_the_stage_0_scene_diff_budget() -> None:
    """Drawing a whole step is a scene mutation, so it is on Stage 0's `scene_diff` budget.

    Measured, not asserted: the recorder is read for a percentile, and a redraw that recorded
    nothing fails on `samples`, the way `LatencyBudget.check` already fails an unmeasured one.
    """
    budget = next(item for item in STAGE0_BUDGETS if item.name == "scene_diff")
    recorder = LatencyRecorder()
    store = SceneStore(recorder=recorder)
    document = load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))
    controller = GuidanceController(FakeHost(document.total_steps), None, store, CountingHub())
    await controller.load(document)

    result = budget.check(recorder)
    assert result.samples >= 1
    assert result.measured_ms > 0.0
    assert result.measured_ms < budget.limit_ms
    assert result.ok
