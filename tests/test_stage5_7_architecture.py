"""Stage 5.7 Task 7: the bring-up seams, asserted by reading the source.

This stage put four things in the tree that a later author could quietly undo, and each one
would fail in a way that reads as working:

- **The rasterizer is pure.** `core/surface/raster.py` answers "what light is the projector
  putting on the desk" from a scene and a calibration and nothing else. A clock or a socket
  in there makes the answer depend on when it was asked, and every Desk Sense reading, every
  marker sighting and every verdict is divided by that answer.
- **It runs in the slow loop only.** The fast loop is the camera-rate one; a rasterize per
  frame is exactly the cost Stage 1's carry-forward asked not to add.
- **There is one answer to what is being projected.** `desk_projector_image` is a property
  over the raster runtime, so a second writer cannot exist; two answers is the failure the
  seam was built to prevent.
- **The provisioning surface amounts to one capability**, and a screenless desk is the one
  place where an over-broad surface has nobody standing at a terminal to notice.

Plus the rule that outlives this stage: a bring-up measures a desk, it does not widen a
budget. The seven Stage 0 limits are pinned by value here as well as in
`tests/test_stage5_5_architecture.py`, and Task 6's network-camera ceiling is asserted to be
outside that set.

Every negative is paired with a positive over the same walk: an empty import list, a mistyped
path or a matcher that found nothing would otherwise satisfy the whole file.
"""

from __future__ import annotations

import ast
from pathlib import Path

from apps.spatial_server.routes.provision import PROVISION_CAPABILITIES
from core.config import Settings
from core.do.tokens import Capability
from core.telemetry import STAGE0_BUDGETS
from devices.cameras.network import CAPTURE_STAGE, NETWORK_CAPTURE_BUDGET

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"
RASTER = REPO / "core" / "surface" / "raster.py"

# A clock, a socket or a task makes the raster depend on when it was asked for. `apps` is
# the layering rule: `core/` never imports from the server.
IMPURE_MODULES = frozenset(
    {"time", "datetime", "socket", "asyncio", "threading", "random", "requests", "httpx"}
)
# Where the raster is allowed to be produced from and handed out. Nowhere else in the server
# may name it, because a second producer is a second answer.
RASTER_PRODUCERS = frozenset({"context.py", "raster_runtime.py"})
# The settings this stage added, and the module that reads each one.
NEW_SETTINGS: tuple[tuple[str, str], ...] = (
    ("camera_network_urls", "settings_parsing.py"),
    ("projector_display_index", "devices_runtime.py"),
    ("do_token_secret_path", "provision_runtime.py"),
)


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _server_modules() -> dict[str, ast.Module]:
    return {
        path.relative_to(SERVER).as_posix(): ast.parse(path.read_text())
        for path in sorted(SERVER.rglob("*.py"))
    }


def test_the_rasterizer_is_pure() -> None:
    tree = ast.parse(RASTER.read_text())
    modules = _imported_modules(tree)
    # Paired positive: the walk found the imports, so the exclusions below are a constraint
    # rather than an assertion about an empty set.
    assert modules == {
        "__future__",
        "cv2",
        "numpy",
        "numpy.typing",
        "core.calibration.models",
        "core.surface.scene",
        "core.surface.warp",
    }
    for module in modules:
        root = module.split(".")[0]
        assert root not in IMPURE_MODULES, module
        assert root != "apps", module
    # And nothing reads a clock under another name. The walk has to find real calls first,
    # or "no clock call" would be true of an empty file.
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "perspectiveTransform" in called
    assert called.isdisjoint({"now", "monotonic", "perf_counter", "time", "utcnow", "sleep"})


def test_the_raster_runs_in_the_slow_loop_only() -> None:
    """A rasterize per camera frame is the cost Stage 1 asked this loop not to grow."""
    modules = _server_modules()
    loops = ast.unparse(modules["loops.py"])
    perception = ast.unparse(modules["perception.py"])
    # The fast loop names neither the runtime nor the seam nor the pure function.
    for name in ("raster", "desk_projector_image"):
        assert name not in loops, name
    # Paired positive: the slow loop is where the desk is observed, and observing it is what
    # reads the raster — through `desk_runtime`, which is the one caller of the seam.
    assert "observe_desk" in perception
    assert "observe_desk" not in loops
    assert "context.desk_projector_image" in ast.unparse(modules["desk_runtime.py"])


def test_nothing_writes_the_projector_raster() -> None:
    """One answer to what the projector is painting, because two can disagree."""
    writers: set[str] = set()
    readers: set[str] = set()
    for name, tree in _server_modules().items():
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AnnAssign | ast.AugAssign):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr == "desk_projector_image":
                    writers.add(name)
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "desk_projector_image"
                and isinstance(node.ctx, ast.Load)
            ):
                readers.add(name)
    assert writers == set()
    # Paired positive: the walk really found the attribute, and only where it belongs — read
    # by the one consumer, produced by the property and the runtime behind it.
    assert readers == {"desk_runtime.py"}
    context = ast.parse((SERVER / "context.py").read_text())
    properties = [
        node
        for node in ast.walk(context)
        if isinstance(node, ast.FunctionDef)
        and node.name == "desk_projector_image"
        and any(
            isinstance(item, ast.Name) and item.id == "property" for item in node.decorator_list
        )
    ]
    assert len(properties) == 1
    assert "self.raster.image_fn" in ast.unparse(properties[0])
    # Imports, not prose: a module that mentions the raster in a comment is documentation,
    # and a module that imports it is a producer.
    importers = {
        name
        for name, tree in _server_modules().items()
        if {"core.surface.raster", "apps.spatial_server.raster_runtime"} & _imported_modules(tree)
    }
    assert importers == RASTER_PRODUCERS


def test_the_provisioning_surface_declares_exactly_one_capability() -> None:
    """A screenless desk has nobody at a terminal to notice an over-broad surface."""
    assert PROVISION_CAPABILITIES == frozenset({Capability.admin_configure})
    assert len(PROVISION_CAPABILITIES) == 1
    # Paired positive: equality above is a real constraint only because there are other
    # capabilities it could have named.
    assert len(set(Capability)) > 1
    assert Capability.admin_configure in set(Capability)


def test_every_setting_this_stage_added_is_read_through_settings() -> None:
    fields = Settings.model_fields
    modules = _server_modules()
    for field_name, reader in NEW_SETTINGS:
        assert field_name in fields, field_name
        source = ast.unparse(modules[reader])
        # Positive: the field is really read there, so the `os.environ` exclusion below is
        # about a module that does the reading rather than one that does nothing.
        assert f".{field_name}" in source, field_name
        assert f'"SPATIAL_{field_name.upper()}"' not in source
        for forbidden in ("os.environ", "getenv"):
            assert forbidden not in source, (reader, forbidden)
    # And the whole server reads the environment nowhere: configuration is one object.
    reading_environment = {
        name
        for name, tree in modules.items()
        if "os.environ" in ast.unparse(tree) or "getenv" in ast.unparse(tree)
    }
    assert reading_environment == set()
    assert len(modules) > 20


def test_bring_up_moved_no_latency_budget() -> None:
    """A camera that cannot hold a limit loses a feature; the limit does not move."""
    assert {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS} == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }
    assert len(STAGE0_BUDGETS) == 7
    # Task 6's network ceiling is stated, and deliberately outside that set: a slower camera
    # does not make a slower desk acceptable.
    assert NETWORK_CAPTURE_BUDGET.name == CAPTURE_STAGE
    assert NETWORK_CAPTURE_BUDGET.limit_ms == 100.0
    assert CAPTURE_STAGE not in {budget.name for budget in STAGE0_BUDGETS}
