"""Stage 7 Task 8: the shape of the keyboard and the cast, read out of the source with `ast`.

`ast` and not grep, for the reason Stage 5.5's and Stage 6B's architecture files give: every claim
below is also written in a docstring somewhere in this tree, and a grep would find the sentence and
call it the code.

Every negative assertion is paired with a positive one over the same walk. "Nothing in `core/cast/`
imports `providers`" is satisfied perfectly by a mistyped directory holding no files at all, so each
walk first proves it found the package it was looking for.

What this file defends:

- **Computer control is a purchase, not a branch.** The industrial artefact contains no
  `core/cast/`, and no `core/input/host.py` — and it *does* contain the rest of `core/input/`,
  because an operator typing into the desk is not computer control. That split is the deviation
  Stage 7 took from its own plan, and it is asserted here rather than described.
- **Nothing in either package decides whether a unit ships.** No `core.verify` or `core.guidance`
  import, and no `PASS`/`FAIL`/`UNCERTAIN` spelled anywhere inside them.
- **A keystroke can only come from a finger.** `KeyEvent` is constructed in exactly one module, and
  the only thing that reaches a host sink is a `Sequence[KeyEvent]` — never text, never an
  `UntrustedText`, never a mapping.
- **No frames on the WebSocket.** Four panes and sixty refreshes, and the payload still carries
  hashes.
- **This stage moved nothing underneath it.** The seven Stage 0 budgets, Stage 5.5's verdict rules
  and Stage 6B's panel kinds are re-asserted here, because this is the most invasive stage since
  Stage 0 and a stage that quietly loosened a budget would otherwise look finished.
"""

from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from core.cast.controller import CastController
from core.cast.source import CAST_EXTRA, FakeCaptureSource
from core.cast.store import PaneImageStore
from core.editions.manifest import (
    DEVELOPER,
    INDUSTRIAL,
    WORKSHOP,
    ImportSite,
    scan_import_graph,
    violations,
)
from core.input.host import HostInputSink
from core.shell.models import PanelKind
from core.surface.scene import RectMM
from core.surface.store import SceneStore
from core.telemetry import STAGE0_BUDGETS, LatencyRecorder
from core.verify.models import Outcome

REPO = Path(__file__).resolve().parent.parent
INPUT = REPO / "core" / "input"
CAST = REPO / "core" / "cast"

#: The five modules `core/input/` is, and the five `core/cast/` is. Stated so a sixth has to be
#: added here deliberately, and so every walk below can prove it read a package rather than an
#: empty directory.
INPUT_MODULES = (
    "__init__.py",
    "correction.py",
    "feedback.py",
    "host.py",
    "keyboard.py",
    "layout.py",
)
CAST_MODULES = (
    "__init__.py",
    "controller.py",
    "pane.py",
    "skills.py",
    "source.py",
    "store.py",
    "window.py",
)

#: The one module the industrial artefact leaves out of `core/input/`, and the whole package it
#: leaves out. `core.input.host` is a module rather than a package on purpose: excluding all of
#: `core/input/` would take the projected keyboard with it, and a bench operator typing into the
#: desk is not computer control.
EXCLUDED_INPUT = "core.input.host"
SHIPPED_INPUT = ("core.input.layout", "core.input.keyboard", "core.input.correction")


def modules(package: Path, names: tuple[str, ...]) -> dict[str, ast.Module]:
    """Parse a package, and assert it is the package this file was written against.

    Keyed by the path rather than the file name: both packages have an `__init__.py`, and a dict
    keyed by the tail would silently merge them and audit eleven modules while claiming twelve.
    """
    parsed = {
        f"{package.name}/{name}": ast.parse((package / name).read_text(encoding="utf-8"))
        for name in names
    }
    on_disk = {path.name for path in package.glob("*.py")}
    assert on_disk == set(names), sorted(on_disk ^ set(names))
    return parsed


def imported_names(tree: ast.Module) -> list[str]:
    """Every module name imported, at any scope. A deferred import is still an import."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.append(node.module)
    return found


def frame(width: int, height: int, seed: int) -> NDArray[np.uint8]:
    """A frame that does not compress away, so a byte budget is a real budget."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


# --- The edition boundary. ------------------------------------------------------


def test_the_industrial_edition_excludes_cast_and_host_input() -> None:
    """The boundary is absence, so this asks the scanner `scripts/build_edition.py` asks.

    The artefact itself is checked in `tests/test_stage6a_import_graph.py`, which builds one. What
    is asserted here is the rule that build applies, and the *shape* of it: a whole package on one
    side of the line and a single module on the other.
    """
    assert INDUSTRIAL.excludes("core.cast")
    assert INDUSTRIAL.excludes("core.cast.controller")
    assert INDUSTRIAL.excludes(EXCLUDED_INPUT)
    # The positive half, over the same predicate: the keyboard ships industrially, and the whole of
    # `core/input/` ships in both desktop editions.
    for shipped in SHIPPED_INPUT:
        assert not INDUSTRIAL.excludes(shipped), shipped
    for edition in (WORKSHOP, DEVELOPER):
        assert not edition.excludes(EXCLUDED_INPUT)
        assert not edition.excludes("core.cast.controller")

    graph = scan_import_graph(REPO)
    assert "core.cast.controller" in graph, sorted(graph)[:5]
    assert EXCLUDED_INPUT in graph
    offences = [
        offence
        for offence in violations(INDUSTRIAL, graph)
        if "core.cast" in offence.imported or offence.imported == EXCLUDED_INPUT
    ]
    assert offences == [], offences

    # Paired positive: the scanner does report an import-time violation when there is one, so an
    # empty list above is a clean tree rather than a scanner that found nothing. The planted import
    # is in a module the industrial edition *ships*, which is what makes it a violation.
    module = "apps.spatial_server.perception"
    assert not INDUSTRIAL.excludes(module)
    fabricated = dict(graph)
    fabricated[module] = frozenset(
        set(graph[module])
        | {ImportSite(module=module, imported=EXCLUDED_INPUT, lineno=1, at_import_time=True)}
    )
    planted = [
        offence for offence in violations(INDUSTRIAL, fabricated) if offence.module == module
    ]
    assert len(planted) == 1, planted
    assert planted[0].imported == EXCLUDED_INPUT


# --- Neither package decides anything about a unit. -----------------------------


def test_input_and_cast_never_import_verify_or_guidance() -> None:
    """A window on a desk is not a verifier, and neither is a keyboard."""
    trees = modules(INPUT, INPUT_MODULES) | modules(CAST, CAST_MODULES)
    assert len(trees) == 13
    for name, tree in trees.items():
        for imported in imported_names(tree):
            assert not imported.startswith("core.verify"), (name, imported)
            assert not imported.startswith("core.guidance"), (name, imported)
    # Paired positive over the same walk: these packages do import from `core/`, so the assertion
    # above is about which modules rather than about a walk that read nothing.
    every = {imported for tree in trees.values() for imported in imported_names(tree)}
    assert "core.surface.scene" in every
    assert any(imported.startswith("core.do") for imported in every)


def test_input_and_cast_never_import_ai_or_providers() -> None:
    """The platform adapters live at the edge, behind Protocols these packages declare."""
    trees = modules(INPUT, INPUT_MODULES) | modules(CAST, CAST_MODULES)
    for name, tree in trees.items():
        for imported in imported_names(tree):
            top = imported.split(".")[0]
            assert top not in {"ai", "providers", "apps", "devices", "transport"}, (name, imported)
    # And the adapters really do exist, at the edge, so the rule above is a boundary rather than a
    # statement that nobody wrote one yet.
    assert (REPO / "providers" / "capture" / "window.py").is_file()
    assert "mss" in (REPO / "providers" / "capture" / "window.py").read_text(encoding="utf-8")


def test_neither_package_can_spell_a_verdict() -> None:
    """Stage 5.5's gate: an `Outcome` comes from a verifier, and a cast pane is not one."""
    for package, names in ((INPUT, INPUT_MODULES), (CAST, CAST_MODULES)):
        for name in names:
            text = (package / name).read_text(encoding="utf-8")
            assert len(text) > 100, name
            for word in ("PASS", "FAIL", "UNCERTAIN"):
                assert word not in text, (name, word)


# --- A keystroke can only come from a finger. ----------------------------------


def test_key_events_are_constructed_in_exactly_one_place() -> None:
    """Task 6's grep, as a standing rule: `origin="hit_test"` is only true if one module says so."""
    sites: list[str] = []
    for path in sorted(REPO.glob("core/**/*.py")) + sorted(REPO.glob("apps/**/*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "KeyEvent"
            ):
                sites.append(str(path.relative_to(REPO)))
    assert sites == ["core/input/keyboard.py"], sites


def test_no_untrusted_text_reaches_the_host_sink() -> None:
    """Walk every parameter of every method on the sink and the gate in front of it.

    What may cross into a host: a `Sequence[KeyEvent]`, a pixel point, and the id of a window
    already on the desk. Nothing else — and in particular no `str` of text, no `UntrustedText` and
    no mapping, which is how OCR output or a model's answer would arrive if it ever did.
    """
    tree = ast.parse((INPUT / "host.py").read_text(encoding="utf-8"))
    classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert {"HostInputSink", "FakeHostInput", "GatedHostInput"} <= set(classes)

    checked = 0
    for class_name in ("HostInputSink", "FakeHostInput", "GatedHostInput"):
        for node in classes[class_name].body:
            # Public methods only: `_refuse` takes the reason it is about to audit, which is this
            # module's own text and never a caller's.
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            for argument in node.args.args:
                if argument.arg == "self":
                    continue
                annotation = "" if argument.annotation is None else ast.unparse(argument.annotation)
                assert annotation, (class_name, node.name, argument.arg)
                assert "UntrustedText" not in annotation, (class_name, node.name)
                assert "Mapping" not in annotation and "dict" not in annotation, (
                    class_name,
                    node.name,
                )
                if annotation == "str":
                    # The one string that may cross, and it is a handle rather than content: the id
                    # of a window this desk is already casting. `click` is scoped to it.
                    assert argument.arg == "source_id", (class_name, node.name, argument.arg)
                checked += 1
    # Bounded from below: a walk that matched no method would satisfy every assertion above.
    assert checked > 10, checked

    # And the Protocol the platform implements takes a sequence of events for the one method that
    # types, which is the type-level half of the same rule.
    typing_method = HostInputSink.type_text
    assert typing_method.__annotations__["events"] is not str
    assert "KeyEvent" in str(typing_method.__annotations__["events"])


# --- No frames on the WebSocket, at four panes and sixty refreshes. -------------


@pytest.mark.asyncio
async def test_websocket_never_carries_image_bytes() -> None:
    """Task 5's payload assertion, restated over a run long enough to accumulate a leak."""
    # Sixty-one frames each, all different, so every refresh really does redraw — and four distinct
    # source ids, because `FakeCaptureSource` defaults them all to the same one and four panes over
    # one id is one pane.
    sources = [
        FakeCaptureSource(
            [frame(320, 240, seed=n * 1000 + tick) for tick in range(61)],
            source_id=f"window-{n}",
            title=f"Window {n}",
        )
        for n in range(4)
    ]
    store = PaneImageStore()
    scene = SceneStore()

    class Recorder:
        """A broadcaster that keeps every payload it was asked to push."""

        def __init__(self) -> None:
            self.payloads: list[str] = []

        async def broadcast(self) -> None:
            self.payloads.append(json.dumps(scene.scene.model_dump(mode="json")))

    hub = Recorder()
    controller = CastController(sources, store, scene, hub)
    for index, source in enumerate(sources):
        await controller.open(
            source.id, RectMM(x_mm=10.0 + index * 150.0, y_mm=20.0, w_mm=140.0, h_mm=100.0)
        )
    for tick in range(60):
        await controller.refresh(tick * 1.0)

    assert len(hub.payloads) > 60, len(hub.payloads)
    biggest = max(len(payload) for payload in hub.payloads)
    assert biggest > 400, biggest  # a payload holding nothing would pass the ceiling below
    assert biggest < 8192, biggest
    for payload in hub.payloads:
        assert "iVBOR" not in payload
        assert "data:image" not in payload
        assert "PNG" not in payload
    # And the bytes really are large, so what stayed off the wire was worth keeping off it.
    stored = sum(
        len(store.get(pane.content_hash)) for pane in controller.panes if pane.content_hash
    )
    assert stored > 4 * 20_000, stored


# --- This stage moved nothing underneath it. -----------------------------------


@pytest.mark.asyncio
async def test_stage0_latency_budgets_still_pass() -> None:
    """Seven limits, unchanged, and a cast redraw measured against the one it belongs to."""
    limits = {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS}
    assert limits == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }

    recorder = LatencyRecorder()
    scene = SceneStore(recorder=recorder)
    # Solid frames here rather than noise: this test is about the diff budget, and a window
    # showing two flat colours still costs a scene version each time it changes.
    plain = np.full((480, 640, 3), 90, dtype=np.uint8)
    other = np.full((480, 640, 3), 190, dtype=np.uint8)
    source = FakeCaptureSource([plain, other], title="Editor")
    controller = CastController([source], PaneImageStore(), scene)
    await controller.open(source.id, RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=150.0))
    await controller.refresh(1.0)

    result = next(item for item in STAGE0_BUDGETS if item.name == "scene_diff").check(recorder)
    assert result.samples >= 2
    assert result.measured_ms > 0.0
    assert result.measured_ms < 10.0
    assert result.ok


def test_stage5_5_verdict_assertions_still_pass() -> None:
    """An `Outcome` still cannot be read as a boolean, from anywhere including here."""
    for attribute in ("__bool__", "passed", "ok"):
        assert not hasattr(Outcome.PASS, attribute), attribute
    assert Outcome.UNCERTAIN is not Outcome.FAIL
    assert len(tuple(Outcome)) == 3


def test_stage6b_architecture_assertions_still_pass() -> None:
    """Stage 7 added no panel kind and removed none: the nine 6B ended with are the nine here."""
    assert tuple(kind.value for kind in PanelKind) == (
        "note",
        "clock",
        "timer",
        "list",
        "image",
        "reference",
        "status",
        "keyboard",
        "cast",
    )
    assert INDUSTRIAL.excludes("core.shell")


def test_cast_extra_is_not_a_default_dependency() -> None:
    """Screen capture needs a permission a person grants outside this process."""
    manifest = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    default = manifest["project"]["dependencies"]
    extras = manifest["project"]["optional-dependencies"]
    assert CAST_EXTRA in extras
    assert extras[CAST_EXTRA] == ["mss>=9.0,<11"]
    assert not any("mss" in requirement for requirement in default), default
    # Paired positive: the default list is a real list of real dependencies, so "mss is not in it"
    # is a fact about the manifest rather than about an empty list.
    assert len(default) > 5, default
    assert any(requirement.startswith("opencv") for requirement in default), default
    # Pinned, never "latest" — the rule every extra in this file follows.
    for name, requirements in extras.items():
        for requirement in requirements:
            assert ">=" in requirement, (name, requirement)
