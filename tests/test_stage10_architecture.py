"""Stage 10 Task 8 — the 10 → 11 gate, read off the source with `ast` and off a real build.

Eight claims, and every one of them is a claim about *absence*, which is the hardest kind of test
to write honestly: an absence over an empty read passes. So each negative below is paired with a
positive drawn from the same walk, the same artefact or the same registry, so that a mistyped
directory, a parse that returned nothing or a build that copied nothing fails rather than passes.

The claims:

1. `core.computer` is not in the industrial **artefact** — proven by running the build and
   scanning what it copied, because a scan of the source tree would be satisfied by a build that
   copied the wrong files.
2. No skill that synthesises an input into somebody's machine is below `consequential`,
   enumerated by name over the real registry with the counts asserted exactly.
3. `core/verify/` imports nothing from `core/computer/` at any scope, and names none of its
   types. A verdict may never rest on what a screen said about itself.
4. `core/computer/` imports no scene, store, hub or projector — by module *prefix*, because a
   word-matching assertion would pass a module doing the same thing under another name.
5. Every string that crosses out of `core/computer/` is `UntrustedText`, enumerated by file and
   by source text rather than counted.
6. No platform package is imported at module scope anywhere in `providers/accessibility/` or
   `providers/pointer/` — Stage 13 added the second directory to the same walk.
7. `STAGE0_BUDGETS` still has exactly seven rows, with its seven values. A screen read is not a
   desk latency, and this stage added no row.
8. `"PASS"`, `"FAIL"` and `"UNCERTAIN"` do not appear in `core/computer/`, extending the Stage
   5.5 gate to this package.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from core.computer import apps, browser, pointer
from core.do.registry import SkillRegistry
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.editions.manifest import INDUSTRIAL, Edition, scan_import_graph, violations
from core.telemetry import STAGE0_BUDGETS
from scripts.build_edition import build

REPO = Path(__file__).resolve().parent.parent
COMPUTER = REPO / "core" / "computer"
VERIFY = REPO / "core" / "verify"
ACCESSIBILITY = REPO / "providers" / "accessibility"
#: Stage 13's pointer port and its one adapter. Walked beside `providers/accessibility/` by
#: `test_no_platform_package_is_imported_at_module_scope`: both are ports whose adapters bind an
#: operating system, and this suite imports every one of them on whatever machine it runs on.
POINTER = REPO / "providers" / "pointer"

#: Module prefixes `core/computer/` may not import, at any scope. Prefixes, not words: a module
#: that drew on the desk under another name would satisfy a substring check for "scene".
FORBIDDEN_PREFIXES = ("core.surface", "core.verify", "apps", "devices", "transport", "ai")

#: The platform bindings the two adapters need. Each is importable on exactly one operating
#: system, which is why none of them may sit at module scope: this suite imports both adapters.
PLATFORM_PACKAGES = frozenset(
    {
        "ApplicationServices",
        "AppKit",
        "Quartz",
        "objc",
        "Foundation",
        "pyatspi",
        "gi",
        "Xlib",
    }
)

#: What a module under `providers/accessibility/` may import *at module scope*. Everything else
#: belongs inside the method that needs it.
MODULE_SCOPE_ALLOWED = frozenset(
    {"__future__", "sys", "core", "providers", "typing", "dataclasses", "collections"}
)

#: Every skill this stage registers, and the tier each one carries. Named exhaustively rather than
#: filtered: a fourteenth skill registered later fails the equality below whatever tier it has.
EXPECTED_TIERS = {
    # Pointer and keys — every one synthesises an input, so every one is `consequential`.
    "computer.move": RiskTier.consequential,
    "computer.click": RiskTier.consequential,
    "computer.drag": RiskTier.consequential,
    "computer.key_combination": RiskTier.consequential,
    # Withdrawing authority. `info`, deliberately: a `reversible` revocation would put
    # "drive this host again" in the undo journal.
    "computer.revoke": RiskTier.info,
    # Windows and applications. Listing is a read; the other three act.
    "computer.list_windows": RiskTier.info,
    "computer.focus_window": RiskTier.consequential,
    "computer.close_window": RiskTier.consequential,
    "computer.launch_app": RiskTier.consequential,
    # A browser. Reading a tab is a read; the other three act inside somebody's session.
    "browser.read": RiskTier.info,
    "browser.navigate": RiskTier.consequential,
    "browser.fill": RiskTier.consequential,
    "browser.click": RiskTier.consequential,
}

#: The skills that put an event into somebody's machine, or change what it is doing. Every one is
#: `consequential` above; this names them so the count can be asserted from both directions.
ACTING_SKILLS = frozenset(
    name for name, tier in EXPECTED_TIERS.items() if tier is RiskTier.consequential
)

#: The two skills a `screen_read` licence buys on its own, and nothing else.
READING_SKILLS = frozenset({"computer.list_windows", "browser.read"})

#: Where `UntrustedText` is constructed inside `core/computer/`, by file and by the source text of
#: the construction. One factory, one call: `screen_text`. Everything else in the package routes
#: through it, so there is one place to check that a screen's own words carry their source.
UNTRUSTED_SITES = {
    "models.py": "UntrustedText(value=value, source=UntrustedSource.host_screen)",
}

#: Model fields that hold something a screen said about itself. Each must be annotated
#: `UntrustedText`, optionally optional — never `str`.
SCREEN_TEXT_FIELDS = frozenset({"title", "app_name", "selection", "label", "value", "text"})


def python_files(root: Path) -> Iterator[Path]:
    yield from sorted(root.rglob("*.py"))


def modules_imported(path: Path) -> set[str]:
    """Every module this file imports, at any scope, by dotted name."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def module_scope_imports(path: Path) -> set[str]:
    """Only the imports at the top level of the file — the ones that run on import."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module.split(".")[0])
    return names


def deferred_imports(path: Path) -> set[str]:
    """Imports written inside a function — the fail-closed seam this package is built on."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names.add(node.module.split(".")[0])
    return names


def names_used(root: Path) -> set[str]:
    """Every identifier and attribute mentioned anywhere under `root`."""
    used: set[str] = set()
    for path in python_files(root):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
    return used


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by this module. Built, not assumed."""
    out = tmp_path_factory.mktemp("stage10arch") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="10-arch")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


@pytest.fixture(scope="module")
def registry() -> SkillRegistry:
    """Every skill this stage registers, in one registry, through the real `register` functions."""
    built = SkillRegistry()
    pointer.register(built)
    apps.register(built)
    browser.register(built)
    return built


# --- 1. The artefact -----------------------------------------------------------------------


def test_computer_use_is_absent_from_the_industrial_artefact(artefact: Path) -> None:
    """The boundary is the file not being copied, checked on what the build actually produced."""
    for absent in (
        artefact / "core" / "computer",
        artefact / "providers" / "accessibility",
        artefact / "providers" / "browser",
        artefact / "providers" / "ocr" / "typed.py",
    ):
        assert not absent.exists(), absent

    # Nor by another name: no shipped module anywhere in the artefact writes an import of the
    # excluded package, and the manifest agrees there are no violations in what was copied.
    graph = scan_import_graph(artefact)
    assert graph, "the artefact's import graph is empty, so nothing below was checked"
    assert violations(INDUSTRIAL, graph) == ()
    for module in graph:
        assert not module.startswith("core.computer"), module
        assert not module.startswith("providers.accessibility"), module
    # No shipped module *runs* an import of the excluded package. `at_import_time` is the whole
    # distinction: `computer_runtime.py` ships in every edition and names `core.computer` inside
    # the function that needs it, which is the fail-closed seam the build lists rather than a hole.
    at_import_time = {
        (site.module, site.imported)
        for sites in graph.values()
        for site in sites
        if site.at_import_time and site.imported.startswith("core.computer")
    }
    assert at_import_time == set(), sorted(at_import_time)
    # Paired positive over the same graph: the deferred sites *are* there, so the set above is
    # empty because of `at_import_time` and not because nothing names the package at all.
    deferred = {
        site.module
        for sites in graph.values()
        for site in sites
        if not site.at_import_time and site.imported.startswith("core.computer")
    }
    assert "apps.spatial_server.computer_runtime" in deferred, sorted(deferred)

    # The paired positives over the same artefact and the same graph: verification ships, it ships
    # whole, and the source tree really does hold the package the artefact does not — so every
    # absence above is a boundary rather than an empty build or an unwritten package.
    verify = artefact / "core" / "verify"
    assert verify.is_dir()
    assert len(list(verify.glob("*.py"))) > 10
    assert len([module for module in graph if module.startswith("core.verify")]) > 10
    assert (COMPUTER / "pointer.py").is_file()
    assert (ACCESSIBILITY / "macos.py").is_file()
    # And the runtime that reads a screen *does* ship, because it is under `apps/` and every
    # edition gets it: its `core.computer` import is deferred, which is what makes it fail closed.
    runtime = artefact / "apps" / "spatial_server" / "computer_runtime.py"
    assert runtime.is_file()
    assert "core.computer" not in module_scope_imports(runtime)
    assert "core" in deferred_imports(runtime)


# --- 2. Tiers ------------------------------------------------------------------------------


def test_no_skill_that_drives_a_machine_is_below_consequential(registry: SkillRegistry) -> None:
    """The other half of the gate, enumerated by name over the real registry."""
    registered = {spec.name: spec for spec in registry.specs()}
    # Equality, not containment: a fourteenth skill added later fails here whatever tier it has,
    # which is the only way an enumeration stays exhaustive.
    assert set(registered) == set(EXPECTED_TIERS), sorted(set(registered) ^ set(EXPECTED_TIERS))
    for name, tier in EXPECTED_TIERS.items():
        assert registered[name].tier is tier, name

    acting = {name for name, spec in registered.items() if spec.tier is RiskTier.consequential}
    assert acting == ACTING_SKILLS, sorted(acting ^ ACTING_SKILLS)
    assert len(acting) == 10
    for name in acting:
        spec = registered[name]
        # Nothing here claims to be undoable: a cursor that arrived, a chord that was pressed and
        # a window that closed have all happened, and reporting a restored state would be a claim
        # nobody observed.
        assert spec.reverser is None, name
        assert spec.tier is not RiskTier.info, name
        assert spec.tier is not RiskTier.reversible, name
        assert Capability.computer_control in spec.capabilities, name

    # The paired positive: three skills are *not* consequential, and the two reads are exactly the
    # ones a reading licence buys — so the ten above are a tier and not the whole registry.
    lower = {name for name, spec in registered.items() if spec.tier is RiskTier.info}
    assert lower == READING_SKILLS | {"computer.revoke"}
    assert len(lower) == 3
    for name in READING_SKILLS:
        assert registered[name].capabilities == frozenset({Capability.screen_read}), name
        assert Capability.computer_control not in registered[name].capabilities, name
    # And exactly one skill in this repository declares `process_launch`, over the whole registry.
    launching = {
        name
        for name, spec in registered.items()
        if Capability.process_launch in spec.capabilities
    }
    assert launching == {"computer.launch_app"}


# --- 3. A verdict never rests on a screen --------------------------------------------------


def test_verification_cannot_see_the_computer() -> None:
    """`core/verify/` imports nothing from `core/computer/`, at any scope, and names none of it."""
    files = list(python_files(VERIFY))
    assert len(files) > 10, "the verify package was not read, so nothing below was checked"
    for path in files:
        for module in modules_imported(path):
            assert not module.startswith("core.computer"), (path.name, module)
            assert not module.startswith("providers.accessibility"), (path.name, module)

    used = names_used(VERIFY)
    for symbol in ("ScreenSnapshot", "ElementNode", "WindowInfo", "ScreenModel", "Basis"):
        assert symbol not in used, symbol

    # The paired positive over the same two walks: verification does import a normalizer and does
    # name the things it judges, so the absences above are about `core/computer/`.
    all_imports = {module for path in files for module in modules_imported(path)}
    assert "core.desk_sense.normalize" in all_imports
    assert "Outcome" in used
    assert "RectMM" in used


# --- 4. Nothing here draws on the desk -----------------------------------------------------


def test_the_computer_package_reaches_no_surface_no_device_and_no_app() -> None:
    """By module prefix, so a module doing the same thing under another name is caught too."""
    files = list(python_files(COMPUTER))
    assert len(files) >= 7, sorted(path.name for path in files)
    for path in files:
        imported = modules_imported(path)
        for module in imported:
            for prefix in FORBIDDEN_PREFIXES:
                assert module != prefix and not module.startswith(f"{prefix}."), (
                    path.name,
                    module,
                )

    # The paired positive over the same walk: the package does import the gateway's vocabulary,
    # which is how a skill reaches it at all — so the walk found imports to reject.
    all_imports = {module for path in files for module in modules_imported(path)}
    assert "core.do.registry" in all_imports
    assert "core.do.untrusted" in all_imports
    assert "core.do.risk" in all_imports
    # `core.cast.source` is the one exception and it is the point: the screen model consumes the
    # capture *port* casting already defined rather than opening a second grabber. A port, not a
    # controller — nothing here schedules a capture or knows a pane exists.
    cast = {module for module in all_imports if module.startswith("core.cast")}
    assert cast == {
        "core.cast.source",
        "core.cast.source.CaptureSource",
        "core.cast.source.CaptureUnavailable",
    }, sorted(cast)


# --- 5. Every string is untrusted ----------------------------------------------------------


def test_every_string_leaving_the_package_is_untrusted() -> None:
    """One constructor, named by file and by source text, and no screen field typed `str`."""
    constructions: dict[str, list[str]] = {}
    for path in python_files(COMPUTER):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "UntrustedText"
            ):
                constructions.setdefault(path.name, []).append(ast.unparse(node))
    # Exactly one site, in exactly one file, with exactly that text: a second constructor is where
    # a source label gets to be wrong, and `screen_text` exists so there is only one.
    assert {name: texts[0] for name, texts in constructions.items()} == UNTRUSTED_SITES
    assert sum(len(texts) for texts in constructions.values()) == 1

    # And no field holding something a screen said is a plain `str`.
    checked = 0
    for path in python_files(COMPUTER):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for statement in node.body:
                if not isinstance(statement, ast.AnnAssign) or not isinstance(
                    statement.target, ast.Name
                ):
                    continue
                if statement.target.id not in SCREEN_TEXT_FIELDS:
                    continue
                annotation = ast.unparse(statement.annotation)
                assert "UntrustedText" in annotation, (path.name, node.name, annotation)
                checked += 1
    # Bounded from below *and* above: zero would mean the walk found no such field, and a number
    # far above this would mean the field list stopped describing the package.
    assert 5 <= checked <= 12, checked

    # The paired positive: `screen_text` is what the rest of the package calls, in more than one
    # module, so the single construction site above is a funnel rather than a package that never
    # reads a string.
    callers = {
        path.name
        for path in python_files(COMPUTER)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "screen_text"
    }
    assert {"screen.py", "tree.py"} <= callers, sorted(callers)


# --- 6. No platform binding at import time -------------------------------------------------


def test_no_platform_package_is_imported_at_module_scope() -> None:
    """An import-time binding would make the port unimportable on the other operating system."""
    # Both ports, in one walk: Stage 10's accessibility tree and Stage 13's pointer. The count is
    # the sum of the two directories, so extending the walk and updating the number happen
    # together — updating the number alone is how this assertion stops biting.
    files = list(python_files(ACCESSIBILITY)) + list(python_files(POINTER))
    assert len(files) == 7, sorted(str(path.relative_to(REPO)) for path in files)
    for path in files:
        scope = module_scope_imports(path)
        assert not (scope & PLATFORM_PACKAGES), (path.name, sorted(scope & PLATFORM_PACKAGES))
        assert scope <= MODULE_SCOPE_ALLOWED, (path.name, sorted(scope - MODULE_SCOPE_ALLOWED))

    # The paired positive: each adapter really does bind a platform package — inside a method.
    # Without this, a set of empty files would satisfy every assertion above.
    assert "ApplicationServices" in deferred_imports(ACCESSIBILITY / "macos.py")
    assert "pyatspi" in deferred_imports(ACCESSIBILITY / "atspi.py")
    # `providers/pointer/macos.py` binds `Quartz` inside `__init__` and raises
    # `PointerUnavailable` when the `computer` extra is absent, so it imports on any machine.
    assert "Quartz" in deferred_imports(POINTER / "macos.py")
    for path in (ACCESSIBILITY / "macos.py", ACCESSIBILITY / "atspi.py", POINTER / "macos.py"):
        assert deferred_imports(path) & PLATFORM_PACKAGES, path.name


# --- 7. No new budget ----------------------------------------------------------------------


def test_the_stage0_budgets_are_untouched() -> None:
    """Seven rows, seven values. A slow screen does not make a slower desk acceptable."""
    assert len(STAGE0_BUDGETS) == 7
    assert tuple((budget.name, budget.limit_ms) for budget in STAGE0_BUDGETS) == (
        ("scene_diff", 10.0),
        ("ws_transport", 10.0),
        ("browser_update", 10.0),
        ("projector_update", 30.0),
        ("end_to_end", 100.0),
        ("full_snapshot", 500.0),
        ("reconnect_resync", 1000.0),
    )
    names = {budget.name for budget in STAGE0_BUDGETS}
    assert "computer_screen" not in names
    assert "screen_read" not in names
    assert "tree_read" not in names


# --- 8. Nothing here reaches a verdict -----------------------------------------------------


def test_no_outcome_string_appears_in_the_computer_package() -> None:
    """The Stage 5.5 gate, extended: a screen may cause a click and never a `PASS`."""
    literals: set[str] = set()
    identifiers: set[str] = set()
    for path in python_files(COMPUTER):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Docstrings are read past deliberately: `core/computer/__init__.py` explains in prose why
        # a verdict may never come from here, and a grep would call that explanation a violation.
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.add(node.value)
            elif isinstance(node, ast.Name):
                identifiers.add(node.id)
            elif isinstance(node, ast.Attribute):
                identifiers.add(node.attr)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                identifiers.update(alias.name for alias in node.names)
    for word in ("PASS", "FAIL", "UNCERTAIN"):
        assert word not in literals, word
    for symbol in ("Outcome", "Verdict", "UncertainReason", "ObservationResult"):
        assert symbol not in identifiers, symbol

    # The paired positives over the same two sets: the walk really did collect this package's own
    # literals and its own names, so the absences above are about the words and not an empty read.
    assert "pixels" in literals
    assert "tree" in literals
    assert "ScreenSnapshot" in identifiers
    assert "screen_text" in identifiers
    assert len(literals) > 100, len(literals)
