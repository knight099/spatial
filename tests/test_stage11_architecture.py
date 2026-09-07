"""Stage 11 Task 8 — the 11 → 12 gate, read off the source with `ast` and off a real build.

Eight claims, and all but one of them are claims about *absence*, which is the hardest kind of test
to write honestly: an absence over an empty read passes. So each negative below is paired with a
positive drawn from the same walk, the same closure or the same artefact, so that a mistyped
directory, a parse that returned nothing or a build that copied nothing fails rather than passes.

The gate's substance is the second claim. A link is a *claim* — this desk's belief that the bracket
on the bench and the row on the monitor are the same thing — assembled from a window title a page
wrote, a coincidence in time, or a proximity in millimetres nobody has yet measured on real
hardware. A verdict is the opposite kind of statement: whether a unit may ship. So the transitive
import closure of every module that constructs a `Verdict` is computed and asserted to contain
nothing from `core/fusion/` at all. Not "no call reaches it" — nothing in the closure can even name
it, which is the only version of this assertion that survives somebody adding a helper.

The claims:

1. `core/verify/` imports nothing from `core/fusion/` at any scope, and names none of its types.
2. No module that constructs a `Verdict` can reach `core.fusion`, by transitive closure.
3. Nothing in `core/fusion/` returns a `bool` from a judging method, and no confidence is compared
   against a numeric literal to produce one — a link is ranked by *why* we believe it.
4. `core/fusion/` imports no `apps`, `devices`, `transport` or `providers`, by module prefix.
5. `core.fusion` is absent from the industrial **artefact**, proven by running the build.
6. The timeline still has exactly three writers, and none of them is fusion: a store that wrote
   the history a verifier reads would be a screen reaching a verdict the long way round.
7. `STAGE0_BUDGETS` still has exactly seven rows, with its seven values.
8. `"PASS"`, `"FAIL"` and `"UNCERTAIN"` do not appear in `core/fusion/`, extending the Stage 5.5
   gate to this package.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from core.editions.manifest import INDUSTRIAL, Edition, scan_import_graph, violations
from core.telemetry import STAGE0_BUDGETS
from scripts.build_edition import build
from tests.test_stage6a_import_graph import STAGE11_PRUNED

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "core"
FUSION = CORE / "fusion"
VERIFY = CORE / "verify"

#: The modules that construct a `Verdict`, from Stage 5.5's own enumeration. Re-derived below
#: rather than trusted, so a third one added later widens this closure instead of escaping it.
VERDICT_MODULES = ("core.verify.base", "core.verify.service")

#: Module prefixes `core/fusion/` may not import, at any scope. Prefixes, not words: a module doing
#: the same thing under another name would satisfy a substring check for "camera".
FORBIDDEN_PREFIXES = ("apps", "devices", "transport", "providers", "ai", "core.verify")

#: The two `-> bool` functions this package is allowed, named exhaustively. Both are lexical: they
#: ask what words a phrase contains, which is a fact about the phrase and not a judgement about a
#: link. Anything about a *link* answers with a basis, a confidence and a reason.
LEXICAL_PREDICATES = frozenset({"refers", "asks_for_the_screen"})

#: Method and function names that decide something about a link. None of them may answer `bool`.
JUDGING_NAMES = frozenset(
    {
        "resolve",
        "confirm",
        "add",
        "expire",
        "by_proximity",
        "by_serial",
        "by_coincidence",
        "link",
        "links",
        "holds",
        "believe",
        "matches",
        "is_linked",
        "correlate",
    }
)

#: Every file that appends to the timeline. Three, and this is the whole list: perception's own
#: adapter, Desk Sense, and the audited step-boundary stamp. `core/fusion/` is not among them.
TIMELINE_WRITERS = frozenset(
    {
        "core/world/timeline.py",
        "core/desk_sense/service.py",
        "apps/spatial_server/verify_runtime.py",
    }
)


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


def module_path(module: str) -> Path | None:
    """Where a dotted `core.*` module lives, or `None` if it is not a module in this tree."""
    candidate = REPO / Path(*module.split("."))
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    if (candidate / "__init__.py").is_file():
        return candidate / "__init__.py"
    return None


def closure(roots: tuple[str, ...]) -> set[str]:
    """Every module reachable from `roots` by following imports, in this tree only.

    Read off the source rather than by importing: a module with an import-time side effect can
    lie to a scanner that imports it, which is the reason `scan_import_graph` works this way too.
    """
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        path = module_path(module)
        if path is None:
            continue
        seen.add(module)
        pending.extend(modules_imported(path))
    return seen


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by this module. Built, not assumed."""
    out = tmp_path_factory.mktemp("stage11arch") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="11-arch")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


# --- 1. Verification cannot see a link -----------------------------------------------------


def test_verification_cannot_see_fusion() -> None:
    """`core/verify/` imports nothing from `core/fusion/`, at any scope, and names none of it."""
    files = list(python_files(VERIFY))
    assert len(files) > 10, "the verify package was not read, so nothing below was checked"
    for path in files:
        for module in modules_imported(path):
            assert not module.startswith("core.fusion"), (path.name, module)

    used = names_used(VERIFY)
    for symbol in ("Link", "LinkBasis", "LinkStore", "DisplayPose", "Referent", "LinkResult"):
        assert symbol not in used, symbol

    # The paired positives over the same two walks: verification does import a normalizer and does
    # name the things it judges, so the absences above are about `core/fusion/` rather than an
    # empty read of a mistyped directory.
    all_imports = {module for path in files for module in modules_imported(path)}
    assert "core.desk_sense.normalize" in all_imports
    assert "Outcome" in used
    assert "RectMM" in used


# --- 2. The gate: no screen-derived value can reach a verdict -------------------------------


def test_no_verdict_can_reach_a_link() -> None:
    """Every `Verdict` construction site's whole import closure, and no fusion in any of them."""
    constructing: set[str] = set()
    for path in python_files(CORE):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Verdict"
            ):
                relative = path.relative_to(REPO).with_suffix("")
                constructing.add(".".join(relative.parts))
    # Re-derived rather than trusted: a third module that mints a verdict is added to the closure
    # below rather than slipping past a hard-coded pair.
    assert sorted(constructing) == sorted(VERDICT_MODULES), sorted(constructing)

    reachable = closure(tuple(sorted(constructing)))
    # The positive half first, over the same closure: it is a real closure of real modules, so the
    # absences below are about `core.fusion` and not about a traversal that stopped immediately.
    assert len(reachable) > 20, sorted(reachable)
    assert "core.verify.models" in reachable
    assert "core.desk_sense.normalize" in reachable
    for module in sorted(reachable):
        assert not module.startswith("core.fusion"), module
        # And the other half of the same sentence: a screen may cause a click and never a `PASS`,
        # so nothing a verdict can reach may name the package that reads a screen either.
        assert not module.startswith("core.computer"), module

    # And nothing under `core/fusion/` constructs one, from the other direction.
    for path in python_files(FUSION):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Verdict", path.name


# --- 3. A belief is not a boolean ----------------------------------------------------------


def test_nothing_in_fusion_answers_a_link_question_with_a_bool() -> None:
    """Two lexical predicates, named; every other answer carries a basis and a confidence."""
    boolean: dict[str, str] = {}
    checked = 0
    for path in python_files(FUSION):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            checked += 1
            returns = "" if node.returns is None else ast.unparse(node.returns)
            if returns == "bool":
                boolean[node.name] = path.name
            if node.name in JUDGING_NAMES:
                assert returns != "bool", f"{path.name}:{node.name}"
                assert returns != "", f"{path.name}:{node.name} has no return annotation"
    # Bounded from below: zero functions walked would satisfy every assertion above.
    assert checked > 30, checked
    assert set(boolean) == LEXICAL_PREDICATES, sorted(boolean)
    assert set(boolean.values()) == {"reference.py"}, sorted(boolean.values())

    # And no confidence is compared against a number to produce one. Two confidences compared with
    # each other is how ambiguity is measured and is fine; a literal threshold is where a claim
    # quietly becomes a decision.
    for path in python_files(FUSION):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Compare):
                continue
            rendered = ast.unparse(node)
            if "confidence" not in rendered:
                continue
            for operand in [node.left, *node.comparators]:
                assert not isinstance(operand, ast.Constant) or not isinstance(
                    operand.value, int | float
                ), f"{path.name}: {rendered}"


# --- 4. Nothing here touches hardware, a route or a model ----------------------------------


def test_the_fusion_package_reaches_no_app_no_device_and_no_provider() -> None:
    """By module prefix, so a module doing the same thing under another name is caught too."""
    files = list(python_files(FUSION))
    assert len(files) >= 7, sorted(path.name for path in files)
    for path in files:
        for module in modules_imported(path):
            for prefix in FORBIDDEN_PREFIXES:
                assert module != prefix and not module.startswith(f"{prefix}."), (
                    path.name,
                    module,
                )

    # The paired positive over the same walk: the package does import the gateway's vocabulary and
    # the one geometry solver in this repository, so the walk found imports to reject.
    all_imports = {module for path in files for module in modules_imported(path)}
    assert "core.do.untrusted" in all_imports
    assert "core.do.registry" in all_imports
    assert "core.geometry.homography" in all_imports
    # And no screen type: the runtime builds plain views, so nothing here can read a window.
    assert not any(module.startswith("core.computer") for module in all_imports)


# --- 5. The artefact ------------------------------------------------------------------------


def test_fusion_is_absent_from_the_industrial_artefact(artefact: Path) -> None:
    """The boundary is the file not being copied, checked on what the build actually produced."""
    assert not (artefact / "core" / "fusion").exists()

    graph = scan_import_graph(artefact)
    assert graph, "the artefact's import graph is empty, so nothing below was checked"
    assert violations(INDUSTRIAL, graph) == ()
    for module in graph:
        assert not module.startswith("core.fusion"), module
    # No shipped module *runs* an import of the excluded package. `at_import_time` is the whole
    # distinction: `fusion_runtime.py` and `routes/fusion.py` ship in every edition and name
    # `core.fusion` inside the functions that need it — the fail-closed seam the build lists.
    at_import_time = {
        (site.module, site.imported)
        for sites in graph.values()
        for site in sites
        if site.at_import_time and site.imported.startswith("core.fusion")
    }
    assert at_import_time == set(), sorted(at_import_time)
    deferred = {
        site.module
        for sites in graph.values()
        for site in sites
        if not site.at_import_time and site.imported.startswith("core.fusion")
    }
    assert "apps.spatial_server.fusion_runtime" in deferred, sorted(deferred)

    # The paired positives over the same artefact: verification ships whole, the source tree really
    # does hold the package the artefact does not, and the runtime that reads it ships — so every
    # absence above is a boundary rather than an empty build.
    assert (artefact / "core" / "verify").is_dir()
    assert len([module for module in graph if module.startswith("core.verify")]) > 10
    assert (FUSION / "correlate.py").is_file()
    assert (artefact / "apps" / "spatial_server" / "fusion_runtime.py").is_file()
    assert (artefact / "apps" / "spatial_server" / "routes" / "fusion.py").is_file()

    # And this stage's tests were pruned from the artefact, all eight of them, because each names
    # the excluded package. The list is `STAGE11_PRUNED`, so a new one that is not in it fails
    # `tests/test_stage6a_import_graph.py` rather than shipping.
    assert len(STAGE11_PRUNED) == 8, sorted(STAGE11_PRUNED)
    for name in STAGE11_PRUNED:
        assert not (artefact / name).exists(), name
    # The paired positive: tests that name nothing excluded are still there.
    assert (artefact / "tests" / "test_server.py").is_file()


# --- 6. The timeline's three writers -------------------------------------------------------


def test_the_timeline_still_has_exactly_three_writers() -> None:
    """A store that wrote the history a verifier reads would reach a verdict the long way round."""
    writers: set[str] = set()
    for root in (CORE, REPO / "apps"):
        for path in python_files(root):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "append"
                    and "timeline" in ast.unparse(node.func.value).lower()
                ):
                    writers.add(path.relative_to(REPO).as_posix())
    assert writers == set(TIMELINE_WRITERS), sorted(writers ^ set(TIMELINE_WRITERS))
    # Which is a positive assertion as well as a negative one: three named files, so a walk that
    # found nothing fails here. And none of them is this stage's.
    assert len(writers) == 3
    for writer in writers:
        assert "fusion" not in writer, writer


# --- 7. No new budget ----------------------------------------------------------------------


def test_the_stage0_budgets_are_untouched() -> None:
    """Seven rows, seven values. Slow correlation does not make a slower desk acceptable."""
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
    for absent in ("fusion_correlate", "fusion", "link_correlate"):
        assert absent not in names, absent


# --- 8. Nothing here reaches an outcome ----------------------------------------------------


def test_no_outcome_string_appears_in_the_fusion_package() -> None:
    """The Stage 5.5 gate, extended: a link may cause a panel and never a `PASS`."""
    literals: set[str] = set()
    identifiers: set[str] = set()
    for path in python_files(FUSION):
        # Docstrings are read past deliberately: this package explains in prose why a verdict may
        # never rest on a link, and a grep would call that explanation a violation.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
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
    # literals and names, so the absences above are about the words and not an empty read.
    assert "temporal_coincidence" in literals
    assert "no_tree" in literals
    assert "Link" in identifiers
    assert "LinkBasis" in identifiers
    assert len(literals) > 80, len(literals)
