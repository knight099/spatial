"""Stage 12 Task 1 — the release blocker, written before the feature it blocks.

This file was written first, deliberately, and the plan says why: an assertion written after the
package is an assertion written *around* whatever got built. The claim it defends is the whole
reason this stage is last in the platform's order —

    **Nothing proactive may act unasked.**

There is exactly one function in `core/proactive/` that reaches `DoGateway.execute`, it takes an
operator's `Acceptance` as a parameter, and an `Offer` holds no handle it could have acted with.
If any of that stops being true, this stage does not ship: a proactive path that mutates without
a confirmation is a release blocker, not a finding.

Every negative below is paired with a positive drawn from the same walk, the same artefact or the
same registry, because an absence over an empty read passes. Three of them are worth naming: the
gateway-call assertion asserts the acceptance site **is** found (a package that never reaches the
gateway at all must not pass a test about how it reaches the gateway); the handle assertion asserts
`Offer` does carry a skill *name*; and the artefact assertion asserts `core/verify/` shipped whole
from the same build.

The claims:

1. One gateway call site in the package, in `accept.py`, in a function taking an acceptance.
2. `Offer` holds no handle, and no field that could be one.
3. `DoGateway`'s public surface is unchanged from Stage 3 — this stage adds no entry point.
4. `core.proactive` is absent from the industrial **artefact**, proven by running the build.
5. `core/proactive/` imports no `apps`, `devices`, `transport` or `providers`.
6. `core/verify/` is untouched by it, and no `Outcome` word appears in the package.
7. `STAGE0_BUDGETS` still has exactly seven rows, with its seven values.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from core.editions.manifest import INDUSTRIAL, Edition, scan_import_graph, violations
from core.telemetry import STAGE0_BUDGETS
from scripts.build_edition import build
from tests.test_stage6a_import_graph import STAGE12_PRUNED

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "core"
PROACTIVE = CORE / "proactive"
VERIFY = CORE / "verify"

#: `DoGateway`'s public surface as Stage 3 settled it: four properties and nine methods. Pinned by
#: value, so a proactive entry point added to the gateway — `suggest`, `offer`, `act_on` — fails
#: here rather than being reviewed. Acting on a suggestion is `execute`, or it is nothing.
GATEWAY_SURFACE = frozenset(
    {
        "journal",
        "policy",
        "audit",
        # Stage 12's one addition, and it is a *read*: the registry this gateway already
        # authorises against, so an offer can ask a skill what tier it declares. The alternative
        # was a second `SkillRegistry` built beside this one, which would have been a second answer
        # about how risky a skill is. It grants nothing — `PolicyEngine` holds the same object.
        "registry",
        "session",
        "login",
        "logout",
        "issue_token",
        "describe",
        "request_confirmation",
        "execute",
        "peek_undo",
        "undo",
    }
)

#: The one module in `core/proactive/` allowed to name the gateway at all.
ACCEPTANCE_MODULE = "accept.py"

#: Module prefixes the package may not import, at any scope. Prefixes rather than words: a module
#: doing the same thing under another name would satisfy a substring check.
FORBIDDEN_PREFIXES = ("apps", "devices", "transport", "providers", "ai")

#: Field names that would make an `Offer` an action rather than a description of one.
HANDLE_FIELDS = frozenset({"handle", "handle_id", "handle_ids", "token", "wire_token"})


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


def enclosing_function(tree: ast.Module, target: ast.AST) -> ast.FunctionDef | None:
    """The `def` a node sits inside, or `None` if it is at module scope.

    A gateway call at module scope is the failure this walks for: it would run on import and
    could not possibly have been handed an acceptance.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for inner in ast.walk(node):
            if inner is target:
                return node
    return None


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by this module. Built, not assumed."""
    out = tmp_path_factory.mktemp("stage12arch") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="12-arch")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


# --- 1. The blocker ------------------------------------------------------------------------


def test_no_path_from_a_suggestion_to_an_execution() -> None:
    """One `.execute(` in the package, in `accept.py`, inside a function taking an acceptance."""
    sites: list[tuple[str, int, str]] = []
    files = list(python_files(PROACTIVE))
    # The paired positive that guards the whole test: a package of one docstring would satisfy
    # every assertion below by having no code in it.
    assert {path.name for path in files} >= {
        "models.py",
        "budget.py",
        "notice.py",
        "present.py",
        ACCEPTANCE_MODULE,
    }, sorted(path.name for path in files)

    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"execute", "undo", "request_confirmation"}
            ):
                enclosing = enclosing_function(tree, node)
                sites.append(
                    (path.name, node.lineno, "" if enclosing is None else enclosing.name)
                )

    # Enumerated by file, and the count is exact: a second call site anywhere fails, and so does
    # zero, which is what makes this a test about the path rather than about its absence.
    assert len(sites) == 2, sites
    for name, _lineno, function in sites:
        assert name == ACCEPTANCE_MODULE, sites
        assert function != "", f"a gateway call at module scope in {name}"

    # And the entry point takes an operator's acceptance as a parameter. Not "somewhere in the
    # module": the function that holds the call is the function that must have been handed one.
    tree = ast.parse((PROACTIVE / ACCEPTANCE_MODULE).read_text(encoding="utf-8"))
    holders = {function for _name, _lineno, function in sites}
    for holder in sorted(holders):
        definition = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == holder
        )
        parameters = {
            argument.arg
            for argument in (*definition.args.args, *definition.args.kwonlyargs)
        }
        assert "acceptance" in parameters, (holder, sorted(parameters))

    # No other module in the package may even name the gateway, so a helper cannot be handed one.
    for path in files:
        if path.name == ACCEPTANCE_MODULE:
            continue
        for module in modules_imported(path):
            assert "gateway" not in module, (path.name, module)


def test_an_offer_holds_no_handle() -> None:
    """An offer describes what would happen. A handle on it would be an action waiting."""
    from core.proactive.models import Offer

    fields = Offer.model_fields
    for name, field in fields.items():
        assert name not in HANDLE_FIELDS, name
        annotation = str(field.annotation)
        for forbidden in ("Handle", "Broker", "Session", "CapabilityToken", "SkillRequest"):
            assert forbidden not in annotation, f"Offer.{name}: {annotation}"

    # The paired positive: it does hold the skill's *name* and the tier that skill carries, which
    # is what makes it describable without being actable.
    assert "skill" in fields
    assert "tier" in fields
    assert "suggestion" in fields
    # And nothing on it can be called.
    offer_attributes = {
        name for name in dir(Offer) if not name.startswith("_")
    }
    for forbidden in ("execute", "act", "run", "submit"):
        assert forbidden not in offer_attributes, forbidden


def test_no_new_entry_point_to_the_gateway() -> None:
    """The gateway's public surface is what Stage 3 settled, by value."""
    from core.do.gateway import DoGateway

    public = {name for name in dir(DoGateway) if not name.startswith("_")}
    assert public == GATEWAY_SURFACE, sorted(public ^ GATEWAY_SURFACE)
    # The paired positive over the same set, so a `dir()` that returned nothing cannot pass: the
    # two members this stage actually uses are in it.
    assert "execute" in public
    assert "request_confirmation" in public


# --- 2. The boundary -----------------------------------------------------------------------


def test_proactive_is_absent_from_the_industrial_artefact(artefact: Path) -> None:
    """The boundary is the file not being copied, checked on what the build actually produced."""
    assert not (artefact / "core" / "proactive").exists()

    graph = scan_import_graph(artefact)
    assert graph, "the artefact's import graph is empty, so nothing below was checked"
    assert violations(INDUSTRIAL, graph) == ()
    for module in graph:
        assert not module.startswith("core.proactive"), module

    # No shipped module *runs* an import of the excluded package: `proactive_runtime.py` and
    # `routes/proactive.py` ship in every edition, because `routes/__init__.py` imports every
    # route module, so they name `core.proactive` inside the functions that need it.
    at_import_time = {
        (site.module, site.imported)
        for sites in graph.values()
        for site in sites
        if site.at_import_time and site.imported.startswith("core.proactive")
    }
    assert at_import_time == set(), sorted(at_import_time)
    deferred = {
        site.module
        for sites in graph.values()
        for site in sites
        if not site.at_import_time and site.imported.startswith("core.proactive")
    }
    assert "apps.spatial_server.proactive_runtime" in deferred, sorted(deferred)

    # The paired positives over the same artefact: verification ships whole, the source tree does
    # hold the package the artefact does not, and the edge modules that read it ship — so every
    # absence above is a boundary rather than an empty build.
    assert (artefact / "core" / "verify").is_dir()
    assert len([module for module in graph if module.startswith("core.verify")]) > 10
    assert (PROACTIVE / "accept.py").is_file()
    assert (artefact / "apps" / "spatial_server" / "proactive_runtime.py").is_file()
    assert (artefact / "apps" / "spatial_server" / "routes" / "proactive.py").is_file()

    # And this stage's tests were pruned, all nine, because each names the excluded package. Nine
    # rather than the seven the stage shipped: the two spoken-answer files came later, with the
    # caller `core.proactive.accept` had been waiting for.
    assert len(STAGE12_PRUNED) == 9, sorted(STAGE12_PRUNED)
    for name in STAGE12_PRUNED:
        assert not (artefact / name).exists(), name
    # The paired positive: a test that names nothing excluded is still there.
    assert (artefact / "tests" / "test_server.py").is_file()


def test_core_proactive_imports_no_edge() -> None:
    """By module prefix, so a module doing the same thing under another name is caught too."""
    files = list(python_files(PROACTIVE))
    assert len(files) >= 6, sorted(path.name for path in files)
    for path in files:
        for module in modules_imported(path):
            for prefix in FORBIDDEN_PREFIXES:
                assert module != prefix and not module.startswith(f"{prefix}."), (
                    path.name,
                    module,
                )

    # The paired positive over the same walk: the package does import the vocabulary it is built
    # on, so the walk found imports to reject rather than none at all.
    all_imports = {module for path in files for module in modules_imported(path)}
    assert "core.do.untrusted" in all_imports
    assert "core.surface.scene" in all_imports
    assert "core.listen.notice" in all_imports


def test_verification_is_untouched() -> None:
    """A suggestion has no route to a verdict, and no word in this package is an outcome."""
    verify_files = list(python_files(VERIFY))
    assert len(verify_files) > 10, "the verify package was not read"
    for path in verify_files:
        for module in modules_imported(path):
            assert not module.startswith("core.proactive"), (path.name, module)
    used = names_used(VERIFY)
    for symbol in ("Suggestion", "Offer", "InterruptionBudget", "SuggestionBasis"):
        assert symbol not in used, symbol
    # Paired positive over the same walk: verification still names the things it judges.
    assert "Outcome" in used
    assert "RectMM" in used

    literals: set[str] = set()
    identifiers: set[str] = set()
    for path in python_files(PROACTIVE):
        # Docstrings are read past deliberately: this package explains in prose why a suggestion
        # can never reach a verdict, and a grep would call that explanation a violation.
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
    # Paired positives over the same two sets, so the absences are about the words.
    assert "Suggestion" in identifiers
    assert "SuggestionBasis" in identifiers
    assert len(literals) > 40, len(literals)


def test_stage0_budgets_still_has_seven_rows() -> None:
    """By count and by value. A desk that talks does not get a slower desk to talk on."""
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
    for absent in ("proactive", "proactive_notice", "suggestion", "interruption"):
        assert absent not in names, absent
