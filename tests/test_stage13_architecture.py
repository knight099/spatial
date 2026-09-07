"""The 13 -> 14 gate, asserted by reading the source with `ast`.

Every negative assertion is paired with a positive over the same walk: a typo in a
path makes an empty file list, and an empty list satisfies every `== []`.

The eight claims:

1. No `PointerSink` method is invoked outside `core/computer/pointer.py` — the one
   gated wrapper — walked over the whole of `core/` and `providers/`.
2. The three coordinate skills (`computer.move`, `computer.click`, `computer.drag`)
   all require a `screen_version` argument, and `computer.revoke` does not: a
   revocation must never wait on a screen having been described.
3. `core/verify/`'s vocabulary is absent from `core/computer/`. `"Outcome."` itself
   is *permitted* — this package defines `ActionOutcome`, and forbidding the
   substring would forbid the enum that exists to keep the two vocabularies apart.
   What is forbidden is `"PASS"` / `"FAIL"` / `"UNCERTAIN"`, `Outcome.PASS` and its
   siblings, `Verdict`, and any import of `core.verify` at any scope.
4. There is still exactly one `UntrustedText` construction site in the package, in
   `models.py`. Stage 10's claim, re-asserted after six new modules.
5. `revoke.py` has no method that re-enables. A restart is the only way back, so
   `arm`, `enable`, `reset`, `resume` and their synonyms are absent from the public
   surface and nothing but the initialiser assigns the flag `False`.
6. Nothing in `core/computer/` sleeps or reads a clock. Every moment arrives as a
   parameter, which is what makes the whole package replayable.
7. `STAGE0_BUDGETS` still has seven rows with its seven values. A slow mouse does
   not make a slower desk acceptable.
8. The industrial **artefact** contains neither `core/computer` nor
   `providers/pointer` — proven by running the build and walking what it copied, on
   the Stage 10 precedent that scanning the source tree would be satisfied by a
   build that copied the wrong files.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from core.computer import pointer
from core.do.registry import SkillRegistry
from core.editions.manifest import INDUSTRIAL, Edition, scan_import_graph, violations
from core.telemetry import STAGE0_BUDGETS
from scripts.build_edition import build

REPO = Path(__file__).resolve().parent.parent
COMPUTER = REPO / "core" / "computer"
POINTER_PROVIDERS = REPO / "providers" / "pointer"
GATED = "core/computer/pointer.py"
#: Stage 7's own gated host wrapper. It drives a `HostInputSink`, whose methods
#: `PointerSink` inherits, so its three call sites are named rather than filtered out.
GATED_HOST = "core/input/host.py"

#: The three skills that carry a coordinate. Each one aims at a pixel somebody read
#: off an observation, so each one must say *which* observation.
COORDINATE_SKILLS = ("computer.move", "computer.click", "computer.drag")

#: What `core/verify/` calls an answer. None of these words may appear here: the
#: Stage 11 gate is that no screen-derived thing reaches a verdict, and a
#: same-shaped enum in this package is how that erodes.
VERDICT_LITERALS = ("PASS", "FAIL", "UNCERTAIN")
VERDICT_NAMES = ("Verdict", "UncertainReason", "ObservationResult", "MachineDecider")

#: Every way back from a revocation, spelled the ten ways somebody might spell it.
RE_ENABLING = (
    "arm",
    "enable",
    "reset",
    "clear",
    "grant",
    "release",
    "resume",
    "disengage",
    "allow",
    "undo",
)

#: Modules whose whole purpose is telling the time. None may be imported here.
CLOCK_MODULES = frozenset({"time", "asyncio", "datetime"})
#: And the names they are reached through, in case one arrives under an alias.
CLOCK_NAMES = frozenset({"monotonic", "perf_counter", "sleep", "time_ns", "utcnow"})

#: Where `UntrustedText` is constructed inside `core/computer/`, by file and by the
#: source text of the construction. One factory, one call: `screen_text`.
UNTRUSTED_SITES = {
    "models.py": "UntrustedText(value=value, source=UntrustedSource.host_screen)",
}


def python_files(root: Path) -> Iterator[Path]:
    yield from sorted(root.rglob("*.py"))


def protocol_methods(path: Path, class_name: str) -> set[str]:
    """The public method names of one Protocol, read off its class body."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                and not item.name.startswith("_")
            }
    raise AssertionError(f"{class_name} is not defined in {path}")


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by this module. Built, not assumed."""
    out = tmp_path_factory.mktemp("stage13arch") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="13-arch")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


@pytest.fixture(scope="module")
def registry() -> SkillRegistry:
    """The five pointer skills, through the real `register`."""
    built = SkillRegistry()
    pointer.register(built)
    return built


# --- 1. One place drives the mouse ---------------------------------------------------------


def test_no_pointer_sink_method_is_called_outside_the_gated_wrapper() -> None:
    """A sink call anywhere else is a mouse moving with no capability, no confirmation and
    no audit line — the whole of Stage 13 routed around."""
    methods = protocol_methods(COMPUTER / "pointer.py", "PointerSink") | protocol_methods(
        REPO / "core" / "input" / "host.py", "HostInputSink"
    )
    # The derived set, bounded both ways: an empty one would make every absence below vacuous,
    # and a huge one would mean the walk stopped describing a sink.
    assert 4 <= len(methods) <= 10, sorted(methods)
    assert {"move", "click", "drag", "revoke"} <= methods, sorted(methods)

    files = 0
    call_sites: dict[str, list[str]] = {}
    for root in (REPO / "core", REPO / "providers"):
        assert root.is_dir(), root
        for path in python_files(root):
            files += 1
            relative = str(path.relative_to(REPO))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr not in methods:
                    continue
                receiver = ast.unparse(node.func.value)
                # A *sink* call, not any method that happens to share a name: a shell window
                # `move` and a browser element `click` are not this port.
                if receiver != "sink" and not receiver.endswith("_sink"):
                    continue
                call_sites.setdefault(relative, []).append(f"{receiver}.{node.func.attr}")

    # The paired positive: the walk really read the whole of both trees. Bounded above too, so a
    # walk that started collecting `.pyc` or a vendored tree fails rather than passes.
    assert 250 < files < 500, files
    # Exactly two wrappers touch a sink, and each is the gate for its own port.
    assert set(call_sites) == {GATED, GATED_HOST}, sorted(call_sites)
    # And each really does drive: five actions from the pointer wrapper, three from Stage 7's.
    assert len(call_sites[GATED]) == 5, call_sites[GATED]
    assert len(call_sites[GATED_HOST]) == 3, call_sites[GATED_HOST]
    assert {"self._sink.move", "self._sink.click", "self._sink.drag"} <= set(call_sites[GATED])


# --- 2. A coordinate names the observation it was read from --------------------------------


def test_the_three_coordinate_skills_all_require_a_screen_version(
    registry: SkillRegistry,
) -> None:
    """A pixel with no observation behind it is a click on whatever is there now."""
    schemas = {spec.name: spec.argument_schema for spec in registry.specs()}
    # The paired positive first: the registry really holds the five skills, so the absences
    # below are about the schemas rather than an empty registry.
    assert len(schemas) == 5, sorted(schemas)
    assert set(COORDINATE_SKILLS) <= set(schemas), sorted(schemas)
    assert pointer.REVOKE_SKILL in schemas

    for name in COORDINATE_SKILLS:
        assert "screen_version" in schemas[name], (name, sorted(schemas[name]))
        assert schemas[name]["screen_version"] is int, (name, schemas[name]["screen_version"])
        # And each really does carry a coordinate, so the requirement above is about the three
        # skills that aim and not about three arbitrary names.
        assert any(key.endswith("x_px") for key in schemas[name]), (name, sorted(schemas[name]))

    # Withdrawing authority takes no arguments at all: a revocation that quoted an observation
    # would be refusable on a station whose screen had moved, which is the one call that must
    # never be refused.
    assert schemas[pointer.REVOKE_SKILL] == {}, schemas[pointer.REVOKE_SKILL]


# --- 3. Verification's vocabulary is not in this package -----------------------------------


def test_the_verify_vocabulary_is_absent_from_the_computer_package() -> None:
    """`ActionOutcome` exists so that `worked` / `failed` / `unobserved` never becomes
    `PASS` / `FAIL` / `UNCERTAIN`. `"Outcome."` is permitted; verification's words are not."""
    files = 0
    literals: set[str] = set()
    identifiers: set[str] = set()
    attribute_paths: set[str] = set()
    imported: set[str] = set()
    for path in python_files(COMPUTER):
        files += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Docstrings are read past deliberately: `outcome.py` explains in prose why those three
        # words are not used here, and a grep would call that explanation a violation.
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.add(node.value)
            elif isinstance(node, ast.Name):
                identifiers.add(node.id)
            elif isinstance(node, ast.Attribute):
                identifiers.add(node.attr)
                attribute_paths.add(ast.unparse(node))
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)

    # The paired positive over the same four sets: the walk collected this package's own words,
    # so every absence below is about the word and not about an empty read.
    assert 10 <= files <= 20, files
    assert "unobserved" in literals, sorted(literals)[:20]
    assert "ActionOutcome" in identifiers
    assert "ActionOutcome.worked" in attribute_paths
    assert "core.computer.models" in imported

    for word in VERDICT_LITERALS:
        assert word not in literals, word
        assert f"Outcome.{word}" not in attribute_paths, word
    for symbol in VERDICT_NAMES:
        assert symbol not in identifiers, symbol
        assert symbol not in literals, symbol
    # And no import of the package that decides whether a unit may ship, at any scope.
    for module in imported:
        assert not module.startswith("core.verify"), module


# --- 4. One place a screen's own words become untrusted ------------------------------------


def test_there_is_still_exactly_one_untrusted_text_construction_site() -> None:
    """Stage 10's claim, re-asserted after six new modules: a second constructor is where a
    source label gets to be wrong."""
    files = 0
    constructions: dict[str, list[str]] = {}
    callers: set[str] = set()
    for path in python_files(COMPUTER):
        files += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "UntrustedText":
                    constructions.setdefault(path.name, []).append(ast.unparse(node))
                elif node.func.id == "screen_text":
                    callers.add(path.name)
    assert 10 <= files <= 20, files
    assert {name: texts[0] for name, texts in constructions.items()} == UNTRUSTED_SITES
    assert sum(len(texts) for texts in constructions.values()) == 1

    # The paired positive: `screen_text` is what the rest of the package calls, in more than one
    # module, so the single site above is a funnel rather than a package that never reads a string.
    assert {"screen.py", "tree.py"} <= callers, sorted(callers)


# --- 5. There is no way back from a revocation ---------------------------------------------


def test_the_emergency_stop_has_no_method_that_re_enables() -> None:
    """A restart is the only way back, because a restart is an act somebody at the bench
    performs. An `arm()` is one a model could request."""
    source = (COMPUTER / "revoke.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    public = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and not node.name.startswith("_")
    }
    # The paired positive: the walk found this module's real public surface, so the ten
    # absences below are about the names and not about an unparsed file.
    assert {"engage", "permits"} <= public, sorted(public)
    assert 2 <= len(public) <= 8, sorted(public)
    for forbidden in RE_ENABLING:
        assert forbidden not in public, forbidden

    # And nothing assigns the engaged flag back to `False` anywhere in the module. Exactly one
    # such assignment exists: the initialiser.
    false_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    ]
    assert len(false_assignments) == 1, [ast.unparse(node) for node in false_assignments]
    assert ast.unparse(false_assignments[0]) == "self._engaged = False"


# --- 6. Every moment arrives as a parameter ------------------------------------------------


def test_nothing_in_the_computer_package_sleeps_or_reads_a_clock() -> None:
    """A package that reads a clock is a package that cannot be replayed, and a `sleep` inside
    a gate is a desk that stops answering while somebody's mouse is held."""
    files = 0
    at_s_parameters = 0
    for path in python_files(COMPUTER):
        files += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in CLOCK_MODULES, (path.name, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in CLOCK_MODULES, (path.name, node.module)
            elif isinstance(node, ast.Name):
                assert node.id not in CLOCK_NAMES, (path.name, node.id)
            elif isinstance(node, ast.Attribute):
                assert node.attr not in CLOCK_NAMES, (path.name, node.attr)
            elif isinstance(node, ast.arg) and node.arg in ("now_s", "at_s"):
                at_s_parameters += 1

    # The paired positive over the same walk: time really is threaded through this package, as a
    # parameter, in a lot of places. Zero would mean the walk read nothing; the upper bound is
    # what makes this a measurement rather than a floor.
    assert 10 <= files <= 20, files
    assert 13 <= at_s_parameters <= 40, at_s_parameters


# --- 7. No new budget ----------------------------------------------------------------------


def test_the_stage0_budgets_are_still_seven() -> None:
    """A slow mouse does not make a slower desk acceptable."""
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
    for absent in ("pointer_move", "pointer_actuate", "computer_pointer", "action_lock"):
        assert absent not in names, absent


# --- 8. Neither package is in the industrial artefact --------------------------------------


def test_neither_the_computer_package_nor_the_pointer_adapter_is_in_the_artefact(
    artefact: Path,
) -> None:
    """The boundary is the file not being copied, checked on what the build actually produced."""
    for absent in (
        artefact / "core" / "computer",
        artefact / "providers" / "pointer",
        artefact / "providers" / "accessibility",
    ):
        assert not absent.exists(), absent

    graph = scan_import_graph(artefact)
    assert graph, "the artefact's import graph is empty, so nothing below was checked"
    assert violations(INDUSTRIAL, graph) == ()
    for module in graph:
        assert not module.startswith("core.computer"), module
        assert not module.startswith("providers.pointer"), module

    # Nor by another name: no shipped module *runs* an import of either package.
    at_import_time = {
        (site.module, site.imported)
        for sites in graph.values()
        for site in sites
        if site.at_import_time
        and (
            site.imported.startswith("core.computer")
            or site.imported.startswith("providers.pointer")
        )
    }
    assert at_import_time == set(), sorted(at_import_time)

    # The paired positives over the same artefact and the same graph. `pointer_runtime.py` ships
    # in every edition — it is under `apps/` — and names both excluded packages inside the
    # functions that need them, which is the fail-closed seam the build lists rather than a hole.
    runtime = artefact / "apps" / "spatial_server" / "pointer_runtime.py"
    assert runtime.is_file()
    deferred = {
        site.imported
        for site in graph["apps.spatial_server.pointer_runtime"]
        if not site.at_import_time
    }
    assert "core.computer.pointer" in deferred, sorted(deferred)
    assert "providers.pointer.base" in deferred, sorted(deferred)
    # And the source tree really does hold what the artefact does not, so every absence above is
    # a boundary rather than an unwritten package or an empty build.
    assert (COMPUTER / "pointer.py").is_file()
    assert (POINTER_PROVIDERS / "macos.py").is_file()
    assert len(list(python_files(POINTER_PROVIDERS))) == 3
    verify = artefact / "core" / "verify"
    assert verify.is_dir()
    assert len(list(verify.glob("*.py"))) > 10
