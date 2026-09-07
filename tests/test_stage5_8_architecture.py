"""Stage 5.8 Task 6: the no-LLM-`PASS` gate, extended to cover the vision advisors.

Stage 5.5 asserted one sentence by reading the source: **no code path may produce a `PASS`
from a language-model output.** Stage 5.8 is the stage that puts a language model in front of
the desk's camera, so the sentence has to be re-asserted over the new code rather than assumed
to have survived it. A model that can name a verdict word in a prompt, or a verifier that can
reach `SceneUnderstanding`, would each make it untrue in a way no reviewer reliably notices.

Seven assertions, each naming the rule it protects:

- `core/verify/` imports nothing from `core/world/understanding.py`, and neither
  `SceneUnderstanding` nor `PerceivedThing` appears anywhere under it.
- Nothing named `Outcome`, `Verdict` or `may_advance` is *reachable* from the advisor code —
  walked over the whole first-party import graph, not just the four new files, because the
  import that would break the gate is more likely to be two modules away than in plain sight.
- Every `PerceivedThing` in the tree is constructed with an `UntrustedText` label, enumerated
  by file and source text the way Stage 5.5 enumerates its `Outcome` comparisons.
- `ai/` imports no scene, store, hub or projector: a model application still cannot draw.
- `providers/vision/understanding*.py` construct no adapter at module scope, so importing one
  never downloads a model or opens a socket.
- The seven Stage 0 latency limits are unmoved — a slow advisor is not an excuse.
- The strings `"PASS"`, `"FAIL"` and `"UNCERTAIN"` are absent from `providers/vision/` and
  `core/world/understanding.py` as well as `ai/` and `core/listen/`.

Every negative is paired with a positive over the *same* walk. Two of those pairings exist
because the naive form of the assertion is vacuous: a mistyped directory reads as "nothing
forbidden here", and an import graph that resolved nothing reads as "nothing reachable".

One thing this file deliberately does *not* do: search source text for `Outcome` or `PASS` as
a substring. `core/world/understanding.py`'s own docstring explains why a model may never write
an `Outcome`, and `core/listen/` has a `_GATEWAY_FAILURES` tuple — a text search reads a
docstring and an identifier as code and fails on both. The names come from `ast`, and the
verdict words are matched against whole string constants.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.telemetry import STAGE0_BUDGETS

REPO = Path(__file__).resolve().parent.parent
AI = REPO / "ai"
LISTEN = REPO / "core" / "listen"
VERIFY = REPO / "core" / "verify"
VISION = REPO / "providers" / "vision"
UNDERSTANDING = REPO / "core" / "world" / "understanding.py"

#: The advisor code the gate is about: the model and the four adapters over it.
ADVISOR_ROOTS = (
    "core.world.understanding",
    "providers.vision.understanding",
    "providers.vision.understanding_yolo",
    "providers.vision.understanding_remote",
    "providers.vision.understanding_gemini",
)

#: A verdict is these three names. `may_advance` is included because it is the one method in
#: `core/verify/` that answers "may this step be left behind" — reaching it from a model's
#: answer would let a guess move a procedure on, which is the same harm by another route.
VERDICT_NAMES = ("Outcome", "Verdict", "may_advance")

#: Every `PerceivedThing` construction in production, with the source text of its `label`.
#: One site: `things_from_pixel_boxes` is the single px→mm boundary, so it is also the single
#: place a model's word becomes a thing. A second site is a visible diff here.
PERCEIVED_THING_SITES = {
    (
        "providers/vision/understanding.py",
        "label=UntrustedText(value=detection.label, source=UntrustedSource.vision_model)",
    ),
}

#: What a model application may not import. Drawing on the desk is a `surface.*` skill through
#: `DoGateway`; Task 4 deleted the one tool that reached the scene directly.
FORBIDDEN_AI_IMPORTS = (
    "core.surface",
    "apps.spatial_server",
    "devices",
    "transport",
)

VERDICT_WORDS = {"PASS", "FAIL", "UNCERTAIN"}


def modules(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)


def parsed(directory: Path, minimum: int) -> list[tuple[Path, ast.Module]]:
    found = modules(directory)
    # A mistyped directory would otherwise make every walk below vacuously true.
    assert len(found) >= minimum, found
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in found]


def relative(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def imported_modules(tree: ast.Module) -> set[str]:
    """Every imported module path, at any scope, so a function-scope import cannot hide."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.add(node.module)
    return names


def path_for(module: str) -> Path | None:
    """The file a first-party dotted module name lives in, or `None` if it is a dependency."""
    base = REPO.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def ast_names(tree: ast.Module) -> set[str]:
    """Every identifier the module mentions: names, attributes, imports and definitions.

    Deliberately not the source text. A docstring that explains why a model may never write an
    `Outcome` is not a reference to one, and this repository's own advisor docstring says
    exactly that — a text search would fail on the sentence that states the rule.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def reachable(roots: tuple[str, ...]) -> dict[str, ast.Module]:
    """Every first-party module reachable from `roots` by following imports, transitively."""
    graph: dict[str, ast.Module] = {}
    pending = list(roots)
    while pending:
        module = pending.pop()
        if module in graph:
            continue
        path = path_for(module)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        graph[module] = tree
        pending.extend(imported_modules(tree))
    return graph


def string_constants(tree: ast.Module) -> list[str]:
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_verify_cannot_reach_what_a_model_perceived() -> None:
    """The Stage 5.5 → 6A gate, extended: a verifier may not read a model's guess at all."""
    walked = parsed(VERIFY, 14)
    every_module: set[str] = set()
    every_name: set[str] = set()
    for path, tree in walked:
        imported = imported_modules(tree)
        every_module |= imported
        assert "core.world.understanding" not in imported, relative(path)
        names = ast_names(tree)
        every_name |= names
        for forbidden in ("SceneUnderstanding", "PerceivedThing"):
            assert forbidden not in names, f"{relative(path)} names {forbidden}"

    # The positive half, over the same two walks: the imports really were read (a verifier
    # does normalize a frame — it just does it through Desk Sense, which measures), and the
    # names really were read (`Outcome` is the package's own vocabulary).
    assert "core.desk_sense.normalize" in every_module
    assert "core.world.timeline" in every_module
    assert "Outcome" in every_name
    assert "reliable_coverage" in every_name


def test_no_verdict_is_reachable_from_the_advisor_code() -> None:
    """Walked over the import graph, because the dangerous import is never in plain sight."""
    graph = reachable(ADVISOR_ROOTS)
    # The positive half first: the graph really resolved, transitively. Every root is in it,
    # and so is a module none of them imports directly — `core.do.untrusted` arrives through
    # two hops, so a walk that stopped at the roots could not satisfy this.
    assert len(graph) > 15, sorted(graph)
    assert set(ADVISOR_ROOTS) <= set(graph)
    assert "core.do.untrusted" in graph
    assert "core.geometry.homography" in graph
    assert "core.verify.models" not in graph

    for module, tree in sorted(graph.items()):
        names = ast_names(tree)
        for forbidden in VERDICT_NAMES:
            assert forbidden not in names, f"{module} names {forbidden}"
        # And the same walk proves it read something: every module in the graph mentions
        # at least one identifier, so an empty name set cannot pass the loop above.
        assert names, module


def test_every_perceived_thing_is_labelled_with_untrusted_text() -> None:
    """A model's word enters the world as `UntrustedText` or it does not enter at all."""
    found: set[tuple[str, str]] = set()
    constructions = 0
    for directory in (REPO / "core", REPO / "providers", REPO / "apps", AI):
        for path, tree in parsed(directory, 8):
            source = path.read_text(encoding="utf-8")
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not isinstance(node.func, ast.Name) or node.func.id != "PerceivedThing":
                    continue
                constructions += 1
                labels = [word for word in node.keywords if word.arg == "label"]
                assert len(labels) == 1, relative(path)
                value = labels[0].value
                assert isinstance(value, ast.Call), relative(path)
                assert isinstance(value.func, ast.Name), relative(path)
                assert value.func.id == "UntrustedText", relative(path)
                found.add((relative(path), ast.get_source_segment(source, labels[0]) or ""))

    # Exact, both ways: a new construction site is a visible diff, and a walk that found
    # none — the value a mistyped matcher produces — fails on the count.
    assert constructions == 1, found
    assert found == PERCEIVED_THING_SITES, found


def test_the_ai_package_still_cannot_draw_on_the_desk() -> None:
    """Task 4 deleted `SpatialToolRegistry.project`; nothing in `ai/` may reach a scene again."""
    every_module: set[str] = set()
    for path, tree in parsed(AI, 8):
        imported = imported_modules(tree)
        every_module |= imported
        for name in imported:
            for forbidden in FORBIDDEN_AI_IMPORTS:
                assert not (name == forbidden or name.startswith(f"{forbidden}.")), (
                    f"{relative(path)} imports {name}"
                )

    # The positive half over the same walk: `ai/` does import the world it reads from, and
    # the events it emits, so the import lists really were populated.
    assert "core.world.world" in every_module
    assert "core.events.models" in every_module
    assert "ai.tools.base" in every_module


def test_the_advisor_adapters_construct_nothing_at_import_time() -> None:
    """Importing an adapter must not download weights, open a socket or need an extra."""
    adapters = sorted(path for path in modules(VISION) if path.name.startswith("understanding"))
    assert len(adapters) == 4, adapters
    assigned: set[str] = set()
    for path in adapters:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                assigned.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            # Module scope only: a call inside a function or a method is exactly the lazy
            # construction this asserts the adapters use instead.
            for inner in ast.walk(node) if isinstance(node, ast.Assign | ast.Expr) else ():
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                    assert inner.func.id in ("frozenset", "tuple", "dict", "float", "int"), (
                        f"{relative(path)} constructs {inner.func.id} at module scope"
                    )
        # Paired positive per file: the model libraries are imported inside a function, so a
        # module-scope import list that named one would be caught here rather than at scope.
        module_level_imports = {
            alias.name.split(".")[0]
            for node in tree.body
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        }
        for heavy in ("ultralytics", "google", "httpx", "requests"):
            assert heavy not in module_level_imports, f"{relative(path)} imports {heavy}"
    # And the walk really inspected module-scope statements: what the adapters do bind up
    # there is data — the fixed question Gemini is asked, and the keys its payload has.
    assert {"PROMPT", "PAYLOAD_KEYS", "MAX_THINGS"} <= assigned, sorted(assigned)


def test_the_advisor_did_not_move_a_stage_0_budget() -> None:
    """A model that takes 400 ms does not make a slower desk acceptable."""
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
    # And the advisor's own bound is deliberately not one of them: a budget is a promise the
    # desk keeps, and how long a vendor takes to answer is not something the desk can promise.
    assert "vision_advisor" not in limits
    assert "understanding" not in limits


def test_no_verdict_word_appears_where_a_model_can_read_it() -> None:
    """Stage 5.5's assertion, extended to the two packages Stage 5.8 added code to."""
    constants: list[str] = []
    for directory, minimum in ((AI, 8), (LISTEN, 12), (VISION, 6)):
        for path, tree in parsed(directory, minimum):
            for value in string_constants(tree):
                constants.append(value)
                assert value not in VERDICT_WORDS, f"{relative(path)} names {value!r}"

    understanding = ast.parse(UNDERSTANDING.read_text(encoding="utf-8"))
    model_constants = string_constants(understanding)
    for value in model_constants:
        assert value not in VERDICT_WORDS, f"understanding.py names {value!r}"

    # The positive half: the walks really read string constants — thousands across the three
    # packages, including prompt text — and the verdict words do exist, in the one package
    # that owns them.
    assert len(constants) > 300, len(constants)
    assert any("wake" in value for value in constants)
    assert len(model_constants) > 5, model_constants
    owner = string_constants(ast.parse((VERIFY / "models.py").read_text(encoding="utf-8")))
    assert VERDICT_WORDS <= set(owner), owner
