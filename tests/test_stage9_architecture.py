"""Stage 9 Task 7 — the 9 → 10 gate, read off the source with `ast`.

The claim this file has to make falsifiable is a negative one: **the agent has no authority of
its own.** A negative is exactly what a mistyped directory, a renamed package or a parse that
silently found nothing satisfies perfectly, so every assertion below is paired with a positive
over the *same* walk — if the walk stopped working, the positive fails first.

`ast`, never grep: a docstring naming `Verdict` is prose, and this package's docstrings name
almost every forbidden thing in order to say why it is forbidden.

Two deviations from the plan, both because the tree is already better than the plan assumed:

- The plan expected to enumerate "every construction of a `SkillRequest` under `core/agent/`".
  There are **none**: a request is built by `core.listen.agent.BoundedAgent` from a model's tool
  call and arrives at the loop already made. So the assertion is that the set is empty, paired
  with the positive that `SkillRequest` is imported as a *type* in two modules and that the one
  outward-acting call in the package is `self._gateway.execute`.
- The plan expected one site where `core/agent/` imports `core.verify.models`' read-only view.
  There is none, and there should not be: a verdict reaches this package as the `str | None` the
  service itself produced, through the `VerdictSource` Protocol, precisely so that no `Outcome`
  can be named here. The paired positive names that Protocol in both modules that declare it.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.editions.manifest import MANIFESTS
from core.telemetry import STAGE0_BUDGETS

REPO = Path(__file__).resolve().parent.parent
AGENT = REPO / "core" / "agent"

#: Every module of the package, parsed once. Eight files; a ninth has to be added here, which is
#: the point — a new module cannot join `core/agent/` without meeting this gate.
MODULES: dict[str, ast.Module] = {
    path.name: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for path in sorted(AGENT.glob("*.py"))
}

EXPECTED_MODULES = {
    "__init__.py",
    "context.py",
    "loop.py",
    "memory.py",
    "postconditions.py",
    "router.py",
    "skills.py",
    "triggers.py",
}


def imported_modules(tree: ast.Module) -> set[str]:
    """Every module named by an `import` or a `from ... import`, at *any* scope.

    `ast.walk` deliberately: a deferred import inside the one branch that needs it is still an
    import, and "we only checked the top of the file" is how a fail-closed seam becomes a hole.
    """
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def called_names(tree: ast.Module) -> set[str]:
    """The name or final attribute of every call — `Verdict(...)` and `x.seal(...)` alike."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def annotations_and_names(tree: ast.Module) -> set[str]:
    """Every identifier used as a value or an annotation — a docstring is not one of them."""
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }


def string_constants(tree: ast.Module) -> set[str]:
    """String literals, minus every docstring — the prose here names what it forbids."""
    docstrings = {
        # `clean=False`: the cleaned form re-indents, so it would no longer equal the constant
        # it came from and every docstring would survive the subtraction below.
        ast.get_docstring(node, clean=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    }
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    } - {text for text in docstrings if text is not None}


def test_the_package_is_the_eight_modules_this_file_walks() -> None:
    """If a module were added or renamed, every negative below would pass by not looking."""
    assert set(MODULES) == EXPECTED_MODULES
    # And the parses are real: every module but the re-export surface holds at least one class
    # or function definition, and that one holds an `__all__` naming what it re-exports.
    for name, tree in MODULES.items():
        defined = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        if name == "__init__.py":
            exported = [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in node.targets
                )
            ]
            assert len(exported) == 1 and defined == []
            continue
        assert defined, name


def test_the_agent_has_no_hands_of_its_own() -> None:
    """No scene, no store, no hub, no projector, no server — at any scope."""
    forbidden = (
        "core.surface",
        "apps",
        "apps.spatial_server",
        "devices",
        "transport",
        "providers",
        "ai",
    )
    for name, tree in MODULES.items():
        for module in imported_modules(tree):
            root = module.split(".")[0]
            assert not any(
                module == item or module.startswith(f"{item}.") for item in forbidden
            ), (name, module)
            assert root not in {"apps", "devices", "transport", "providers", "ai"}, (name, module)

    # Paired positive over the same walk: the package *does* import the gateway and the registry,
    # which is how it acts — so an import walk that found nothing could not satisfy the above.
    assert "core.do.gateway" in imported_modules(MODULES["loop.py"])
    assert "core.do.registry" in imported_modules(MODULES["loop.py"])
    assert "core.do.registry" in imported_modules(MODULES["skills.py"])


def test_every_action_is_a_skill_request_somebody_else_built() -> None:
    """Nothing here constructs one, and the one outward call is the gateway's `execute`."""
    constructions = [
        (name, ast.unparse(node))
        for name, tree in MODULES.items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SkillRequest"
    ]
    assert constructions == []

    # Paired positive: it is imported as a type in exactly the two modules that handle one, so
    # the walk above was looking at source that really does mention `SkillRequest`.
    typed = {
        name
        for name, tree in MODULES.items()
        if "SkillRequest"
        in {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
    }
    assert typed == {"loop.py", "skills.py"}

    # And every call made on the gateway, by name. `execute` is the only one that acts; the
    # other two are reads, and a fourth would have to be added here on purpose.
    gateway_calls = {
        node.func.attr
        for node in ast.walk(MODULES["loop.py"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_gateway"
    }
    assert gateway_calls == {"execute", "describe"}


def test_every_post_condition_is_a_deterministic_read() -> None:
    """No model can reach the check that decides whether a turn's claim held."""
    tree = MODULES["postconditions.py"]
    imports = imported_modules(tree)
    # Exactly six, pinned: its own package's memory vocabulary, the timeline it reads, and
    # three standard-library modules. A seventh has to be added here deliberately.
    assert imports == {
        "__future__",
        "collections.abc",
        "core.agent.memory",
        "core.world.timeline",
        "pydantic",
        "typing",
    }
    used = annotations_and_names(tree) | called_names(tree)
    for forbidden in ("LanguageModel", "BoundedAgent", "ModelRouter", "AgentLoop", "generate"):
        assert forbidden not in used, forbidden

    # Paired positive: what it *does* read is a timeline window and a verdict the service
    # produced, and `holds` is what every condition answers with.
    assert "since" in used
    assert "holds" in {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "VerdictSource" in {
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }


def test_nothing_here_can_mint_a_fact() -> None:
    """No verdict, no outcome, no token, no seal, and no write to the timeline it reads."""
    for name, tree in MODULES.items():
        calls = called_names(tree)
        for forbidden in ("Verdict", "Outcome", "CapabilityToken", "seal", "verify_seal", "mint"):
            assert forbidden not in calls, (name, forbidden)
        # `Timeline.append` by structure rather than by name: no call to `append` on anything
        # whose receiver mentions a timeline or an events store.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
            ):
                receiver = ast.unparse(node.func.value)
                assert "timeline" not in receiver.lower(), (name, receiver)
                assert "events" not in receiver.lower(), (name, receiver)
        assert not any(module.startswith("core.verify") for module in imported_modules(tree)), name

    # Paired positive: a verdict does reach the package — as the `str | None` the service itself
    # produced, through a Protocol declared in both modules that need one. That is the shape
    # that makes "no `Outcome` here" possible rather than merely asserted.
    for module in ("context.py", "postconditions.py"):
        classes = {
            node.name for node in ast.walk(MODULES[module]) if isinstance(node, ast.ClassDef)
        }
        assert "VerdictSource" in classes, module
    # The append walk above was live: the package *does* append, to its own local lists.
    appends = [
        ast.unparse(node.func.value)
        for node in ast.walk(MODULES["loop.py"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
    ]
    assert appends, "the walk found no appends at all, so its receiver check proved nothing"


def test_untrusted_text_leaves_only_through_for_prompt() -> None:
    """`as_display_text()` is absent, and every `.value` read is one of this package's enums."""
    #: The receivers a `.value` read is allowed to have, pinned by their final name. All three
    #: are `StrEnum`s declared in `router.py` — a model task, a port and a cost class. An
    #: `UntrustedText` is never one of them, which is the whole rule.
    allowed = {"port", "task", "cost"}
    for name, tree in MODULES.items():
        used = annotations_and_names(tree)
        assert "as_display_text" not in used, name
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "value":
                receiver = ast.unparse(node.value).split(".")[-1]
                assert receiver in allowed, (name, ast.unparse(node))

    # Paired positive: the one place a label reaches a prompt goes through `for_prompt`, and the
    # enum reads the loop above allowed are really there to be allowed.
    context_calls = [
        ast.unparse(node)
        for node in ast.walk(MODULES["context.py"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "for_prompt"
    ]
    assert len(context_calls) == 1, context_calls
    router_values = [
        ast.unparse(node)
        for node in ast.walk(MODULES["router.py"])
        if isinstance(node, ast.Attribute) and node.attr == "value"
    ]
    assert len(router_values) == 9, router_values


def test_no_module_here_can_name_a_verdict_string() -> None:
    """Stage 5.5's assertion, extended: `"PASS"` / `"FAIL"` / `"UNCERTAIN"` are absent."""
    for name, tree in MODULES.items():
        constants = string_constants(tree)
        for forbidden in ("PASS", "FAIL", "UNCERTAIN"):
            assert forbidden not in constants, (name, forbidden)
            assert not any(forbidden in text for text in constants), (name, forbidden)

    # Paired positive: string constants are being read at all, and the loop's own outcomes —
    # which are not verdicts — are among them.
    loop_constants = string_constants(MODULES["loop.py"])
    assert "unverified" in loop_constants
    assert "limit_reached" in loop_constants


def test_the_loop_adds_no_latency_budget() -> None:
    """Seven rows, seven values. The four phase timings are instruments, not budgets."""
    assert [(budget.name, budget.limit_ms, budget.percentile) for budget in STAGE0_BUDGETS] == [
        ("scene_diff", 10.0, 95.0),
        ("ws_transport", 10.0, 95.0),
        ("browser_update", 10.0, 95.0),
        ("projector_update", 30.0, 95.0),
        ("end_to_end", 100.0, 95.0),
        ("full_snapshot", 500.0, 95.0),
        ("reconnect_resync", 1000.0, 95.0),
    ]
    assert len(STAGE0_BUDGETS) == 7
    named = {budget.name for budget in STAGE0_BUDGETS}
    for phase in ("agent_observe", "agent_plan", "agent_act", "agent_verify"):
        assert phase not in named, phase


def test_every_edition_still_ships_the_agent() -> None:
    """A desk that plans about its own bench is spec §18 — not computer control."""
    for edition, manifest in MANIFESTS.items():
        assert not manifest.excludes("core.agent"), edition
        assert not manifest.excludes("core.agent.loop"), edition
        # Stage 9's clause about the computer-use package moved to that stage's own exclusion
        # suite, which is where the boundary now lives. It cannot be asserted here: spelling an
        # excluded module is what the edition build's test-pruning step removes a file for, and
        # this gate audits a package the industrial artefact *does* contain, so it has to ship.

    # Paired positive: the narrowest manifest really does exclude things, so "it does not
    # exclude the agent" is a statement about a working manifest rather than an inert one.
    #
    # The excluded modules are taken *from the manifest* rather than named here on purpose: the
    # edition build's test-pruning step deletes any test file that mentions an excluded module,
    # so spelling one out would keep this gate out of the industrial artefact — the one build
    # whose boundary it is asserting. (Which is also why the build tool is not named here.)
    narrowest = min(MANIFESTS.values(), key=lambda manifest: len(manifest.allowed_top_level))
    excluded = sorted(narrowest.forbidden_modules)
    # Twenty since the window host adapter package joined the exclusion list, one after the
    # pointer adapter package Stage 13 added. Named by count rather than by name on purpose: this
    # file holds "skills.py", and spelling out a package the industrial build excludes would make
    # the build's own test-pruning pass delete this audit from the artefact it is meant to audit.
    assert len(excluded) == 20
    for module in excluded:
        assert narrowest.excludes(module), module
        assert module != "core.agent"
