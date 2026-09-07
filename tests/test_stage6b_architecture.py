"""Stage 6B Task 8: the shell's shape, read out of the source with `ast`.

`ast` and not grep, for the reason Stage 5.5's architecture file gives: every claim below is
also written in a docstring somewhere, and a grep would find the sentence and call it the code.

Every negative assertion here is paired with a positive one over the same walk. A rule like
"nothing in `core/shell/` imports `core.verify`" is satisfied perfectly by a mistyped directory
containing no files at all, so each walk first proves it found the package it was looking for.

What this file is defending:

- **The shell is a purchase, not a branch.** The industrial edition does not contain
  `core/shell/`, so nothing that ships in that artefact may import it at import time, and the
  build's own scan of the built artefact has to agree.
- **The shell decides nothing about a unit.** It draws panels. It may not import `core.verify`
  or `core.guidance`, and no `PASS`/`FAIL`/`UNCERTAIN` may be spelled inside it — Stage 5.5's
  gate is that a verdict comes from a verifier, and a window on a desk is not one.
- **Every way to change the desk goes through the gateway.** Eleven skills, each with a tier and
  at least one capability, and no new `RiskTier` invented to hold them.
- **A panel kind is something the shell can actually draw.** `keyboard`, `terminal`, `browser`
  and `cast` are Stage 7's, and a kind with no provider draws a sentence saying so — so naming
  one here early would put an undeliverable panel in a customer's workspace.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.do.registry import SkillRegistry
from core.do.risk import RiskTier
from core.editions.manifest import (
    INDUSTRIAL,
    ImportSite,
    scan_import_graph,
    violations,
)
from core.shell import skills as shell_skills
from core.shell.models import PanelKind
from core.shell.providers import DeskStatus, default_providers

REPO = Path(__file__).resolve().parent.parent
SHELL = REPO / "core" / "shell"

#: The eleven modules the shell is. Stated so a new one has to be added here deliberately, and
#: so every walk below can prove it read the package rather than an empty directory.
SHELL_MODULES = (
    "__init__.py",
    "controller.py",
    "layout.py",
    "models.py",
    "paint.py",
    "persistence.py",
    "phrases.py",
    "providers.py",
    "setups.py",
    "skills.py",
    "workspace.py",
)

#: Packages the shell must not reach into, and why each one:
#:
#: `core.verify` and `core.guidance` — a panel is not a verdict and not a work instruction; the
#: shell may be recalled, closed and reflowed by an operator at will, and nothing that decides
#: whether a unit ships may be reachable from something that casual.
#: `ai` and `providers` — the shell draws what it is told; a model's answer reaches a desk as a
#: `SkillRequest` the gateway may refuse.
#: `apps` — `core/` never imports from `apps/`; dependencies point inward.
#: `devices` and `transport` — a panel is millimetres, and pixels are the edge's business.
FORBIDDEN_IMPORTS = (
    "core.verify",
    "core.guidance",
    "ai",
    "providers",
    "apps",
    "devices",
    "transport",
)

#: The one module the shell borrows from voice, and the only two files allowed to borrow it.
#: `normalize` addresses a setup by a name somebody said, and a second normaliser would let a
#: phrase and a saved setup disagree about what one name is; `FastPhrase` and `PhraseKind` are the
#: shape Stage 4's validator already enforces. Pinned as pairs, so a wider `core.listen` import —
#: a pipeline, a router, an agent — cannot arrive under the same exception. The arrow only points
#: this way: `core/listen/` must not import the shell, because the shell is absent from the
#: industrial build and a listener that imported it would drag it back in.
LISTEN_MODULE = "core.listen.phrases"
LISTEN_BORROWERS = ("persistence.py", "phrases.py")

#: The three strings a verdict is spelled with. Absent from the whole package, including its
#: docstrings, because a shell that could name an outcome is one refactor from recording one.
VERDICT_WORDS = ("PASS", "FAIL", "UNCERTAIN")

#: Kinds that still have nothing behind them. `keyboard` and `cast` were on this list until
#: Stage 7 built them, which is the deliberate update its Task 1 called for: a member is allowed
#: here exactly when a provider can draw it, and `ShellController._render_one` says so on the desk
#: when one cannot. `terminal` and `browser` are unbuilt and therefore still forbidden.
UNBUILT_KINDS = ("terminal", "browser")


class _Status:
    """A `StatusSource` that reports nothing, so the registry's shape is what is under test."""

    def desk_status(self) -> DeskStatus:
        return DeskStatus(calibration="absent", accuracy_mm=None, safe_mode_reason=None)


def shell_sources() -> dict[str, str]:
    found = {path.name: path.read_text(encoding="utf-8") for path in sorted(SHELL.glob("*.py"))}
    # The paired positive: this really is the package, not an empty or mistyped directory.
    assert sorted(found) == sorted(SHELL_MODULES), sorted(found)
    return found


def imported_modules(source: str, filename: str) -> list[str]:
    """Every module named by an import in a file, at any scope, `TYPE_CHECKING` included."""
    tree = ast.parse(source, filename=filename)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


# --- What the shell may not reach. ----------------------------------------------


def test_the_shell_imports_nothing_that_decides_whether_a_unit_ships() -> None:
    seen = 0
    for filename, source in shell_sources().items():
        for module in imported_modules(source, filename):
            seen += 1
            for forbidden in FORBIDDEN_IMPORTS:
                assert module != forbidden and not module.startswith(f"{forbidden}."), (
                    f"{filename} imports {module}"
                )
            if module.startswith("core.listen"):
                assert module == LISTEN_MODULE, f"{filename} imports {module}"
                assert filename in LISTEN_BORROWERS, f"{filename} imports {module}"
    # Paired positive: the walk found imports to judge. Zero would satisfy the loop above.
    assert seen > 30, seen
    # And both exceptions are really there, so the rule above is a rule and not a coincidence.
    sources = shell_sources()
    for borrower in LISTEN_BORROWERS:
        assert LISTEN_MODULE in imported_modules(sources[borrower], borrower), borrower
    # The arrow points one way: nothing under `core/listen/` names the shell.
    for path in sorted((REPO / "core" / "listen").glob("*.py")):
        modules = imported_modules(path.read_text(encoding="utf-8"), path.name)
        assert [name for name in modules if name.startswith("core.shell")] == [], path.name


def test_the_shell_cannot_spell_a_verdict() -> None:
    sources = shell_sources()
    for filename, source in sources.items():
        for word in VERDICT_WORDS:
            assert word not in source, f"{filename}: {word}"
    # Paired positive: the same walk over the same text finds words that *are* there, so the
    # assertion above is about absence rather than about an unread file.
    assert "Panel" in sources["models.py"]
    assert "SceneElement" in sources["layout.py"]


def test_the_shell_reaches_the_scene_through_one_module() -> None:
    """`SceneStore` is the desk's one authoritative scene, and one object may write to it."""
    sources = shell_sources()
    writers = [
        name
        for name, source in sources.items()
        if "core.surface.store" in imported_modules(source, name)
    ]
    assert writers == ["controller.py"], writers
    # And it mutates its own namespace rather than replacing the scene the fast loop shares.
    # By call, not by text: the module's docstring says "`set_scene` appears nowhere in this
    # package", which is exactly the sentence a grep would mistake for the code.
    calls = {
        node.func.attr
        for source in sources.values()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "mutate" in calls
    assert "set_scene" not in calls


# --- What reaches the host, and how. --------------------------------------------


def test_every_shell_skill_has_a_tier_and_a_capability_and_invents_no_new_tier() -> None:
    registry = SkillRegistry()
    shell_skills.register(registry)
    names = [name for name in registry.names() if name.startswith("shell.")]
    assert len(names) == 11, names

    for name in names:
        spec = registry.get(name)
        assert spec.tier in tuple(RiskTier), name
        assert spec.tier is not RiskTier.prohibited, name
        assert spec.capabilities, name
        # Every reversible one carries its reverser, and no `info` read pretends to have one:
        # a reversal that does not exist is what an operator finds out about after the fact.
        if spec.tier is RiskTier.reversible:
            assert spec.reverser is not None, name
        if spec.tier is RiskTier.info:
            assert spec.reverser is None, name
    # The four tiers are the four that already existed. A fifth would be a new risk vocabulary
    # invented to describe a window, and the gateway's confirmation rules are written in these.
    assert [tier.value for tier in RiskTier] == [
        "info",
        "reversible",
        "consequential",
        "prohibited",
    ]


def test_no_shell_skill_handler_writes_to_the_desk_itself() -> None:
    """A handler mutates the workspace and asks for a redraw; the loop draws.

    Otherwise a spoken "move the notes" would make the gateway — and the person waiting on its
    answer — wait for a projector socket.
    """
    source = (SHELL / "skills.py").read_text(encoding="utf-8")
    assert "shell_changed" in source
    tree = ast.parse(source, filename="skills.py")
    # Read with `ast`, because the module's docstring says all of this in prose and a grep for
    # "await" finds the sentence explaining why there is none.
    assert [node for node in ast.walk(tree) if isinstance(node, ast.Await)] == []
    assert [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)] == []
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "shell_changed" in called
    for forbidden in ("broadcast", "mutate", "set_scene", "draw"):
        assert forbidden not in called, forbidden
    assert "core.surface.store" not in imported_modules(source, "skills.py")


# --- What a panel may be. -------------------------------------------------------


def test_no_panel_kind_names_something_this_tree_cannot_draw() -> None:
    kinds = tuple(kind.value for kind in PanelKind)
    for reserved in UNBUILT_KINDS:
        assert reserved not in kinds, reserved
    # Paired positive: the kinds that *are* here, and every one has a provider on a default desk.
    assert kinds == (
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
    # Every kind a *desk* can draw has a provider on a default registry. Two are missing and
    # each for a stated reason: `reference` needs a file handle, which is minted per session, and
    # `status` needs a `StatusSource`, which is the server's. Both say so on the desk rather than
    # drawing an empty panel — `ShellController._render_one`.
    plain = {kind.value for kind in default_providers().kinds()}
    assert plain == {"note", "clock", "timer", "list", "image"}
    # `keyboard` needs the desk's measured accuracy and `cast` needs a capture source, so both
    # are registered by the server rather than by a default registry — the same reason
    # `reference` needs a file handle and `status` needs a `StatusSource`.
    assert {"reference", "status", "keyboard", "cast"} == set(kinds) - plain
    with_status = {kind.value for kind in default_providers(status=_Status()).kinds()}
    assert with_status == plain | {"status"}


# --- The edition boundary. ------------------------------------------------------


def test_the_industrial_edition_excludes_the_shell_and_nothing_reachable_imports_it() -> None:
    """The boundary is absence, so this asks the same scanner `scripts/build_edition.py` asks."""
    assert INDUSTRIAL.excludes("core.shell")
    assert INDUSTRIAL.excludes("core.shell.skills")

    graph = scan_import_graph(REPO)
    assert "core.shell.controller" in graph, sorted(graph)[:5]
    offences = [
        offence for offence in violations(INDUSTRIAL, graph) if "core.shell" in offence.imported
    ]
    assert offences == [], offences
    # Paired positive: the scanner really does report an import-time violation when there is
    # one, so an empty list above is a clean tree rather than a scanner that found nothing.
    module = "apps.spatial_server.routes.shell"
    fabricated = dict(graph)
    fabricated[module] = frozenset(
        set(graph[module])
        | {
            ImportSite(
                module=module, imported="core.shell.controller", lineno=1, at_import_time=True
            )
        }
    )
    assert [
        offence
        for offence in violations(INDUSTRIAL, fabricated)
        if "core.shell" in offence.imported
    ] != []
