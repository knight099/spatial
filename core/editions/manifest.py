"""What an edition is allowed to contain, and how a build proves it.

Spec §11's security argument is not "the feature is switched off" but "the code is not
present". A licence flip cannot enable a cloud client that was never copied into the
artefact. That argument is only worth anything if something checks it, so this module is the
check: it reads the tree with `ast`, never `importlib`, and refuses a build whose modules
reach past their edition's boundary.

Three decisions worth stating, because each of them is a place the obvious version is wrong:

- **The boundary is a set of module paths, not a set of top-level packages.** An offline
  station still needs `providers.vision.qr` and `providers.vision.contours` — its camera
  pipeline is made of them. `providers` as a whole cannot be forbidden; the Gemini clients
  inside it can be, and are.

- **An import at import time is a violation; a deferred one is a fail-closed seam.** A
  module-scope `import` of an excluded module means the artefact will not start, which is a
  build error. The same import inside a function, or behind `TYPE_CHECKING`, means a feature
  that is unreachable on this edition and reports itself as unavailable when asked — which is
  what `providers_runtime` and `listen_runtime.build_language_model` already do. Those sites
  are listed rather than ignored: `fail_closed_sites` is what the build prints, so a seam is
  a recorded decision instead of a silent one.

- **The scan never imports what it audits.** A scanner that imports the tree can be defeated
  by an import-time side effect, and would also need every optional extra installed to see
  the modules that use them. `ast.parse` needs neither.

`EditionManifest` carries no version and no timestamp: a manifest is a rule that exists
before any build, and a placeholder version is exactly the initialiser that reads as a
measurement. What a *particular* build was is a `BuildStamp`, written into
`core/editions/_stamp.py` by `scripts/build_edition.py` and read back by `current_stamp`.
An unstamped tree raises, so a development checkout cannot claim to be an industrial build.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

#: The first-party top-level packages of this source tree. An imported name outside this set
#: is a third-party dependency, and an edition boundary says nothing about those: they are
#: installed, not copied. Asserted against the tree by `tests/test_stage6a_import_graph.py`.
#:
#: `scripts` is in the set and in no manifest's `allowed_top_level`, which is the whole point
#: of listing it: the build tool and the licence tool are the vendor's, and a shipped module
#: that imported one would be a violation rather than an oversight.
TOP_LEVEL_PACKAGES = frozenset(
    {"ai", "apps", "core", "devices", "providers", "scripts", "transport"}
)

#: The stamp module a build writes. Absent in a source checkout, deliberately.
STAMP_MODULE = "_stamp"


class Edition(StrEnum):
    """Which build this is. Not a feature list — `core.editions.catalogue` is that."""

    industrial = "industrial"
    workshop = "workshop"
    developer = "developer"


class EditionViolation(RuntimeError):
    """A module in the artefact imports, at import time, something its edition excludes."""


class UnstampedBuild(RuntimeError):
    """Something asked which edition this is, and nothing had built it."""


@dataclass(frozen=True)
class EditionManifest:
    """The rule: which packages ship, and which modules inside them do not."""

    edition: Edition
    allowed_top_level: frozenset[str]
    forbidden_modules: frozenset[str]

    def excludes(self, module: str) -> bool:
        """Whether `module` is kept out of this edition, by package or by name."""
        if module.split(".")[0] not in self.allowed_top_level:
            return True
        return any(
            module == forbidden or module.startswith(f"{forbidden}.")
            for forbidden in self.forbidden_modules
        )


@dataclass(frozen=True)
class BuildStamp:
    """What one build was: an edition, a version, and when it happened."""

    edition: Edition
    version: str
    built_at_s: float


@dataclass(frozen=True)
class ImportSite:
    """One import statement: who, what, where, and whether it runs on import."""

    module: str
    imported: str
    lineno: int
    #: `True` when the statement is evaluated by importing the module — module scope or a
    #: class body. `False` inside a function, or under `if TYPE_CHECKING:`, neither of which
    #: runs when the artefact starts.
    at_import_time: bool


#: The industrial edition: a factory station with no internet.
#:
#: `providers` and `ai` ship, because the desk's own camera pipeline and its local assistants
#: are made of them. What does not ship is every client that talks to a vendor, plus the
#: process broker — spec §11's "no computer-control module" — plus `core.shell`, which Stage 6B
#: built for the two desktop editions, `core.cast` and `core.input.host`, which Stage 7 built for
#: the same two, and `core.games`, which does not exist yet and is named here so that adding one is
#: a build failure rather than a code review.
#:
#: `core.input` as a whole is **not** here, and the plan's revision note asking for it was wrong
#: against the spec: §11.3's catalogue puts *Input* — "projected keyboard: full, or restricted to
#: serials and notes" — in every edition, unlike *Computer control*, which is marked desktop-only.
#: A bench with no keyboard typing a serial into a production record is the industrial case for it.
#: What must not ship is typing into the *host*, which is computer control and is exactly one
#: module: `core.input.host`.
#:
#: `core.listen.agent` is *not* excluded, and that is deliberate: `core.listen.pipeline` and
#: `core.listen.repair` are built on `BoundedAgent`, so removing it would take the offline
#: fast-phrase path with it. A `BoundedAgent` with no `LanguageModel` to inject is inert, and
#: the only way to obtain one is the deferred `providers.language.gemini` import that this
#: artefact does not contain. "The cloud agent is absent" is true by the client, not the loop.
INDUSTRIAL = EditionManifest(
    edition=Edition.industrial,
    allowed_top_level=frozenset({"ai", "apps", "core", "devices", "providers", "transport"}),
    forbidden_modules=frozenset(
        {
            "providers.vision.gemini",
            "providers.language.gemini",
            "providers.vision.understanding_gemini",
            "providers.vision.understanding_remote",
            "core.do.brokers.process",
            "core.shell",
            "core.games",
            "core.cast",
            "core.input.host",
            # Third-party apps. A certified station runs the software it was certified with, and
            # `core.sdk` is the only route by which anything else could reach the desk. Excluded as
            # a whole package rather than by module, unlike `core.input.host`: there is no half of
            # an app boundary an industrial build has any use for.
            "core.sdk",
            # The adapter that launches an app as a child process, named beside the package it
            # serves for the reason `providers.capture` is: an artefact holding a working way to
            # run third-party code and no boundary to run it behind is worse than holding neither.
            "providers.apps",
            # The screen-capture adapter, which exists only to satisfy `core.cast.source` and
            # imports it at module scope. Named beside the package it serves rather than left to
            # ship alone: an artefact holding a working screen grabber and no way to reach it is a
            # capability sitting on a factory station waiting for one line of code.
            "providers.capture",
            # Computer use, spec §11.4 and §18.4: reading and driving the machine on the desk.
            # Excluded as a whole package, like `core.sdk` and unlike `core.input.host`: there is
            # no half of a pointer, a keyboard and an application launcher that a certified
            # assembly station has any use for. Named here while the package was still empty, so
            # that every module added to it arrived inside a boundary that already bit — thirteen
            # modules later, none of them has ever had to be argued out of an artefact.
            "core.computer",
            # Physical/digital fusion, spec §18.5: the claim that the thing on the desk and the row
            # on the screen are the same thing. Excluded for the reason `core.computer` is, and it
            # is the same reason twice over: half of every link is a screen element, so on a station
            # with no screen model the whole package is a store of empty tuples. Excluded as a
            # package rather than by module, because there is no half of a correspondence between
            # two surfaces when one of the surfaces is absent.
            "core.fusion",
            # Proactive assistance, spec §18.10: the desk noticing something and saying so
            # unprompted. Excluded as a whole package, and this one is a product decision rather
            # than a capability one — a certified assembly station volunteering ideas mid-procedure
            # is a different product, and the operator's attention during a `consequential` step is
            # exactly what a factory buys this desk to protect. Named here while the package held
            # only a docstring, so that every module added to it arrived inside a boundary that
            # already bit.
            "core.proactive",
            # The per-platform accessibility adapters, named beside the package they serve for the
            # reason `providers.capture` is: an artefact holding a working way to enumerate another
            # application's controls, and no boundary to reach it behind, is worse than holding
            # neither. Enumerate is the whole of it — `AccessibilityTree` has no method that
            # presses anything — and that is enough: what a factory station must not ship is a
            # reader of another application's contents with nothing standing in front of it.
            "providers.accessibility",
            # The browser adapter. Named here while the package held nothing, for the reason
            # `core.games` is: a build that ships a driver for somebody's browser to a factory
            # should be a build failure, not a code review somebody has to remember to do. It now
            # holds one — `providers.browser.cdp` attaches to a browser over its debugging port and
            # can read every page in it and type into every field — so the boundary that was
            # written ahead of the code is the boundary the code arrived inside.
            "providers.browser",
            # The window-host adapters, named beside the package they serve. An industrial station
            # has no machine whose windows it could list, raise or close, and this package holds
            # the two verbs `providers.accessibility` deliberately lacks: it presses a real close
            # button on somebody's document. A build that shipped it to a bench would be shipping
            # the ability to close an operator's work with no gateway in the artefact to reach it.
            "providers.desktop",
            # The typed *screen* OCR result, which carries `core.computer`'s `Basis` and would
            # therefore be an import of an excluded package from a shipped module. One module of
            # `providers/ocr/`, not the package: `providers.ocr.base` is the port every edition
            # keeps, and a factory desk reads printed labels through `core.verify.scan`, which is
            # a different question with a different evidence trail.
            "providers.ocr.typed",
            # A pointer adapter drives the machine beside the bench. An industrial station
            # has no such machine, and the boundary is the file's absence rather than a flag.
            "providers.pointer",
        }
    ),
)

#: A workshop bench: one operator, their own machine, cloud models allowed if they want them.
#:
#: `core.shell` is **not** forbidden here, and that changed in Stage 6B: the shell is spec §10,
#: excluded from the *industrial* build only, and a workshop desk is one of the two desktop
#: editions it is for. `core.cast` left this set in Stage 7 for the same reason — spec §11.3 puts
#: web and cast panes under *Computer control*, which a workshop bench may buy. `core.games` stays
#: forbidden for the reason all three were listed in Stage 6A: it does not exist yet, so naming it
#: makes adding one a build failure rather than a code review.
WORKSHOP = EditionManifest(
    edition=Edition.workshop,
    allowed_top_level=INDUSTRIAL.allowed_top_level,
    forbidden_modules=frozenset({"core.games"}),
)

#: A development checkout: everything in the tree, and nothing that is not in it.
DEVELOPER = EditionManifest(
    edition=Edition.developer,
    allowed_top_level=INDUSTRIAL.allowed_top_level,
    forbidden_modules=frozenset(),
)

MANIFESTS: Mapping[Edition, EditionManifest] = {
    Edition.industrial: INDUSTRIAL,
    Edition.workshop: WORKSHOP,
    Edition.developer: DEVELOPER,
}


def _is_type_checking(test: ast.expr) -> bool:
    """`if TYPE_CHECKING:` in any of the spellings this tree uses."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _absolute(module: str, is_package: bool, node: ast.ImportFrom) -> str | None:
    """Resolve a relative `from . import x` against the module that wrote it."""
    if node.level == 0:
        return node.module
    parts = module.split(".") if is_package else module.split(".")[:-1]
    climb = node.level - 1
    if climb:
        parts = parts[:-climb] if climb < len(parts) else []
    if not parts:
        return None
    return ".".join([*parts, node.module]) if node.module else ".".join(parts)


def _sites(module: str, is_package: bool, tree: ast.Module) -> list[ImportSite]:
    found: list[ImportSite] = []

    def record(imported: str | None, node: ast.stmt, at_import_time: bool) -> None:
        if imported:
            found.append(ImportSite(module, imported, node.lineno, at_import_time))

    def walk(nodes: Iterable[ast.AST], at_import_time: bool) -> None:
        for node in nodes:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                walk(node.body, False)
            elif isinstance(node, ast.If) and _is_type_checking(node.test):
                walk(node.body, False)
                walk(node.orelse, at_import_time)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    record(alias.name, node, at_import_time)
            elif isinstance(node, ast.ImportFrom):
                base = _absolute(module, is_package, node)
                record(base, node, at_import_time)
                # `from core.do.brokers import process` names a module in its alias list, so
                # the alias is recorded too. An alias that is a class rather than a module
                # simply matches no first-party module and costs nothing.
                for alias in node.names:
                    record(None if base is None else f"{base}.{alias.name}", node, at_import_time)
            else:
                walk(ast.iter_child_nodes(node), at_import_time)

    walk(tree.body, True)
    return found


def scan_import_graph(
    package_root: Path, packages: Iterable[str] = TOP_LEVEL_PACKAGES
) -> dict[str, frozenset[ImportSite]]:
    """Every module under `packages` in `package_root`, mapped to the imports it writes.

    `ast` only. Nothing here executes a line of the code it is auditing, so an import-time
    side effect cannot hide a module and an uninstalled extra cannot make one invisible.
    """
    graph: dict[str, frozenset[ImportSite]] = {}
    for package in sorted(packages):
        root = package_root / package
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            relative = path.relative_to(package_root).with_suffix("")
            parts = list(relative.parts)
            is_package = parts[-1] == "__init__"
            if is_package:
                parts.pop()
            module = ".".join(parts)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            graph[module] = frozenset(_sites(module, is_package, tree))
    return graph


def first_party(imported: str) -> bool:
    """Whether an imported name belongs to this source tree rather than a dependency."""
    return imported.split(".")[0] in TOP_LEVEL_PACKAGES


def violations(
    manifest: EditionManifest, graph: Mapping[str, frozenset[ImportSite]]
) -> tuple[ImportSite, ...]:
    """Import-time imports of an excluded first-party module, in a stable order.

    Only from modules the edition *ships*. One excluded module importing another is not a
    violation: neither is in the artefact, so nothing can reach either. Checking it would
    forbid the Gemini adapters from sharing a wire model with each other.
    """
    return tuple(
        sorted(
            (
                site
                for module, sites in graph.items()
                if not manifest.excludes(module)
                for site in sites
                if site.at_import_time
                and first_party(site.imported)
                and manifest.excludes(site.imported)
            ),
            key=lambda site: (site.module, site.lineno, site.imported),
        )
    )


def fail_closed_sites(
    manifest: EditionManifest, graph: Mapping[str, frozenset[ImportSite]]
) -> tuple[ImportSite, ...]:
    """Deferred imports of an excluded module: the features this edition cannot reach.

    Not violations. Each one is a seam that answers "not in this edition" when something asks
    for it, and every one is printed by the build so that it is a decision on the record.
    """
    return tuple(
        sorted(
            (
                site
                for module, sites in graph.items()
                if not manifest.excludes(module)
                for site in sites
                if not site.at_import_time
                and first_party(site.imported)
                and manifest.excludes(site.imported)
            ),
            key=lambda site: (site.module, site.lineno, site.imported),
        )
    )


def assert_manifest(
    manifest: EditionManifest, graph: Mapping[str, frozenset[ImportSite]]
) -> None:
    """Raise `EditionViolation` naming every module that reaches past the boundary."""
    found = violations(manifest, graph)
    if not found:
        return
    listed = "\n".join(
        f"  {site.module}:{site.lineno} imports {site.imported}" for site in found
    )
    raise EditionViolation(
        f"{len(found)} import-time import(s) forbidden in the {manifest.edition} "
        f"edition:\n{listed}"
    )


def reachable(graph: Mapping[str, frozenset[ImportSite]], roots: Iterable[str]) -> frozenset[str]:
    """Every first-party module reachable from `roots`, transitively, at any scope.

    At any scope deliberately: a deferred import is still a module the artefact may load, so
    "what can this build reach" is a broader question than "what does it need to start".
    """
    seen: set[str] = set()
    pending = [root for root in roots]
    while pending:
        module = pending.pop()
        if module in seen or module not in graph:
            continue
        seen.add(module)
        for site in graph[module]:
            if first_party(site.imported):
                pending.append(site.imported)
    return frozenset(seen)


def stamp_path() -> Path:
    """Where a build writes what it built. Beside this module, inside the artefact."""
    return Path(__file__).resolve().parent / f"{STAMP_MODULE}.py"


def read_stamp(path: Path) -> BuildStamp:
    """Parse a stamp file. `ast`, not an import, for the same reason the scan is.

    Reading it as data rather than importing it keeps the answer to "what am I" independent
    of whether the package imports cleanly, and keeps every value on the way in typed.
    """
    if not path.is_file():
        raise UnstampedBuild(
            f"There is no {path.name} beside core/editions/, so this is a source checkout "
            "and not a built edition. Run scripts/build_edition.py to produce one."
        )
    values: dict[str, object] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    edition = values.get("EDITION")
    version = values.get("VERSION")
    built_at_s = values.get("BUILT_AT_S")
    if not isinstance(edition, str) or not isinstance(version, str):
        raise UnstampedBuild(f"{path.name} carries no EDITION and VERSION: {sorted(values)}")
    if not isinstance(built_at_s, float):
        raise UnstampedBuild(f"{path.name} carries no BUILT_AT_S: {sorted(values)}")
    return BuildStamp(edition=Edition(edition), version=version, built_at_s=built_at_s)


def current_stamp() -> BuildStamp:
    """What this artefact was built as, or `UnstampedBuild` because nothing built it."""
    return read_stamp(stamp_path())


def current_edition() -> Edition:
    """The edition this artefact was built as. Raises on an unstamped tree."""
    return current_stamp().edition


__all__ = [
    "DEVELOPER",
    "INDUSTRIAL",
    "MANIFESTS",
    "STAMP_MODULE",
    "TOP_LEVEL_PACKAGES",
    "WORKSHOP",
    "BuildStamp",
    "Edition",
    "EditionManifest",
    "EditionViolation",
    "ImportSite",
    "UnstampedBuild",
    "assert_manifest",
    "current_edition",
    "current_stamp",
    "fail_closed_sites",
    "first_party",
    "reachable",
    "read_stamp",
    "scan_import_graph",
    "stamp_path",
    "violations",
]
