#!/usr/bin/env python3
"""Assemble an edition artefact and refuse to ship one that breaks its own boundary.

    python3 scripts/build_edition.py --edition industrial --out dist/

What it does, in order: copy the packages the manifest allows, leaving out every module it
forbids; stamp the result with what it is; scan the *copied* tree with `ast`; and fail with a
non-zero exit if any shipped module imports an excluded one at import time. The scan runs on
the artefact rather than the source tree deliberately — the question is what was shipped, and
a build that copied the wrong thing would still pass a source-tree check.

What `configs/` gets is a directory and a default YAML, and nothing else. The rest of what
accumulates there is one desk's: its database, its calibration, its audit log, and the
credentials file that holds password hashes for the people who may approve things. An artefact
that carried any of it would ship one station's secrets to every other. But the *directory*
has to exist — every default path in `Settings` is under it, and a station whose `configs/` is
missing cannot open its own database. Model weights (`*.pt`) stay behind too; a station
downloads or is given its own.

`packaging/` and `docs/` are copied, because a station is commissioned from them: the boot
scripts, the service units and `docs/commissioning.md` are the procedure, and
`tests/test_stage5_7_appliance.py` reads all four files.

`tests/` *is* copied, because Stage 6A's whole argument is that the latency budgets and the
verdict assertions hold on the shipped artefact rather than only in a development tree, and
Task 6's smoke suite runs on the station itself. A test module whose subject this edition does
not ship is removed rather than shipped broken — a collection error in the artefact's suite
would make every other suite unrunnable, which is a worse answer than an honest gap. Each
removal is printed, so the coverage the edition gives up is on the record next to the modules
it left out.
"""

from __future__ import annotations

import argparse
import shutil
import time
import tomllib
from collections.abc import Iterable, Sequence
from pathlib import Path

from core.editions.manifest import (
    MANIFESTS,
    STAMP_MODULE,
    Edition,
    EditionManifest,
    EditionViolation,
    assert_manifest,
    fail_closed_sites,
    scan_import_graph,
)

REPO = Path(__file__).resolve().parent.parent

#: Copied verbatim beside the packages: the suites the artefact runs, the scripts and units a
#: station boots from, and the documents it is commissioned by.
EXTRA_PATHS = ("tests", "docs", "packaging", "pyproject.toml", "README.md", "THIRD_PARTY_NOTICES.md")

#: The only thing copied out of `configs/`: a default with no station in it. Everything else
#: there belongs to one desk. Read the reason in the module docstring before widening this.
CONFIG_PATTERNS = ("*.yaml",)

#: Created empty in the artefact, because `Settings` defaults point at them and a station
#: writes its own contents on first run.
CONFIG_DIRECTORIES = ("configs", "configs/calibration")

#: Never copied, at any depth. Weights are large and station-specific; the rest is noise a
#: developer's tree accumulates and an artefact must not inherit.
SKIP_NAMES = frozenset({"__pycache__", "node_modules", "test-results", ".pytest_cache", ".mypy_cache"})
SKIP_SUFFIXES = (".pt", ".pyc")


def module_name(path: Path, root: Path) -> str:
    """The dotted module a `.py` file inside the tree would be imported as."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def skipped(path: Path) -> bool:
    return any(part in SKIP_NAMES for part in path.parts) or path.suffix in SKIP_SUFFIXES


def copy_package(package: str, source: Path, out: Path, manifest: EditionManifest) -> list[str]:
    """Copy one top-level package, omitting the modules this edition excludes."""
    left_out: list[str] = []
    root = source / package
    for path in sorted(root.rglob("*")):
        if not path.is_file() or skipped(path):
            continue
        if path.suffix == ".py":
            module = module_name(path, source)
            if manifest.excludes(module):
                left_out.append(module)
                continue
        target = out / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return left_out


def seed_configs(source: Path, out: Path) -> list[str]:
    """Create the station's `configs/` and copy only the files that name no station."""
    for directory in CONFIG_DIRECTORIES:
        (out / directory).mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    origin = source / "configs"
    if not origin.is_dir():
        return copied
    for pattern in CONFIG_PATTERNS:
        for path in sorted(origin.glob(pattern)):
            if path.is_file():
                shutil.copy2(path, out / "configs" / path.name)
                copied.append(path.name)
    return copied


def mentioned(module: str, text: str) -> bool:
    """Whether `text` names `module` in any of the three spellings this suite writes.

    The dotted name, the path a `Path` literal would hold, and the bare file name — because
    `tests/test_stage3_architecture.py` builds its target as `DO / "brokers" / "process.py"`
    and neither of the first two forms appears in it.

    The bare file name is qualified by its own package, and that is not fussiness. `models.py`
    is the file name of nine modules in this tree, so an unqualified tail pruned every test
    that mentioned `core/verify/models.py` the moment `core.shell.models` became an excluded
    module — including `tests/test_stage5_5_architecture.py`, which the artefact is required to
    run. Requiring the package component too keeps the `DO / "brokers" / "process.py"` case
    working, because "brokers" is in that expression, while `core.verify.models` and
    `core.shell.models` stop being the same string.

    The two have to appear on the *same line*, which is the second half of that same lesson.
    `providers.browser.base` arrived with the DevTools adapter, and "base.py" plus "browser"
    anywhere in a file matched `tests/test_stage5_5_architecture.py` (which names
    `core/verify/base.py` on one line and the `browser_update` latency budget on another) and
    `tests/test_stage9_router.py` the same way — two suites the artefact is required to run. A
    path is written as one expression in this suite, so a line is the right window: every case
    the loose form was written for — `DO / "brokers" / "process.py"` included — is on one line,
    and "browser" as an English word no longer qualifies a file called `base.py` twelve lines
    away.
    """
    parts = module.split(".")
    tail = f"{parts[-1]}.py"
    package = parts[-2] if len(parts) > 1 else parts[-1]
    if module in text or module.replace(".", "/") in text:
        return True
    return any(tail in line and package in line for line in text.splitlines())


#: The one test module that names omitted modules on purpose and still has to ship. The
#: commissioning smoke suite asserts on the station that `providers.vision.gemini` and
#: `core.do.brokers.process` are *not importable*; pruning it would remove the only suite whose
#: job is to check the edition boundary where the boundary actually matters. An allowlist of one,
#: named here rather than worked around by spelling the modules indirectly in the test — that
#: would defeat `mentioned` for every future test too.
KEPT_TESTS = frozenset({"tests/test_stage6a_smoke.py"})


def prune_tests(out: Path, omitted: Iterable[str]) -> list[str]:
    """Delete copied test modules that name a module this edition did not ship.

    Deliberately a text search over the whole file rather than an `ast` walk of its imports. A
    test reaches an omitted module three ways in this suite — importing it, naming it in a
    string constant, and building its path a component at a time (`LANGUAGE / "gemini.py"`) —
    and only the first is an import. Over-pruning is the safe direction here and every removal
    is printed: a station is better off with a suite that is smaller and green than one that is
    red because it audits source files nobody shipped it.
    """
    names = set(omitted)
    removed: list[str] = []
    # To a fixed point: `tests/test_stage4_repair.py` imports fixtures from
    # `tests/test_stage4_agent.py`, so removing the second breaks the first. Each pass adds
    # the modules it removed to the names the next pass looks for.
    while True:
        gone: list[Path] = []
        for path in sorted((out / "tests").rglob("test_*.py")):
            if str(path.relative_to(out)) in KEPT_TESTS:
                continue
            text = path.read_text(encoding="utf-8")
            named = sorted(name for name in names if mentioned(name, text))
            if not named:
                continue
            path.unlink()
            gone.append(path)
            removed.append(f"{path.relative_to(out)} (names {', '.join(named)})")
        if not gone:
            return sorted(removed)
        names |= {module_name(path, out) for path in gone}


def write_stamp(out: Path, edition: Edition, version: str, built_at_s: float) -> Path:
    """Record what this artefact is, where `current_stamp()` looks for it."""
    path = out / "core" / "editions" / f"{STAMP_MODULE}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '"""Written by scripts/build_edition.py. Absent from a source checkout."""\n\n'
        f'EDITION = "{edition.value}"\n'
        f'VERSION = "{version}"\n'
        f"BUILT_AT_S = {built_at_s!r}\n",
        encoding="utf-8",
    )
    return path


def project_version(source: Path) -> str:
    """The version in the source tree's `pyproject.toml`, or `0.0.0` if it has none."""
    manifest = source / "pyproject.toml"
    if not manifest.is_file():
        return "0.0.0"
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    project = data.get("project", {})
    version = project.get("version")
    return str(version) if isinstance(version, str) else "0.0.0"


def build(
    *, edition: Edition, out: Path, source: Path = REPO, version: str | None = None
) -> tuple[Path, int]:
    """Assemble the artefact and assert its import graph. Returns the path and the exit code."""
    manifest = MANIFESTS[edition]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    excluded: list[str] = []
    for package in sorted(manifest.allowed_top_level):
        if (source / package).is_dir():
            excluded.extend(copy_package(package, source, out, manifest))
    # A whole package no edition ships — the vendor's own tools — is recorded module by
    # module rather than as a package name, so that `prune_tests` searches for something as
    # specific as `scripts.build_edition` instead of the word "scripts".
    for path in sorted(source.iterdir()):
        if not path.is_dir() or not (path / "__init__.py").is_file():
            continue
        if path.name in manifest.allowed_top_level or path.name in EXTRA_PATHS:
            continue
        excluded.extend(
            name
            for item in sorted(path.rglob("*.py"))
            if not skipped(item)
            # `"." in name` drops the package's own name: a bare `scripts` is a word this
            # suite uses about shell scripts, and searching for it would prune half of it.
            for name in [module_name(item, source)]
            if "." in name
        )

    for extra in EXTRA_PATHS:
        origin = source / extra
        if origin.is_dir():
            shutil.copytree(
                origin,
                out / extra,
                ignore=shutil.ignore_patterns(*SKIP_NAMES, "*.pt", "*.pyc"),
            )
        elif origin.is_file():
            shutil.copy2(origin, out / extra)

    configs = seed_configs(source, out)
    pruned = prune_tests(out, excluded)
    stamp = write_stamp(out, edition, version or project_version(source), time.time())

    graph = scan_import_graph(out)
    try:
        assert_manifest(manifest, graph)
    except EditionViolation as violation:
        print(f"build failed: {violation}")
        return out, 1

    print(f"edition:  {edition.value}")
    print(f"artefact: {out}")
    print(f"stamp:    {stamp.relative_to(out)}")
    print(f"modules:  {len(graph)} shipped, {len(excluded)} left out")
    for module in sorted(excluded):
        print(f"  omitted {module}")
    print(f"configs:  {', '.join(configs) or 'none'} (the station writes the rest)")
    print(f"tests:    {len(pruned)} removed with their subject")
    for module in pruned:
        print(f"  dropped {module}")
    seams = fail_closed_sites(manifest, graph)
    print(f"fail-closed seams: {len(seams)}")
    for site in seams:
        print(f"  {site.module}:{site.lineno} defers {site.imported}")
    return out, 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an edition artefact.")
    parser.add_argument("--edition", required=True, choices=[item.value for item in Edition])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=REPO)
    parser.add_argument("--version", default=None)
    args = parser.parse_args(argv)
    _, code = build(
        edition=Edition(args.edition),
        out=args.out,
        source=args.source,
        version=args.version,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
