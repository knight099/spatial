"""Stage 6A Task 2: the industrial boundary, asserted on the thing that ships.

Spec §11's claim is not "the cloud client is disabled" but "the cloud client is not there".
Everything here exists to make that claim checkable, and to make it checkable *on the
artefact* rather than in the development tree — a build that copied the wrong files would
satisfy any source-tree assertion perfectly.

The traps this file is written against:

- **A boundary test over an empty graph passes.** Every assertion that something is absent
  is paired with one that the walk found the tree: a module count bounded from below, and a
  named module that must be present.
- **A scanner that imports what it audits can be lied to.** One test builds a source tree
  whose module raises on import and imports a package nobody has installed, and asserts the
  scan reads it anyway — with `importlib.import_module` patched to raise, so an implementation
  that reached for it would fail rather than silently degrade.
- **"The build succeeded" is not the same as "the build would have failed".** A deliberate
  violation is planted in a synthetic source tree and the build script is invoked as a
  subprocess: a non-zero exit *and* a message naming the offending module.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from core.editions import (
    DEVELOPER,
    INDUSTRIAL,
    TOP_LEVEL_PACKAGES,
    WORKSHOP,
    Edition,
    ImportSite,
    UnstampedBuild,
    current_edition,
    fail_closed_sites,
    reachable,
    read_stamp,
    scan_import_graph,
    stamp_path,
    violations,
)
from scripts.build_edition import KEPT_TESTS, build, mentioned

REPO = Path(__file__).resolve().parent.parent

#: The modules that talk to a vendor over the network. Every one is a file, so an edition
#: that excludes it excludes it by not copying it.
CLOUD_CLIENTS = (
    "providers.vision.gemini",
    "providers.language.gemini",
    "providers.vision.understanding_gemini",
    "providers.vision.understanding_remote",
)

#: The offline half of `core/listen/`: a wake word, a buffer, a transcriber and the router
#: that answers a fast phrase. None of it needs a model in a data centre.
OFFLINE_VOICE = (
    "core.listen.buffer",
    "core.listen.vad",
    "core.listen.wake",
    "core.listen.stt",
    "core.listen.router",
)

#: The two suites the plan requires to pass on the artefact rather than only in the tree.
ARTEFACT_SUITES = ("tests/test_stage0_latency.py", "tests/test_stage5_5_architecture.py")


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by the module. Built, not assumed."""
    out = tmp_path_factory.mktemp("artefact") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="6a-test")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


@pytest.fixture(scope="module")
def artefact_graph(artefact: Path) -> dict[str, frozenset[ImportSite]]:
    graph = scan_import_graph(artefact)
    # The one assertion the rest of this file rests on: the walk found a whole product, so
    # every "X is absent" below is a fact rather than an empty dictionary.
    assert 300 < len(graph) < 500, len(graph)
    return graph


@pytest.fixture(scope="module")
def source_graph() -> dict[str, frozenset[ImportSite]]:
    return scan_import_graph(REPO)


def test_industrial_graph_has_no_cloud_client(
    artefact: Path, artefact_graph: dict[str, frozenset[ImportSite]]
) -> None:
    """Spec §11's security boundary: no licence can enable code that was never copied."""
    for client in CLOUD_CLIENTS:
        assert client not in artefact_graph, client
        assert not (artefact / Path(*client.split("."))).with_suffix(".py").exists(), client

    # And nothing that did ship can reach one, transitively, at any scope.
    server = reachable(artefact_graph, ["apps.spatial_server.app"])
    assert len(server) > 150, len(server)
    for client in CLOUD_CLIENTS:
        assert client not in server, client

    # The positive half: the desk's own vision pipeline is here and is reachable, so the
    # exclusion is a named boundary rather than "`providers` was left out wholesale".
    assert "providers.vision.qr" in artefact_graph
    assert "providers.vision.contours" in artefact_graph
    assert "providers.vision.qr" in server
    assert (artefact / "providers" / "vision" / "qr.py").is_file()


def test_industrial_graph_has_no_shell_or_games(
    artefact: Path,
    artefact_graph: dict[str, frozenset[ImportSite]],
) -> None:
    """Four things the industrial artefact must not contain, for three different reasons.

    `core.shell` is spec §10 and now exists: Stage 6B built it for the workshop and developer
    editions, so this assertion has stopped being about a name and started removing a directory,
    which is asserted below. `core.cast` is spec §11 and Stage 7 built it, so the same is now true
    of it. `core.games` has still never existed, and is named so that adding one is a build failure
    rather than a code review.

    `core.input.host` is the fourth and is a *module* rather than a package, deliberately: Stage 7
    ships the projected keyboard industrially — a bench operator typing into the desk is not
    computer control — and excludes only the module that turns one of its `KeyEvent`s into a
    keystroke on somebody's computer. It is checked separately below because the loop's
    `f"{absent}.anything"` assertion is about a package.
    """
    for absent in ("core.shell", "core.games", "core.cast"):
        assert absent not in artefact_graph
        assert INDUSTRIAL.excludes(absent), absent
        assert INDUSTRIAL.excludes(f"{absent}.anything"), absent
        assert not any(module.startswith(f"{absent}.") for module in artefact_graph), absent

    # The shell is real in the source tree and absent from the artefact, so the exclusion
    # removes something — and it is *not* excluded from the two desktop editions, which is what
    # makes this a boundary rather than a blanket ban.
    assert (REPO / "core" / "shell" / "models.py").is_file()
    assert not (artefact / "core" / "shell").exists()
    assert not WORKSHOP.excludes("core.shell")
    assert not DEVELOPER.excludes("core.shell")

    # Host input injection: one module out, the rest of `core/input/` shipped. Both halves, because
    # excluding the whole package would be the easy mistake and would take the keyboard with it.
    assert (REPO / "core" / "input" / "host.py").is_file()
    assert INDUSTRIAL.excludes("core.input.host")
    assert "core.input.host" not in artefact_graph
    assert not (artefact / "core" / "input" / "host.py").exists()
    assert (artefact / "core" / "input" / "keyboard.py").is_file()
    assert not INDUSTRIAL.excludes("core.input.keyboard")
    assert not WORKSHOP.excludes("core.input.host")
    assert not DEVELOPER.excludes("core.input.host")

    # The process broker is spec §11's "no computer-control module", and it is a real file in
    # the source tree — so this exclusion, like the shell's, removes something.
    assert (REPO / "core" / "do" / "brokers" / "process.py").is_file()
    assert "core.do.brokers.process" not in artefact_graph

    # The positive half, over the same predicate: the packages the desk is made of are not
    # excluded, so `excludes` is discriminating rather than answering `True`.
    for shipped in ("core.surface", "core.do.brokers.files", "core.verify.service"):
        assert not INDUSTRIAL.excludes(shipped), shipped
        assert shipped in artefact_graph, shipped


def test_industrial_graph_excludes_the_agent_loop_but_keeps_local_voice(
    artefact_graph: dict[str, frozenset[ImportSite]],
) -> None:
    """Fast phrases work offline; there is no model for the bounded agent to be given.

    `core.listen.agent` itself ships, and the plan's text expected it not to. It cannot be
    removed: `core.listen.pipeline` and `core.listen.repair` are written against
    `BoundedAgent`, so excluding the module would take the offline fast-phrase path with it.
    What makes "the cloud agent is absent" true is the *client* — `providers.language.gemini`
    is not in the artefact, and the one import of it is deferred and already returns a reason
    instead of raising. An agent with no `LanguageModel` to inject cannot run a turn.
    """
    for module in OFFLINE_VOICE:
        assert module in artefact_graph, module
    assert "core.listen.agent" in artefact_graph
    assert "core.listen.router" in artefact_graph

    # Nothing the offline voice path reaches is a cloud client, transitively.
    voice = reachable(artefact_graph, [*OFFLINE_VOICE, "core.listen.agent", "core.listen.pipeline"])
    assert len(voice) > 10, sorted(voice)
    for client in CLOUD_CLIENTS:
        assert client not in voice, client
    assert "providers.language.base" in voice  # the Protocol ships; the adapter does not.

    # And the seam is recorded rather than silent: the build lists it as fail-closed.
    seams = fail_closed_sites(INDUSTRIAL, artefact_graph)
    deferred = {site.imported for site in seams}
    assert "providers.language.gemini" in deferred, sorted(deferred)
    assert all(not site.at_import_time for site in seams)
    assert len(seams) >= 4, seams


def test_graph_scan_never_imports_the_scanned_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scanner that imports what it audits can be defeated by an import-time side effect."""

    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("the scan must not import anything")

    monkeypatch.setattr("importlib.import_module", refuse)

    package = tmp_path / "core"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    # A module that would blow up on import, and imports something nobody has installed.
    (package / "hostile.py").write_text(
        "import a_package_that_is_not_installed_anywhere\n"
        "from providers.vision.gemini import GeminiOCRProvider\n"
        "raise RuntimeError('importing me is a mistake')\n",
        encoding="utf-8",
    )

    graph = scan_import_graph(tmp_path, packages=["core"])

    assert set(graph) == {"core", "core.hostile"}
    imported = {site.imported for site in graph["core.hostile"]}
    assert "a_package_that_is_not_installed_anywhere" in imported
    assert "providers.vision.gemini" in imported
    # And the scan classified it as an import-time import, which is what makes it a violation
    # rather than a fail-closed seam.
    assert violations(INDUSTRIAL, graph) != ()
    assert [site.module for site in violations(INDUSTRIAL, graph)] == ["core.hostile"] * 2


def test_a_deliberately_added_violation_fails_the_build(tmp_path: Path) -> None:
    """The build is the enforcement point, so the build has to fail, with a name in it."""
    source = tmp_path / "src"
    vision = source / "providers" / "vision"
    vision.mkdir(parents=True)
    (source / "providers" / "__init__.py").write_text("", encoding="utf-8")
    (vision / "__init__.py").write_text("", encoding="utf-8")
    (vision / "gemini.py").write_text("CLIENT = 'a client'\n", encoding="utf-8")
    (vision / "qr.py").write_text("from providers.vision.gemini import CLIENT\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/build_edition.py",
            "--edition",
            "industrial",
            "--source",
            str(source),
            "--out",
            str(tmp_path / "out"),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "providers.vision.qr" in completed.stdout
    assert "providers.vision.gemini" in completed.stdout
    assert "build failed" in completed.stdout

    # The positive half: the same tree without the offending import builds and exits zero.
    (vision / "qr.py").write_text("SCANNER = 'opencv'\n", encoding="utf-8")
    clean = subprocess.run(
        [
            sys.executable,
            "scripts/build_edition.py",
            "--edition",
            "industrial",
            "--source",
            str(source),
            "--out",
            str(tmp_path / "out"),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert "omitted providers.vision.gemini" in clean.stdout
    assert not (tmp_path / "out" / "providers" / "vision" / "gemini.py").exists()


def test_unstamped_tree_cannot_claim_an_edition(artefact: Path, tmp_path: Path) -> None:
    """A development checkout must not be able to say it is an industrial build."""
    assert not stamp_path().exists(), stamp_path()
    with pytest.raises(UnstampedBuild):
        current_edition()
    with pytest.raises(UnstampedBuild):
        read_stamp(tmp_path / "_stamp.py")

    # A stamp missing a field is unstamped too, not half-stamped.
    partial = tmp_path / "_stamp.py"
    partial.write_text('EDITION = "industrial"\n', encoding="utf-8")
    with pytest.raises(UnstampedBuild):
        read_stamp(partial)

    # The positive half: the artefact does carry one, and it says what it is.
    stamp = read_stamp(artefact / "core" / "editions" / "_stamp.py")
    assert stamp.edition is Edition.industrial
    assert stamp.version == "6a-test"
    # Bounded both ways: after this test started, and not in the future.
    assert 1_700_000_000.0 < stamp.built_at_s <= time.time() + 1.0


def test_the_source_tree_satisfies_the_industrial_boundary(
    source_graph: dict[str, frozenset[ImportSite]],
) -> None:
    """The boundary is satisfiable here: every cloud import is already deferred."""
    assert violations(INDUSTRIAL, source_graph) == ()
    # Paired positive: the scan really found the cloud imports — it classified them as
    # deferred rather than not seeing them at all. A rule nothing matches is not a rule.
    seams = fail_closed_sites(INDUSTRIAL, source_graph)
    assert len(seams) >= 8, seams
    assert {site.imported for site in seams} >= set(CLOUD_CLIENTS)
    # And the looser editions are looser: the workshop keeps the cloud, the developer tree
    # keeps everything, so `excludes` is per-manifest rather than global.
    for client in CLOUD_CLIENTS:
        assert INDUSTRIAL.excludes(client), client
        assert not WORKSHOP.excludes(client), client
        assert not DEVELOPER.excludes(client), client
    assert WORKSHOP.excludes("core.games")
    assert not DEVELOPER.excludes("core.games")


def test_the_top_level_package_set_is_the_tree() -> None:
    """A package missing from the set is invisible to every boundary check above."""
    on_disk = {
        path.name
        for path in REPO.iterdir()
        if path.is_dir() and (path / "__init__.py").is_file() and path.name != "tests"
    }
    assert on_disk == set(TOP_LEVEL_PACKAGES), on_disk ^ set(TOP_LEVEL_PACKAGES)
    # And the vendor tools are in the set precisely so that no edition ships them.
    assert "scripts" in TOP_LEVEL_PACKAGES
    for manifest in (INDUSTRIAL, WORKSHOP, DEVELOPER):
        assert "scripts" not in manifest.allowed_top_level, manifest.edition
        assert manifest.excludes("scripts.build_edition"), manifest.edition


def test_the_artefact_is_commissionable_and_carries_no_station_secrets(artefact: Path) -> None:
    """A station is commissioned from `packaging/` and `docs/`, and owns its own `configs/`."""
    for needed in (
        "packaging/appliance-boot.sh",
        "packaging/surface-up.sh",
        "packaging/kiosk.sh",
        "packaging/spatial.service",
        "packaging/com.spatial.desk.plist",
        "docs/commissioning.md",
        "configs/default.yaml",
        "pyproject.toml",
    ):
        assert (artefact / needed).is_file(), needed
    # The directories every `Settings` default points into exist and are empty, so the station
    # writes its own database and its own calibration rather than inheriting one.
    for directory in ("configs", "configs/calibration"):
        assert (artefact / directory).is_dir(), directory
    assert sorted(path.name for path in (artefact / "configs").iterdir()) == [
        "calibration",
        "default.yaml",
    ]
    assert list((artefact / "configs" / "calibration").iterdir()) == []

    # And nothing that belongs to one desk travelled. Each of these exists in the source tree,
    # so the absences below are removals rather than files nobody has.
    for secret in ("configs/spatial.db", "configs/do-credentials.json"):
        assert not (artefact / secret).exists(), secret
    assert (REPO / "configs" / "spatial.db").is_file()
    assert list(artefact.rglob("*.pt")) == []
    assert list(artefact.rglob("*.env")) == []


#: The test modules the industrial build removes, because each one audits or imports a module
#: this edition does not ship. Pinned as a set rather than a count: a new test that reaches for
#: an excluded module has to be looked at, and a rule that stopped pruning would fail here too.
PRUNED = frozenset(
    {
        # Drives the MCP bridge against a desk with a shell, so it imports `core.shell`, which
        # the industrial build does not ship. The bridge itself imports nothing excluded.
        "tests/test_mcp_bridge.py",
        "tests/test_phase4_vision.py",
        "tests/test_stage3_architecture.py",
        "tests/test_stage3_brokers.py",
        "tests/test_stage4_agent.py",
        "tests/test_stage4_architecture.py",
        "tests/test_stage4_repair.py",
        "tests/test_stage5_8_architecture.py",
        "tests/test_stage5_8_providers.py",
        # Asserts `INDUSTRIAL.excludes("providers.language.gemini")` — the catalogue's cloud rows
        # and the manifest's exclusions have to agree, and saying so names the excluded module.
        "tests/test_stage6a_catalogue.py",
        # Names `core.do.brokers.process` as the module behind `Capability.process_launch`, so
        # the artefact cannot run it — the capability's module is not there to be asserted.
        "tests/test_stage6a_editions.py",
        "tests/test_stage6a_import_graph.py",
        # Stage 6B: the shell is absent from this edition, so every module that imports or
        # audits `core.shell` goes with it.
        "tests/test_stage6b_models.py",
        "tests/test_stage6b_workspace.py",
        "tests/test_stage6b_layout.py",
        "tests/test_stage6b_setups.py",
        "tests/test_stage6b_skills.py",
        "tests/test_stage6b_providers.py",
        "tests/test_stage6b_controller.py",
        "tests/test_stage6b_server.py",
        "tests/test_stage6b_paint.py",
        "tests/test_stage6b_architecture.py",
        # Stage 7: the projected keyboard itself *does* ship to this edition — only
        # `core.input.host` and `core.cast` are excluded — so this is the one Stage 7 module
        # pruned, and it is pruned for saying so: it imports `core.shell.models` for the panel
        # kind and names both omitted modules to assert the manifest forbids them.
        "tests/test_stage7_layout.py",
        # Stage 7 Task 5: `core.cast` is excluded from this edition, so the suite that exercises
        # it cannot run here — and neither can the capture adapter it names, which is excluded
        # beside it for the reason `core/editions/manifest.py` states.
        "tests/test_stage7_cast.py",
        # And its gateway half, for the same reason: the four `cast.*` skills live in a module
        # this artefact does not contain, so neither the skills nor the suite ship.
        "tests/test_stage7_cast_skills.py",
        # Plan 07: the join between `core.cast` and `core.computer`, both of which this artefact
        # excludes as whole packages — so the suite that exercises `core.cast.window` names two
        # absent packages and could not run here.
        "tests/test_stage7_window_panes.py",
        # And host injection, whose module `core.input.host` the industrial manifest excludes
        # while keeping the rest of `core/input/`: the keyboard ships, typing on a host does not.
        "tests/test_stage7_host.py",
        # And Stage 7's architecture file, which exists to name what this edition leaves out. It
        # audits the boundary from the source tree, where every module it names is present; on the
        # artefact its subject is gone, which is the whole point of it.
        "tests/test_stage7_architecture.py",
        # And Stage 8's app boundary, whose whole package `core.sdk` this artefact excludes: a
        # certified station runs the software it was certified with, so there is nothing here for a
        # third-party manifest to be validated against.
        "tests/test_stage8_manifest.py",
        # And the bundle reader for the same reason: an artefact that cannot install a third-party
        # app has no bundle to unpack, sign or refuse.
        "tests/test_stage8_bundle.py",
        # And the protocol, which is the app boundary's entire vocabulary.
        "tests/test_stage8_protocol.py",
        # And the host, which names both `core.sdk` and the `providers.apps` adapter that runs one.
        "tests/test_stage8_host.py",
        # And Stage 8's architecture file, for the reason Stage 7's is pruned: it audits the app
        # boundary from a tree where every module it names exists. On this artefact the subject of
        # the audit has been deleted, which is the guarantee rather than a gap in it.
        "tests/test_stage8_architecture.py",
        # Stage 10: `core.computer` is excluded from this edition as a whole package, so every
        # suite that exercises it goes with it. Listed one file per line rather than by a prefix
        # rule: a Stage 10 test that stopped naming the package would silently start shipping,
        # and `test_this_stages_tests_are_pruned_from_the_industrial_build` in
        # `tests/test_stage10_exclusion.py` asserts this list covers all of them.
        "tests/test_stage10_exclusion.py",
        "tests/test_stage10_screen.py",
        "tests/test_stage10_tree.py",
        "tests/test_stage10_pointer.py",
        "tests/test_stage10_apps.py",
        "tests/test_stage10_browser.py",
        "tests/test_stage10_runtime.py",
        "tests/test_stage10_architecture.py",
        "tests/test_stage10_window_host.py",
        "tests/test_stage10_browser_host.py",
        # Stage 11: `core.fusion` is excluded from this edition as a whole package, for the reason
        # `core.computer` is — half of every link is a screen element. Listed one file per line for
        # the same reason Stage 10's are, and `tests/test_stage11_models.py` asserts this list
        # covers all of them.
        "tests/test_stage11_models.py",
        "tests/test_stage11_display.py",
        "tests/test_stage11_correlate.py",
        "tests/test_stage11_store.py",
        "tests/test_stage11_reference.py",
        "tests/test_stage11_graph.py",
        "tests/test_stage11_runtime.py",
        "tests/test_stage11_architecture.py",
        # Stage 12: `core.proactive` is excluded from this edition as a whole package, and for a
        # product reason rather than a capability one — see `core/editions/manifest.py`. Listed one
        # file per line for the reason Stage 10's and Stage 11's are, and
        # `tests/test_stage12_architecture.py` asserts this list covers all of them.
        "tests/test_stage12_models.py",
        "tests/test_stage12_budget.py",
        "tests/test_stage12_notice.py",
        "tests/test_stage12_present.py",
        "tests/test_stage12_accept.py",
        "tests/test_stage12_runtime.py",
        "tests/test_stage12_offer_replies.py",
        "tests/test_stage12_offer_answers.py",
        "tests/test_stage12_architecture.py",
        # Stage 13: `core.computer` is excluded from this edition as a whole package, so every
        # test that imports commissioning goes with it. Task 1 is the first of ten.
        "tests/test_stage13_commissioning.py",
        "tests/test_stage13_gateway_path.py",
        "tests/test_stage13_observation.py",
        # Task 4: tests DisplayTargetHost over ConfiguredDisplays, naming core.computer.displays
        "tests/test_stage13_displays.py",
        # Task 5: tests PointerMapping and mapping_permits, naming core.computer.mapping
        "tests/test_stage13_mapping.py",
        # Task 6: tests ActionLock, naming core.computer.serialize
        "tests/test_stage13_serialize.py",
        # Task 7: tests EmergencyStop, naming core.computer.revoke
        "tests/test_stage13_revoke.py",
        # Task 8: tests ActionResult and observe_after, naming core.computer.outcome
        "tests/test_stage13_outcome.py",
        # Task 9: tests the real pointer adapter and register_pointer, naming providers.pointer
        "tests/test_stage13_adapter.py",
        # Task 10: the 13 -> 14 gate. It imports `core.computer.pointer` and asserts the
        # industrial artefact contains neither `core.computer` nor `providers.pointer` — an audit
        # of a boundary read from a tree where both packages exist, so on the artefact its
        # subject is gone, which is the guarantee rather than a gap in it.
        "tests/test_stage13_architecture.py",
        # The fix round after the final review: what each of `GatedPointer`'s six keywords does
        # when it is omitted, over `core.computer.pointer` directly.
        "tests/test_stage13_broker_defaults.py",
        # Plan 08: the adversarial cases that cross stage boundaries. Not stage-numbered, because
        # an attack does not stop at one stage — and pruned because it names `core.computer` and
        # `core.cast`, two packages this artefact excludes wholesale.
        "tests/test_computer_use_adversarial.py",
    }
)

#: Stage 10's own files, held apart so that stage's suite can assert its coverage of them
#: without re-deriving the whole set. Every one is inside `PRUNED` above.
STAGE10_PRUNED = frozenset({name for name in PRUNED if name.startswith("tests/test_stage10_")})

#: Stage 11's, for the same reason.
STAGE11_PRUNED = frozenset({name for name in PRUNED if name.startswith("tests/test_stage11_")})

#: Stage 12's, for the same reason.
STAGE12_PRUNED = frozenset({name for name in PRUNED if name.startswith("tests/test_stage12_")})


def test_the_artefact_ships_exactly_the_tests_it_can_run(artefact: Path) -> None:
    """A shipped test that audits an absent file fails on the bench for no actionable reason."""
    shipped = {str(path.relative_to(artefact)) for path in (artefact / "tests").rglob("test_*.py")}
    source = {str(path.relative_to(REPO)) for path in (REPO / "tests").rglob("test_*.py")}
    # Both halves: nothing pruned is here, and everything else is. `source - PRUNED` is an
    # equality rather than a subset, so a build that copied no tests at all would fail.
    assert shipped == source - PRUNED, sorted(shipped ^ (source - PRUNED))
    assert len(shipped) > 80, len(shipped)
    assert PRUNED < source, sorted(PRUNED - source)

    # The one allowlisted exception, asserted from both ends: the commissioning smoke suite
    # names two omitted modules (that is its job — it checks they are not importable *on the
    # station*), so the text rule would have removed it and `KEPT_TESTS` keeps it.
    smoke = artefact / "tests" / "test_stage6a_smoke.py"
    assert KEPT_TESTS == {"tests/test_stage6a_smoke.py"}, KEPT_TESTS
    assert smoke.is_file()
    smoke_text = smoke.read_text(encoding="utf-8")
    for named in ("providers.vision.gemini", "core.do.brokers.process"):
        assert mentioned(named, smoke_text), named
        assert not (artefact / Path(*named.split("."))).with_suffix(".py").exists(), named

    # And what survived collects: an ImportError in one module aborts the whole run, so this is
    # the failure that would make every budget on the station unmeasurable.
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only"],
        cwd=artefact,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-3000:]
    # Not a substring search over the whole output: a test called
    # `test_reprojection_error` would defeat it. Collection errors are reported as `ERROR`
    # lines and counted in the summary line.
    assert [line for line in completed.stdout.splitlines() if line.startswith("ERROR")] == []
    assert "error" not in completed.stdout.strip().splitlines()[-1]
    collected = [line for line in completed.stdout.splitlines() if "::" in line]
    assert len(collected) > 1000, len(collected)


def test_stage0_latency_and_stage5_5_verdict_suites_run_against_the_built_artefact(
    artefact: Path,
) -> None:
    """Both suites, inside `dist/`, in a subprocess: the artefact is what gets piloted."""
    expected = _collected(REPO)
    assert expected >= 15, expected

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *ARTEFACT_SUITES],
        cwd=artefact,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-2000:]
    # Exactly the tests the source tree collects, all passing. A count bounded only from
    # below would let a collection error in the artefact read as success.
    assert f"{expected} passed" in completed.stdout, completed.stdout[-2000:]
    assert "failed" not in completed.stdout
    assert "error" not in completed.stdout


def _collected(tree: Path) -> int:
    """How many tests the two suites collect in `tree`. The artefact must match it."""
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", *ARTEFACT_SUITES],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-2000:]
    lines = [line for line in completed.stdout.splitlines() if "::" in line]
    return len(lines)
