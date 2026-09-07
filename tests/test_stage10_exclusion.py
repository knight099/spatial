"""Stage 10 Task 1 — the edition boundary, asserted while `core/computer/` is still empty.

The ordering is the design, and this file is what makes it real. A certified assembly station
that can point, click and type into somebody's computer is a different product with a different
safety case, so §11.4's boundary is the file **not being copied** — never a runtime
`if edition is …`. Landing that boundary after the adapters would mean the tree spends a whole
stage in a state where a build could ship a keyboard driver to a factory.

So every assertion here is about an artefact or about a mapping, and none of it needs a line of
computer-use code to exist. When Tasks 2–6 add modules, they arrive inside a boundary that
already bites.

Three traps this file is written against:

- **An absence over an empty build passes.** `core/computer/` is missing from a build that
  copied nothing at all, so every absence is paired with `core/verify/` being present in the
  *same* artefact, with a file count bounded from below.
- **"The build succeeded" is not "the build would have failed".** The violation test plants an
  import of `core.computer` in a synthetic source tree and runs the build script as a
  subprocess: a non-zero exit *and* the offending module named in the output, then the same tree
  without the import exiting zero.
- **A licence that widens.** Reading and driving are separately sold, so each grant test asserts
  the licensed half is present *and* the unlicensed half is absent — in both directions, because
  an implementation returning the union would satisfy either half alone.

**One deviation from the plan, and its reason.** The plan asks for "an admin's set does not hold
`computer_control` either (a role is not a purchase)". `ROLE_GRANTS[Role.admin]` is
`EVERY_CAPABILITY` by a Stage 3 invariant that `tests/test_stage3_tokens.py` pins by value
(`capabilities_for(Role.admin, EVERY_CAPABILITY) == EVERY_CAPABILITY`), and carving two members
out of it would make an administrator's grant a list somebody has to maintain rather than a
statement. So "a role is not a purchase" is enforced where every other purchase is enforced —
the licence intersection — and `test_neither_new_capability_is_granted_by_a_role_by_default`
asserts it for an admin through `effective_capabilities` against a licence that did not buy
either, as well as directly on the three non-admin role grants.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from core.do.identity import Role
from core.do.tokens import EVERY_CAPABILITY, ROLE_GRANTS, Capability, capabilities_for
from core.editions.catalogue import CATALOGUE, DESKTOP_EDITIONS, FeatureGroup
from core.editions.licence import CAPABILITY_MODULES, Licence, effective_capabilities
from core.editions.manifest import INDUSTRIAL, MANIFESTS, Edition
from scripts.build_edition import build
from tests.test_stage6a_import_graph import STAGE10_PRUNED

REPO = Path(__file__).resolve().parent.parent

NOW = 1_700_000_000.0
HOUR = 3600.0
STATION = "bench-7"

#: The modules this stage adds to the industrial exclusion, and what each one is. Named
#: here rather than derived so that dropping one from the manifest fails a test rather than
#: quietly widening the artefact.
EXCLUDED = (
    "core.computer",
    "providers.accessibility",
    "providers.browser",
    # Task 3: the typed screen-OCR result carries `core.computer`'s `Basis`, so a shipped
    # module holding it would be an import of an excluded package. One module, not the
    # package — `providers.ocr.base` is the port every edition keeps.
    "providers.ocr.typed",
)

#: The two capabilities, and the module each is mapped to. Both live under `core.computer`, which
#: is why one package exclusion removes both without a runtime branch.
NEW_CAPABILITIES = {
    Capability.screen_read: "core.computer.screen",
    Capability.computer_control: "core.computer.pointer",
}

#: The two catalogue rows. `implemented=False` until the tasks that build them land, and `Feature`
#: refuses to let an unbuilt row carry a capability — which is the guard wanted here: a licence
#: granting `computer.control` against a tree that cannot drive anything is a promise the artefact
#: cannot keep.
NEW_FEATURES = ("computer_control.screen_reading", "computer_control.screen_control")


@pytest.fixture(scope="module")
def artefact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One industrial build, shared by the module. Built, not assumed."""
    out = tmp_path_factory.mktemp("stage10") / "dist"
    path, code = build(edition=Edition.industrial, out=out, source=REPO, version="10-test")
    assert code == 0, "the industrial build must succeed on this tree"
    return path


def licence_for(
    capabilities: frozenset[Capability], *, edition: Edition = Edition.workshop
) -> Licence:
    return Licence(
        id="lic-10",
        customer="Acme Workshop",
        edition=edition,
        capabilities=capabilities,
        station_ids=frozenset({STATION}),
        issued_at_s=NOW - HOUR,
        expires_at_s=NOW + HOUR,
    )


def test_the_industrial_artefact_cannot_contain_computer_use(artefact: Path) -> None:
    """§11.4 by absence: the directory is not there, so no licence can reach it."""
    assert not (artefact / "core" / "computer").exists()
    assert not (artefact / "providers" / "accessibility").exists()
    assert not (artefact / "providers" / "browser").exists()
    # And not by a stray file either: nothing anywhere in the artefact sits under those paths.
    for module in EXCLUDED:
        assert not (artefact / Path(*module.split("."))).exists(), module
        assert not (artefact / Path(*module.split("."))).with_suffix(".py").exists(), module
        assert INDUSTRIAL.excludes(module), module

    # Paired positive over the *same* build: verification ships, and it ships whole. A build that
    # produced an empty directory would satisfy every absence above and fail here.
    verify = artefact / "core" / "verify"
    assert verify.is_dir()
    assert len(list(verify.glob("*.py"))) > 10, sorted(path.name for path in verify.glob("*.py"))
    # And the source tree really does hold the package the artefact does not, so the assertions
    # above are about a boundary rather than about a module nobody wrote.
    assert (REPO / "core" / "computer" / "__init__.py").is_file()


def test_an_import_of_the_excluded_package_fails_the_build(tmp_path: Path) -> None:
    """The build is the enforcement point, so the build has to fail, with a name in it."""
    source = tmp_path / "src"
    computer = source / "core" / "computer"
    computer.mkdir(parents=True)
    (source / "core" / "__init__.py").write_text("", encoding="utf-8")
    (computer / "__init__.py").write_text("", encoding="utf-8")
    (computer / "pointer.py").write_text("SINK = 'a host input sink'\n", encoding="utf-8")
    # An included module reaching for it at import time — the shape that would put a working
    # pointer driver one line of code away from a factory station.
    guidance = source / "core" / "guidance"
    guidance.mkdir(parents=True)
    (guidance / "__init__.py").write_text("", encoding="utf-8")
    (guidance / "controller.py").write_text(
        "from core.computer.pointer import SINK\n", encoding="utf-8"
    )

    def run(out: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "scripts/build_edition.py",
                "--edition",
                "industrial",
                "--source",
                str(source),
                "--out",
                str(tmp_path / out),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )

    failed = run("out-bad")
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "core.guidance.controller" in failed.stdout
    assert "core.computer.pointer" in failed.stdout
    assert "build failed" in failed.stdout

    # The positive half: the same tree without the offending import exits zero, so the failure
    # above is the import and not the synthetic tree.
    (guidance / "controller.py").write_text("HOST = 'a procedure host'\n", encoding="utf-8")
    clean = run("out-good")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert not (tmp_path / "out-good" / "industrial" / "core" / "computer").exists()


def test_reading_and_driving_are_separately_licensed() -> None:
    """Spec §11.3: a desk may be sold the ability to read a screen and not to drive it."""
    reading_only = effective_capabilities(
        licence_for(frozenset({Capability.screen_read})), Edition.workshop, Role.admin
    )
    assert Capability.screen_read in reading_only
    assert Capability.computer_control not in reading_only

    # The reverse, which is the direction a union implementation would fail: driving without
    # reading is coherent as a licence and must not drag reading in with it.
    driving_only = effective_capabilities(
        licence_for(frozenset({Capability.computer_control})), Edition.workshop, Role.admin
    )
    assert Capability.computer_control in driving_only
    assert Capability.screen_read not in driving_only

    # Both, and neither. Exact counts on the intersection of the two, so a licence that returned
    # everything it was handed plus something else fails here.
    both = effective_capabilities(
        licence_for(frozenset(NEW_CAPABILITIES)), Edition.workshop, Role.admin
    )
    assert both == frozenset(NEW_CAPABILITIES)
    assert len(both) == 2
    neither = effective_capabilities(
        licence_for(frozenset({Capability.surface_read})), Edition.workshop, Role.admin
    )
    assert neither == frozenset({Capability.surface_read})


def test_neither_new_capability_is_granted_by_a_role_by_default() -> None:
    """A role is not a purchase — enforced by the licence, for the reason in the module docstring."""
    for role in (Role.operator, Role.service, Role.approver):
        grant = ROLE_GRANTS[role]
        assert Capability.screen_read not in grant, role
        assert Capability.computer_control not in grant, role
        # Paired positive over the same grant: an operator does have capabilities, so "not in"
        # is a statement about a populated set.
        if role is Role.operator:
            assert Capability.surface_write in grant
            assert len(grant) == 13, sorted(grant)

    # And an administrator on a desk whose licence bought neither: `ROLE_GRANTS[admin]` is every
    # capability by the Stage 3 invariant, so this is the intersection doing the work.
    sold_nothing_here = licence_for(frozenset({Capability.surface_read, Capability.files_read}))
    admin = effective_capabilities(sold_nothing_here, Edition.workshop, Role.admin)
    assert Capability.screen_read not in admin
    assert Capability.computer_control not in admin
    assert admin == frozenset({Capability.surface_read, Capability.files_read})

    # The invariant this deviation rests on, asserted here rather than assumed from another file.
    assert capabilities_for(Role.admin, EVERY_CAPABILITY) == EVERY_CAPABILITY


def test_the_new_capabilities_are_mapped_everywhere_a_capability_must_be() -> None:
    """Stage 5.8's revision item 3, applied before the hole rather than after it."""
    # 1. The token enum, by value: the wire strings are what a licence file carries.
    assert Capability.screen_read.value == "screen.read"
    assert Capability.computer_control.value == "computer.control"
    for capability in NEW_CAPABILITIES:
        assert capability in EVERY_CAPABILITY

    # 2. `CAPABILITY_MODULES`, which is what makes the edition exclusion remove them.
    assert set(CAPABILITY_MODULES) == set(EVERY_CAPABILITY)
    for capability, module in NEW_CAPABILITIES.items():
        assert CAPABILITY_MODULES[capability] == module
        assert INDUSTRIAL.excludes(module), module
        # And the two desktop editions do *not* exclude it, so the boundary is one edition.
        for edition in DESKTOP_EDITIONS:
            assert not MANIFESTS[edition].excludes(module), (edition, module)

    # 3. The catalogue: two rows, desktop-only, and — since Task 8 — built, each selling exactly
    # one of the two capabilities. `tests/test_stage6a_catalogue.py`'s `UNBUILT_CAPABILITIES` is
    # the other half of this and is now empty, which is what closes the promise Task 1 recorded.
    sold = {}
    for feature_id in NEW_FEATURES:
        feature = CATALOGUE[feature_id]
        assert feature.group is FeatureGroup.computer_control, feature_id
        assert feature.editions == DESKTOP_EDITIONS, feature_id
        assert feature.implemented is True, feature_id
        assert len(feature.capabilities) == 1, feature_id
        sold[feature_id] = set(feature.capabilities)
    # One each, and not the same one: a row that sold both would let a reading licence drive.
    assert sold[NEW_FEATURES[0]] == {Capability.screen_read}
    assert sold[NEW_FEATURES[1]] == {Capability.computer_control}
    assert CATALOGUE[NEW_FEATURES[1]].requires == frozenset({NEW_FEATURES[0]})
    implemented = {
        capability
        for feature in CATALOGUE.values()
        if feature.implemented
        for capability in feature.capabilities
    }
    assert frozenset(NEW_CAPABILITIES) <= implemented
    # Paired positive over the same walk, and a paired negative: an unbuilt row still carries no
    # capability, so `implemented` is doing the work rather than the walk collecting everything.
    assert Capability.process_launch in implemented
    assert CATALOGUE["computer_control.web_panes"].capabilities == frozenset()

    # 4. `ROLE_GRANTS`, enumerated over every role rather than the one that happens to matter.
    assert set(ROLE_GRANTS) == set(Role)
    for role, grant in ROLE_GRANTS.items():
        if role is Role.admin:
            assert frozenset(NEW_CAPABILITIES) <= grant, role
        else:
            assert not (frozenset(NEW_CAPABILITIES) & grant), role


def test_this_stages_tests_are_pruned_from_the_industrial_build(artefact: Path) -> None:
    """A shipped test auditing an absent package fails on the bench for no actionable reason."""
    source = {
        f"tests/{path.name}" for path in (REPO / "tests").glob("test_stage10_*.py")
    }
    assert source, "this stage has no test files, so the pruning claim is vacuous"
    # Every one of them, by equality: a Stage 10 file added later without a `PRUNED` entry fails
    # here rather than shipping.
    assert source == STAGE10_PRUNED, sorted(source ^ STAGE10_PRUNED)

    shipped = sorted((artefact / "tests").glob("test_stage10_*.py"))
    assert shipped == []
    assert len(source) >= 1
    # Exact counts on both sides, and the paired positive that the artefact ships tests at all —
    # a build that copied no tests would satisfy the zero above.
    assert len(list((artefact / "tests").glob("test_*.py"))) > 80


def test_the_platform_adapters_are_an_extra_the_suite_runs_without() -> None:
    """A platform binding as a required dependency breaks the suite on every other platform."""
    manifest = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    extras = manifest["project"]["optional-dependencies"]
    assert "computer" in extras, sorted(extras)
    entries = extras["computer"]
    # Three: ApplicationServices (accessibility), Quartz (pointer), and pyatspi (Linux).
    assert len(entries) == 3, entries

    def distribution(requirement: str) -> str:
        return requirement.split(";")[0].split(">=")[0].split("==")[0].strip().lower()

    required = {distribution(item) for item in manifest["project"]["dependencies"]}
    assert "opencv-python" in required, sorted(required)
    for requirement in entries:
        assert ">=" in requirement, requirement
        assert "<" in requirement, requirement
        assert "latest" not in requirement, requirement
        # A bare name would install whatever is on the index the day the station was built.
        assert distribution(requirement) != requirement.strip(), requirement
        assert distribution(requirement) not in required, requirement
        # Each is confined to the one platform whose API it binds, so `pip install .[computer]`
        # on the other resolves to nothing rather than failing.
        assert "sys_platform ==" in requirement, requirement
    assert {requirement.split("sys_platform ==")[1].strip(" '\"") for requirement in entries} == {
        "darwin",
        "linux",
    }
