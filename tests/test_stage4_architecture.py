"""Stage 4 Task 10: the shape of `core/listen/`, asserted by reading the source.

The promises this stage makes are all negative — no recording, no audio on the wire,
no model in the fast loop, no engine constructed at import — and a negative promise is
exactly the kind that rots quietly. So each one is parsed rather than described, with
`ast` wherever a grep would read a docstring or a comment as code.

Every negative assertion here is paired with a positive one over the same walk: an
import list that came back empty, a name set that matched nothing, or a `pyproject`
that parsed to `{}` would otherwise satisfy the whole file.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

from core.do.registry import SkillRegistry
from core.do.skills import sop
from core.do.tokens import Capability

# Absolute, so the assertions hold whatever directory pytest was started from.
REPO = Path(__file__).resolve().parent.parent
LISTEN = REPO / "core" / "listen"
LANGUAGE = REPO / "providers" / "language"
LOOPS = REPO / "apps" / "spatial_server" / "loops.py"
PERCEPTION = REPO / "apps" / "spatial_server" / "perception.py"

# The audio half of the package: everything a sample can reach. `agent.py` is absent
# because it is the one module allowed to talk to a model, and it only ever sends text.
AUDIO_MODULES = (
    "buffer.py",
    "vad.py",
    "wake.py",
    "stt.py",
    "phrases.py",
    "pipeline.py",
    "router.py",
    "notice.py",
    "repair.py",
)

NETWORK_PACKAGES = ("httpx", "requests", "aiohttp", "urllib", "urllib3", "google", "socket")

PERSISTENCE_MODULES = ("wave", "soundfile", "pickle", "shelve", "audioop")

ENGINES = ("LocalSTT", "KeywordWakeWord", "LocalSpeaker", "GeminiLanguageModel")


def modules(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)


def parsed(directory: Path) -> list[tuple[Path, ast.Module]]:
    found = modules(directory)
    # A mistyped directory would otherwise make every walk below vacuously true.
    assert len(found) >= 10, found
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in found]


def imported_roots(tree: ast.Module) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".")[0])
    return roots


def module_level_calls(tree: ast.Module) -> list[ast.Call]:
    """Calls that run at import time: anything with no function between it and the module."""
    calls: list[ast.Call] = []

    def visit(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            nested = in_function or isinstance(
                child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
            )
            if isinstance(child, ast.Call) and not nested:
                calls.append(child)
            visit(child, nested)

    visit(tree, False)
    return calls


def called_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def test_no_audio_is_ever_written_to_disk() -> None:
    """A desk that records is a different product, and the difference must not be a policy."""
    offences: list[str] = []
    opens = 0
    for path, tree in parsed(LISTEN):
        for name in imported_roots(tree):
            if name in PERSISTENCE_MODULES:
                offences.append(f"{path}: imports {name}")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = called_name(node)
            if name in {"open", "save", "savez", "dump", "dumps", "write", "writeframes"}:
                offences.append(f"{path}:{node.lineno} calls {name}")
            if name == "open":
                opens += 1
    assert offences == []
    # The walk found calls; it simply found none of these. Without this the test would
    # also pass against an `ast` that returned nothing.
    assert opens == 0
    assert sum(len(list(ast.walk(tree))) for _, tree in parsed(LISTEN)) > 1_000


def test_no_network_client_in_the_audio_path() -> None:
    """Only text crosses the boundary, and only from one module."""
    seen: set[str] = set()
    offences: list[str] = []
    for path, tree in parsed(LISTEN):
        if path.name not in AUDIO_MODULES:
            continue
        seen.add(path.name)
        for name in imported_roots(tree):
            if name in NETWORK_PACKAGES:
                offences.append(f"{path}: imports {name}")
    assert offences == []
    # Every module named above must actually exist, or a rename would silence this.
    assert seen == set(AUDIO_MODULES)


def test_only_the_agent_reaches_a_provider() -> None:
    """Equality, not absence: a new module reaching a provider fails, and so does the
    agent losing the import that makes it the model's only door."""
    reaching = {
        path.name
        for path, tree in parsed(LISTEN)
        if "providers" in imported_roots(tree)
    }
    assert reaching == {"agent.py"}


def test_listen_is_absent_from_the_fast_loop() -> None:
    """Spec §2: the camera-rate loop has a latency budget, and a model has no place in it."""
    tree = ast.parse(LOOPS.read_text(encoding="utf-8"))
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    assert "fast_loop" in functions

    reachable = {"fast_loop"}
    frontier = ["fast_loop"]
    while frontier:
        current = functions[frontier.pop()]
        for node in ast.walk(current):
            if isinstance(node, ast.Call):
                name = called_name(node)
                if name in functions and name not in reachable:
                    reachable.add(name)
                    frontier.append(name)

    # More than the entry point is reachable, so the walk is doing work.
    assert len(reachable) >= 2, reachable
    for name in sorted(reachable):
        source = ast.unparse(functions[name])
        for forbidden in ("core.listen", "ListenPipeline", "drain_microphone", "listen"):
            assert forbidden not in source, f"{name}: {forbidden}"
    assert "core.listen" not in ",".join(sorted(imported_roots(tree)))

    # The positive half: the drain does exist, in the slow loop's cycle.
    assert "drain_microphone" in PERCEPTION.read_text(encoding="utf-8")


def test_no_module_level_engine_construction() -> None:
    """A keyword model downloaded at import breaks the suite and the industrial build."""
    defined: set[str] = set()
    offences: list[str] = []
    for directory in (LISTEN, LANGUAGE):
        for path in modules(directory):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            defined.update(
                node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
            )
            for node in module_level_calls(tree):
                if called_name(node) in ENGINES:
                    offences.append(f"{path}:{node.lineno} {called_name(node)}")
    assert offences == []
    # Each engine this test names is a class that exists; a rename must fail here.
    assert set(ENGINES) <= defined


def test_the_gemini_language_adapter_imports_google_inside_a_function() -> None:
    """`import providers.language.gemini` must work with the extra uninstalled."""
    path = LANGUAGE / "gemini.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    google_imports = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Import | ast.ImportFrom):
            continue
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        else:
            roots = [node.module.split(".")[0]] if node.module is not None else []
        if "google" not in roots:
            continue
        google_imports += 1
        ancestor: ast.AST | None = parents.get(node)
        while ancestor is not None and not isinstance(
            ancestor, ast.FunctionDef | ast.AsyncFunctionDef
        ):
            ancestor = parents.get(ancestor)
        assert ancestor is not None, f"module-scope google import at line {node.lineno}"
    # Exactly one, so neither a second copy nor a deleted adapter passes.
    assert google_imports == 1


def test_voice_extra_is_not_a_default_dependency() -> None:
    """Voice is commissioned, not shipped on: the suite runs with the extra absent."""
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    required = " ".join(project["dependencies"]).lower()
    for package in ("porcupine", "whisper", "piper", "google-genai", "vosk", "pyaudio"):
        assert package not in required, package
    extras = project["optional-dependencies"]
    voice = extras["voice"]
    assert len(voice) >= 1
    # Every pin is a pin: `"faster-whisper"` alone would drift with the index.
    for pin in voice:
        assert ">=" in pin and "latest" not in pin, pin


def test_no_listen_module_holds_mutable_state_at_import_time() -> None:
    """Two desks in one process must not share a buffer, a phrase table or a hold."""
    offences: list[str] = []
    checked = 0
    for path, tree in parsed(LISTEN):
        for node in tree.body:
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
                value = node.value
            if not targets:
                continue
            checked += 1
            rendered = ast.unparse(value) if value is not None else ""
            if rendered.startswith(("{", "[", "set(", "dict(", "list(")) and rendered not in {
                "{}",
                "[]",
            }:
                names = [ast.unparse(target) for target in targets]
                # A frozen lookup table is fine, and so is `__all__`; a container code
                # could append to at runtime is not.
                if not all(name.isupper() or name.startswith("__") for name in names):
                    offences.append(f"{path}:{node.lineno} {names}")
    assert offences == []
    assert checked >= 20, checked


def test_speech_is_untrusted_by_construction() -> None:
    """Spec §9.4: a transcript is a labelled quotation, never a `str` that reads as one."""
    fields: dict[str, str] = {}
    for path, tree in parsed(LISTEN):
        for klass in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
            for node in klass.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    name = node.target.id
                    if name in {"text", "transcript", "label", "rationale"}:
                        fields[f"{path.name}:{klass.name}.{name}"] = ast.unparse(node.annotation)
    assert fields["models.py:Utterance.text"] == "UntrustedText"
    # Three of these exist at least — the utterance, the projected transcript and the
    # candidate label — so an empty walk cannot pass this.
    assert len(fields) >= 3, fields
    for where, annotation in fields.items():
        assert "str" not in annotation.replace("UntrustedText", ""), f"{where}: {annotation}"


def test_core_listen_imports_nothing_from_apps() -> None:
    """Dependencies point inward. A domain package that needs a route is missing a type."""
    forbidden = ("apps", "devices", "transport", "ai")
    offences: list[str] = []
    for path, tree in parsed(LISTEN):
        for name in imported_roots(tree):
            if name in forbidden:
                offences.append(f"{path}: {name}")
    assert offences == []
    # The walk sees imports at all: `core.do` is reached from more than one module here.
    reaching_core = {path.name for path, tree in parsed(LISTEN) if "core" in imported_roots(tree)}
    assert len(reaching_core) >= 5, reaching_core


def test_the_stage_3_process_gate_is_still_held() -> None:
    """Stage 4 gives the desk a voice, not the ability to launch anything.

    Amended by Stage 10 rather than deleted, and the scope is the point: **the SOP group** still
    declares no `process_launch`, and a spoken instruction therefore still cannot start a process
    on its own. Stage 10 opened the gate deliberately, in exactly one skill
    (`computer.launch_app`), behind a fixed argv, a per-session handle for an allow-list that is
    empty by default, and a package no industrial artefact contains —
    `tests/test_stage10_apps.py::test_the_process_gate_is_opened_by_exactly_one_named_skill` is
    where that count is asserted over every skill in the tree. If that ever reads more than one,
    this test is not the one that will notice.
    """
    registry = SkillRegistry()
    sop.register(registry)
    specs = registry.specs()
    # The SOP group is the only skill group Stage 4 added; if it registered nothing the
    # capability assertion below would be about an empty tuple.
    assert len(specs) == 5, registry.names()
    assert "sop.advance" in registry.names()
    for spec in specs:
        assert Capability.process_launch not in spec.capabilities, spec.name
        assert spec.capabilities, spec.name

    # And the Stage 3 assertion that states the rule for every skill is untouched.
    stage3 = (REPO / "tests" / "test_stage3_architecture.py").read_text(encoding="utf-8")
    assert "def test_nothing_in_core_do_can_run_a_shell_or_evaluate_a_string(" in stage3
