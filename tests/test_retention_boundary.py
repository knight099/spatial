"""Addendum §21 item 6, settled: **a memory's delete obligation cannot reach the pilot file.**

The question the spec left open reads: *"Whether a `MemoryBackend` delete obligation reaches the
pilot telemetry file, which by §13 has no delete path at all. Two subsystems with opposite
retention rules must not share one store."*

They do have opposite rules, and both are deliberate. `core.agent.memory.MemoryBackend` is the one
port in this repository that declares `delete`, because a memory is about a *person* and somebody
must be able to say "forget that" and have it be true. `core.telemetry.pilot.MetricsSink` has no
`delete`, `prune`, `clear` or `truncate` and opens its file `"a"`, because a pilot that could
quietly drop its worst shift would not be a measurement.

The answer is no, on four independent counts, and this file is where each one becomes falsifiable:

1. **Every key `MemoryStore` hands to `delete` is suffixed `.memory.json`.** The telemetry file is
   not a memory key, so `forget` cannot name it even if a future filesystem backend were rooted at
   the directory holding it. Asserted behaviourally, because that is the assertion a refactor
   breaks.
2. **The two modules do not import each other**, so neither retention rule can be reached from the
   side that holds the other.
3. **Nothing under `apps/` hands a `MemoryStore` a path.** There is exactly one construction site
   and its backend is `InMemoryMemories()`.
4. **`Settings` holds no memory path field at all**, so today there is no configuration under which
   the two could name one file. That set is pinned rather than merely observed: the day somebody
   adds a filesystem backend, this test is what tells them the one path it may not be given.

This file is not a stage gate. It spans Stage 6A's telemetry and Stage 9's memory, so no single
stage owns it, and it is named for the rule instead of for a number. `ast`, never grep — both
modules' docstrings name almost every forbidden thing in order to say why it is forbidden — and
every negative is paired with a positive over the *same* walk, so a mistyped name fails loudly
rather than passing vacuously.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.agent.memory import (
    Authorship,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
)
from core.config import settings
from core.telemetry.pilot import MetricsSink

REPO = Path(__file__).resolve().parent.parent
MEMORY_SOURCE = REPO / "core" / "agent" / "memory.py"
PILOT_SOURCE = REPO / "core" / "telemetry" / "pilot.py"
CONFIG_SOURCE = REPO / "core" / "config.py"
AGENT_RUNTIME_SOURCE = REPO / "apps" / "spatial_server" / "agent_runtime.py"

#: The name a telemetry file has on a desk that has turned telemetry on. Not a memory key.
TELEMETRY_KEY = "pilot-telemetry.jsonl"

#: Words that would give a store the power to forget. `MetricsSink` may hold none of them.
DELETE_SHAPED = frozenset({"delete", "prune", "clear", "truncate", "remove", "purge", "forget"})


class RecordingBackend:
    """A `MemoryBackend` that also holds a telemetry line, and remembers what was asked of it.

    This is the shared store §21 item 6 asks about, built on purpose so that "they cannot share
    one" is a claim about behaviour rather than about there being no such store to try it on.
    """

    def __init__(self) -> None:
        self.documents: dict[str, bytes] = {TELEMETRY_KEY: b'{"kind":"unit_started"}\n'}
        self.delete_keys: list[str] = []

    def read(self, key: str) -> bytes | None:
        return self.documents.get(key)

    def write(self, key: str, data: bytes) -> None:
        self.documents[key] = data

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.documents))

    def delete(self, key: str) -> bool:
        self.delete_keys.append(key)
        return self.documents.pop(key, None) is not None


def parsed(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def imported_modules(tree: ast.Module) -> set[str]:
    """Every module named by an import at *any* scope — a deferred import is still an import."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def class_methods(tree: ast.Module, class_name: str) -> set[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            }
    raise AssertionError(f"{class_name} is not defined where this test expects it")


def a_memory(record_id: str = "where-the-driver-lives") -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        kind=MemoryKind.spatial,
        text="The driver lives in the left tray.",
        authored_by=Authorship.operator,
        written_at_s=10.0,
    )


def test_forget_cannot_name_the_telemetry_file_even_in_a_shared_store() -> None:
    """Count 1, the one that matters: `forget` asks for a *memory key*, never a bare name.

    Deleting the `_key(...)` wrapper in `MemoryStore.forget` makes both halves fail — the
    telemetry line disappears and `existed` turns True — which is exactly the mutation §21 item 6
    is about.
    """
    backend = RecordingBackend()
    store = MemoryStore(backend)
    store.remember(a_memory())

    forgotten = store.forget(TELEMETRY_KEY, at_s=11.0)

    assert forgotten.existed is False
    assert backend.delete_keys == [f"{TELEMETRY_KEY}.memory.json"]
    assert TELEMETRY_KEY in backend.documents
    assert backend.documents[TELEMETRY_KEY] == b'{"kind":"unit_started"}\n'
    # Paired positive over the same store: a real memory in the same backend *does* go.
    assert store.forget("where-the-driver-lives", at_s=12.0).existed is True
    assert len(backend.delete_keys) == 2
    assert TELEMETRY_KEY in backend.documents


def test_the_store_reads_and_writes_only_its_own_key_namespace() -> None:
    """The other half of count 1: the suffix is the boundary, on the way in and on the way out.

    A telemetry line is *not* the interesting probe here — it fails `MemoryRecord` validation and
    would be swallowed by `all`'s `except ValueError` even with the suffix filter deleted, which is
    a test that passes by not running. So the foreign document below is a perfectly valid memory
    document stored under a name this store did not author: the only thing that hides it is the
    namespace, and dropping the filter surfaces it immediately.
    """
    backend = RecordingBackend()
    store = MemoryStore(backend)
    backend.write("strays.json", a_memory("somebody-elses-document").model_dump_json().encode())
    store.remember(a_memory())

    # In: a remembered record lands under the suffix, never at its bare id.
    assert "where-the-driver-lives.memory.json" in backend.names()
    assert "where-the-driver-lives" not in backend.names()
    # Out: three documents in the store, exactly one of them a memory of this desk's.
    assert len(backend.names()) == 3
    assert [record.id for record in store.all()] == ["where-the-driver-lives"]
    assert store.recall("driver") == store.all()


def test_the_two_stores_hold_opposite_retention_rules_and_neither_can_reach_the_other() -> None:
    """Counts 2 and the asymmetry itself, over one walk of both modules."""
    memory = parsed(MEMORY_SOURCE)
    pilot = parsed(PILOT_SOURCE)

    # The asymmetry, in both directions. A memory can be forgotten...
    assert "delete" in class_methods(memory, "MemoryBackend")
    assert "delete" in class_methods(memory, "InMemoryMemories")
    assert "forget" in class_methods(memory, "MemoryStore")
    # ...and a measurement cannot.
    sink = class_methods(pilot, "MetricsSink")
    assert sink & DELETE_SHAPED == set()
    # Paired positive: the walk really found the sink, and found the methods it does have.
    assert {"append", "extend", "read_all", "summarise"} <= sink
    assert not hasattr(MetricsSink, "delete")

    # Neither retention rule is reachable from the side holding the other.
    memory_imports = imported_modules(memory)
    pilot_imports = imported_modules(pilot)
    assert not any(name.startswith("core.telemetry") for name in memory_imports)
    assert not any(name.startswith("core.agent") for name in pilot_imports)
    # Paired positive: both walks found the imports each module does declare.
    assert "core.world.timeline" in memory_imports
    assert "core.telemetry.latency" in pilot_imports


def test_no_setting_can_point_a_memory_backend_at_the_telemetry_file() -> None:
    """Count 4: the pinned set. `Settings` has a telemetry path and no memory path.

    The empty set is pinned rather than looped over, because a loop over nothing is a test that
    passes by not running. When a filesystem `MemoryBackend` arrives it will need a path field, and
    this assertion is what says the one value it may not take.
    """
    tree = parsed(CONFIG_SOURCE)
    path_fields: dict[str, str] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and ast.unparse(node.annotation).replace(" ", "").startswith(("Path", "Path|"))
        ):
            path_fields[node.target.id] = ast.unparse(node.value) if node.value else ""

    # Paired positive: the walk found the telemetry path, so an empty memory set means something.
    assert "pilot_telemetry_path" in path_fields
    assert settings.pilot_telemetry_path == Path("configs/pilot-telemetry.jsonl")
    memory_paths = {name for name in path_fields if "memor" in name}
    assert memory_paths == set(), (
        f"{sorted(memory_paths)} is a new memory path setting. A `MemoryBackend` may be given any "
        f"path but `pilot_telemetry_path` — see §21 item 6 and this module's docstring."
    )
    # And whichever memory paths exist later, none may be the telemetry file. Applied to the union
    # so the rule survives the feature that will make the set above non-empty.
    for name in memory_paths:
        assert path_fields[name] != path_fields["pilot_telemetry_path"]


def test_the_one_memory_store_under_apps_is_given_no_path() -> None:
    """Count 3: one construction site, and its backend holds no file."""
    tree = parsed(AGENT_RUNTIME_SOURCE)
    constructions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "MemoryStore"
    ]
    assert len(constructions) == 1
    (built,) = constructions
    assert [ast.unparse(argument) for argument in built.args] == ["InMemoryMemories()"]
    assert all(
        "path" not in keyword.arg.lower()
        for keyword in built.keywords
        if keyword.arg is not None
    )
    # Paired positive: the site really is the default factory the runtime uses.
    assert "MemoryStore" in imported_modules(tree) or "core.agent.memory" in imported_modules(tree)
