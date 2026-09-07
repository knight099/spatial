"""Stage 10 Task 3 — the accessibility tree, and what a station does without one.

The traps this file is written against:

- **"No tree" reading as "an empty screen".** Every refusal is asserted by its enumerated reason
  *and* by the paired positive that the same code path really does produce a tree, so a walk that
  found nothing cannot satisfy the negative.
- **A bound that is never reached.** The truncation test builds a tree an order of magnitude past
  both bounds and asserts the depth and the node count *exactly*, plus the reported flag — an
  assertion like `depth <= MAX_TREE_DEPTH` passes on a tree that was never built.
- **Prose as proof.** The no-import-at-module-scope test parses both adapters with `ast`; their
  docstrings name `pyobjc` and `pyatspi` in order to say they are deferred.
- **A platform this machine is not.** Nothing here needs macOS or Linux: `build_tree` is asked
  about an invented platform, and each adapter's refusal is exercised through its own predicate.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.computer.models import Basis, screen_text
from core.computer.tree import (
    MAX_TREE_DEPTH,
    MAX_TREE_NODES,
    AccessibilityTree,
    ElementNode,
    ElementQuery,
    FakeAccessibilityTree,
    TreeUnavailable,
    TreeUnknown,
    bound_tree,
    node_count,
    read_window_text,
    tree_depth,
)
from providers.accessibility.atspi import AtSpiAccessibilityTree
from providers.accessibility.base import ACCESSIBILITY_EXTRA, build_tree
from providers.accessibility.macos import MacOSAccessibilityTree
from providers.ocr.typed import ScreenTextRead

REPO = Path(__file__).resolve().parent.parent
ADAPTERS = {
    name: ast.parse((REPO / "providers" / "accessibility" / name).read_text(encoding="utf-8"))
    for name in ("macos.py", "atspi.py", "base.py")
}

WINDOW = "win-7"


def node(label: str, *, role: str = "AXButton", children: tuple[ElementNode, ...] = ()) -> ElementNode:
    return ElementNode(
        handle=f"node-{label}",
        role=role,
        label=screen_text(label),
        bounds_px=(0, 0, 10, 10),
        children=children,
    )


def chain(depth: int) -> ElementNode:
    """A tree `depth` nodes deep and one node wide."""
    current = node("leaf")
    for index in range(depth - 1):
        current = node(f"level-{index}", children=(current,))
    return current


def test_the_tree_wins_when_both_exist() -> None:
    """A measurement beats an inference, and the inference is marked rather than dropped."""
    tree = FakeAccessibilityTree(node("Save", children=(node("Cancel"),)))
    claim = read_window_text(WINDOW, tree=tree, pixels=("Save", "Cancel"))
    assert claim is not None
    assert claim.basis is Basis.tree
    assert claim.inferred is False
    assert claim.text.as_display_text() == "Save\nCancel"
    assert tree.snapshots == 1

    # Paired positive: with no tree, the same read keeps the pixel claim and marks it inferred.
    inferred = read_window_text(WINDOW, tree=FakeAccessibilityTree(available=False), pixels=("Save",))
    assert inferred is not None
    assert inferred.basis is Basis.pixels
    assert inferred.inferred is True
    assert inferred.text.as_display_text() == "Save"

    # A tree that is there and refuses falls back the same way — and the pixels are still marked.
    refusing = FakeAccessibilityTree(node("Save"))
    refusing.refuse(TreeUnknown.permission_not_granted)
    fell_back = read_window_text(WINDOW, tree=refusing, pixels=("Save",))
    assert fell_back is not None and fell_back.basis is Basis.pixels

    # And nothing to read at all is `None`, not an empty claim about an empty window.
    assert read_window_text(WINDOW) is None
    assert read_window_text(WINDOW, tree=FakeAccessibilityTree(available=False), pixels=()) is None


def test_a_platform_with_no_adapter_states_which_it_is() -> None:
    """Three reasons, three values, and not one of them is an empty tree."""
    with pytest.raises(TreeUnavailable) as raised:
        build_tree("plan9")
    assert raised.value.reason is TreeUnknown.no_adapter
    assert ACCESSIBILITY_EXTRA in str(raised.value)

    assert TreeUnknown.no_adapter != TreeUnknown.permission_not_granted
    assert len({TreeUnknown.no_adapter, TreeUnknown.permission_not_granted}) == 2

    # §21 item 4: on macOS an ungranted permission is a *refusal* carrying its own reason, never
    # an OCR substitute. Both halves are asserted through the adapter's own predicate.
    mac = MacOSAccessibilityTree()
    assert mac._trusted() in (None, TreeUnknown.no_adapter, TreeUnknown.permission_not_granted)
    if mac._trusted() is not None:
        with pytest.raises(TreeUnavailable) as mac_refusal:
            mac.snapshot(WINDOW)
        assert mac_refusal.value.reason is mac._trusted()
    linux = AtSpiAccessibilityTree()
    assert linux._reachable() in (
        None,
        TreeUnknown.no_adapter,
        TreeUnknown.permission_not_granted,
    )

    # Paired positive: `build_tree` really does return an adapter for a platform it knows, so the
    # refusal above is a statement about an unknown platform rather than a function that only
    # ever raises.
    for platform, expected in (("darwin", MacOSAccessibilityTree), ("linux2", AtSpiAccessibilityTree)):
        built = build_tree(platform)
        assert isinstance(built, expected)
        assert isinstance(built, AccessibilityTree)
        # Unavailable on this machine — no binding, no permission — and still not an empty tree.
        with pytest.raises(TreeUnavailable):
            built.snapshot(WINDOW)


def test_the_tree_is_bounded_in_depth_and_count() -> None:
    """A tree from an application we do not control is cut, exactly, and the cut is reported."""
    assert MAX_TREE_DEPTH == 12
    assert MAX_TREE_NODES == 500

    deep = chain(10_000)
    assert tree_depth(deep) == 10_000
    bounded, truncated = bound_tree(deep)
    assert truncated is True
    assert tree_depth(bounded) == MAX_TREE_DEPTH
    assert node_count(bounded) == MAX_TREE_DEPTH

    wide = node("root", children=tuple(node(f"child-{index}") for index in range(10_000)))
    cut, wide_truncated = bound_tree(wide)
    assert wide_truncated is True
    assert node_count(cut) == MAX_TREE_NODES

    # Paired positive: a small tree comes back whole and reports no truncation, so `truncated`
    # above is a measurement rather than a constant.
    small = chain(3)
    kept, untouched = bound_tree(small)
    assert untouched is False
    assert node_count(kept) == 3 and tree_depth(kept) == 3
    assert kept == small

    # And the bound is enforced where a caller reads it, not only in the helper.
    served = FakeAccessibilityTree(deep).snapshot(WINDOW)
    assert tree_depth(served) == MAX_TREE_DEPTH
    with pytest.raises(ValueError):
        ElementQuery(max_results=MAX_TREE_NODES + 1)


def test_no_adapter_is_constructed_at_import() -> None:
    """`ast` over all three modules: no platform import and no call at module scope."""
    platform_packages = {"ApplicationServices", "pyatspi", "AppKit", "Quartz", "objc"}
    for name, tree in ADAPTERS.items():
        top_level_imports: set[str] = set()
        for statement in tree.body:
            if isinstance(statement, ast.ImportFrom) and statement.module is not None:
                top_level_imports.add(statement.module.split(".")[0])
            elif isinstance(statement, ast.Import):
                top_level_imports.update(alias.name.split(".")[0] for alias in statement.names)
        assert not (top_level_imports & platform_packages), (name, top_level_imports)
        calls = [
            ast.unparse(statement)
            for statement in tree.body
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        ]
        assert calls == [], (name, calls)
        # No adapter instance at module scope either — a constructor is a call too.
        assignments = [
            ast.unparse(statement)
            for statement in tree.body
            if isinstance(statement, ast.Assign)
            and any(isinstance(child, ast.Call) for child in ast.walk(statement.value))
        ]
        assert assignments == [], (name, assignments)

    # Paired positive over the same parse: the deferred imports really are there, inside
    # functions, so the module-scope assertion is about files that do import a platform package.
    deferred = {
        name: {
            child.module.split(".")[0]
            for child in ast.walk(tree)
            if isinstance(child, ast.ImportFrom) and child.module is not None
        }
        | {
            alias.name.split(".")[0]
            for child in ast.walk(tree)
            if isinstance(child, ast.Import)
            for alias in child.names
        }
        for name, tree in ADAPTERS.items()
    }
    assert "ApplicationServices" in deferred["macos.py"]
    assert "pyatspi" in deferred["atspi.py"]
    assert "providers" in deferred["base.py"]


def test_the_typed_ocr_result_has_nowhere_to_write_an_outcome() -> None:
    """The `LabelRead` precedent, restated for a screen."""
    fields = set(ScreenTextRead.model_fields)
    assert fields == {"text", "bounds_px", "confidence", "read_at_s", "basis"}
    for forbidden in ("outcome", "verdict", "passed", "ok", "pass", "result", "decision"):
        assert forbidden not in fields, forbidden
    annotations = {
        name: str(field.annotation) for name, field in ScreenTextRead.model_fields.items()
    }
    for text in annotations.values():
        assert "Outcome" not in text
        assert "Verdict" not in text
    assert "UntrustedText" in annotations["text"]

    # Paired positive: the type is constructible, carries its basis, and refuses to claim it
    # measured anything — a screen read is always an inference.
    read = ScreenTextRead(
        text=screen_text("Save"), bounds_px=(4, 5, 30, 12), confidence=0.8, read_at_s=1.0
    )
    assert read.basis is Basis.pixels
    with pytest.raises(ValueError):
        ScreenTextRead(
            text=screen_text("Save"),
            bounds_px=(0, 0, 1, 1),
            confidence=1.0,
            read_at_s=1.0,
            basis=Basis.tree,
        )
    # A confidence outside its bounds, and text from somewhere else, are both refused.
    with pytest.raises(ValueError):
        ScreenTextRead(
            text=screen_text("Save"), bounds_px=(0, 0, 1, 1), confidence=1.5, read_at_s=1.0
        )


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_every_string_from_a_tree_is_untrusted(depth: int) -> None:
    """At every depth: an f-string raises, a panel renders, and a plain `str` is refused."""
    root = chain(depth)
    assert tree_depth(root) == depth
    current = root
    for _ in range(depth - 1):
        current = current.children[0]
    with pytest.raises(TypeError):
        f"{current.label}"
    assert current.label.as_display_text() == "leaf"
    assert current.basis is Basis.tree

    with pytest.raises(ValueError):
        # The ignore asserts the *runtime* guard: mypy refuses this line as well, and pydantic
        # refusing it is the half that survives a caller nobody type-checked.
        ElementNode(handle="n", role="AXButton", label="leaf", bounds_px=(0, 0, 1, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ElementNode(
            handle="n",
            role="AXButton",
            label=screen_text("leaf"),
            value="typed",  # type: ignore[arg-type]
            bounds_px=(0, 0, 1, 1),
        )

    # And a query really does find that node, so the walk above is over a live tree.
    found = FakeAccessibilityTree(root).find(WINDOW, ElementQuery(label_contains="leaf"))
    assert len(found) == 1 and found[0].label.as_display_text() == "leaf"
