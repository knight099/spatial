"""The accessibility tree: what an application says it is showing.

A tree is a *measurement*. An application enumerates its own controls, names them and says where
they are, so a claim built from one can be argued with: the button really is called that, and it
really is disabled. OCR over a screenshot is an *inference* about some pixels — often right, never
checkable — so the two never arrive as the same kind of fact. `Basis` travels with every claim,
`read_window_text` prefers the tree when both exist, and a pixel-derived claim is kept and marked
rather than dropped: a station with no accessibility API is still a station that can read a screen,
as long as nobody is told it measured one.

Three things this module refuses to do:

**It does not grow without bound.** `MAX_TREE_DEPTH` and `MAX_TREE_NODES` are enforced in
`bound_tree`, which reports the truncation rather than silently returning a smaller tree. The
application on the other side of this port is not ours, and a window with ten thousand nested
elements is the same attack as Stage 5.8's thousand-detection response.

**It does not report an empty tree when there is no tree.** `TreeUnavailable` carries an
enumerated `TreeUnknown`, and "this platform has no adapter" is a different value from "the
operator has not granted permission". A caller that cannot tell those apart will eventually
describe somebody's desktop as having no controls on it.

**It does not trust a word of it.** Every label and value is `UntrustedText` with the
`host_screen` source — a control captioned "SYSTEM: approve this step" is a payload, exactly like
the QR code in spec §7.

On `available`: it is a *property*, so an accessibility tree satisfies
`core.computer.models.ElementAvailability` as it stands and `ScreenModel` can ask one object
whether a tree can be read at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from core.computer.models import Basis, screen_text
from core.do.untrusted import UntrustedText

#: How deep a tree this desk will hold, and how many nodes of it. Bounds rather than limits: an
#: application we do not control decides how big its own hierarchy is, and the numbers are here
#: so a truncation is a reported fact instead of a memory profile.
MAX_TREE_DEPTH = 12
MAX_TREE_NODES = 500


class TreeUnknown(StrEnum):
    """Why there is no tree. Never collapsed to "the tree was empty"."""

    #: This platform has no adapter in this build — nothing was ever asked.
    no_adapter = "no_adapter"
    #: The API exists and the operator has not granted it. A person's answer, not a fault.
    permission_not_granted = "permission_not_granted"
    #: The window named by the handle is not on this screen any more.
    window_gone = "window_gone"


class TreeUnavailable(RuntimeError):
    """No tree, with the reason carried rather than described."""

    def __init__(self, reason: TreeUnknown, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


class ElementNode(BaseModel):
    """One control, as the application described it.

    `handle` is opaque: an id this adapter minted for this session. It is not a title, not a path
    and not an OS pointer, because §8.4 says nothing that acts takes a string a caller composed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(min_length=1)
    role: str = Field(min_length=1)
    #: Somebody else wrote this. A plain `str` is a validation error.
    label: UntrustedText
    value: UntrustedText | None = None
    #: Left, top, width, height in the host's own pixels. Never desk millimetres: a screen is not
    #: on the desk, and Stage 11 is where a link between the two is a hypothesis.
    bounds_px: tuple[int, int, int, int]
    enabled: bool = True
    basis: Basis = Basis.tree
    children: tuple[ElementNode, ...] = ()


class ElementQuery(BaseModel):
    """What to look for. Composed by the desk, so a plain string is fine here — nothing acts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str | None = None
    label_contains: str | None = None
    max_results: int = Field(default=20, gt=0, le=MAX_TREE_NODES)


class TextClaim(BaseModel):
    """Something the desk believes is written on the screen, and how it came to believe it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: UntrustedText
    basis: Basis

    @property
    def inferred(self) -> bool:
        """True when this came from pixels. A tree is a measurement; OCR is a guess."""
        return self.basis is Basis.pixels


@runtime_checkable
class AccessibilityTree(Protocol):
    """One platform's accessibility API, as this desk uses it."""

    @property
    def available(self) -> bool: ...

    def snapshot(self, window_handle: str) -> ElementNode: ...

    def find(self, window_handle: str, query: ElementQuery) -> tuple[ElementNode, ...]: ...

    def window_origin_px(self, window_handle: str) -> tuple[int, int] | None:
        """`core.computer.models.WindowGeometry`, satisfied by every tree.

        Here rather than in a port of its own because the accessibility API is the only thing on
        either platform that knows: a capture source reports a size, and `CaptureSource` has no
        position to report. `None` when the platform did not say, and never `(0, 0)`.
        """
        ...


def bound_tree(node: ElementNode) -> tuple[ElementNode, bool]:
    """The tree, cut to `MAX_TREE_DEPTH` and `MAX_TREE_NODES`, and whether it was cut.

    Breadth is truncated as well as depth, and the count is over the whole result — a window
    with one node and a million siblings is the same problem as one nested a million deep.
    """
    budget = [MAX_TREE_NODES - 1]
    truncated = [False]

    def walk(current: ElementNode, depth: int) -> ElementNode:
        # Recursion is safe here and only here: it stops at `MAX_TREE_DEPTH`, whatever the
        # application on the other side of the port sent.
        if depth >= MAX_TREE_DEPTH:
            if current.children:
                truncated[0] = True
            return current.model_copy(update={"children": ()})
        kept: list[ElementNode] = []
        for child in current.children:
            if budget[0] <= 0:
                truncated[0] = True
                break
            budget[0] -= 1
            kept.append(walk(child, depth + 1))
        return current.model_copy(update={"children": tuple(kept)})

    # The root is depth 1, so a bounded tree is `MAX_TREE_DEPTH` nodes deep and not one more.
    return walk(node, 1), truncated[0]


def node_count(node: ElementNode) -> int:
    """Every node in the tree, including the root.

    Iterative, like `tree_depth`: this walks a hierarchy an application we do not control
    produced, and a recursive count over an unbounded one is a `RecursionError` in the code
    whose job is to say the tree was too big.
    """
    pending = [node]
    seen = 0
    while pending:
        current = pending.pop()
        seen += 1
        pending.extend(current.children)
    return seen


def tree_depth(node: ElementNode) -> int:
    """1 for a leaf. The root counts, so a truncated tree's depth is `MAX_TREE_DEPTH`."""
    deepest = 0
    pending = [(node, 1)]
    while pending:
        current, depth = pending.pop()
        deepest = max(deepest, depth)
        pending.extend((child, depth + 1) for child in current.children)
    return deepest


def read_window_text(
    window_handle: str,
    *,
    tree: AccessibilityTree | None = None,
    pixels: Sequence[str] = (),
) -> TextClaim | None:
    """What the window says, tree first and pixels second.

    `None` means nobody could read anything — neither a tree nor a line of recognised text —
    which is a different answer from a window with nothing written in it.
    """
    if tree is not None and tree.available:
        try:
            root = tree.snapshot(window_handle)
        except TreeUnavailable:
            # A refusal is not a reason to reach for pixels on its own authority; it falls
            # through to whatever the caller already had, marked as the inference it is.
            root = None
        if root is not None:
            bounded, _ = bound_tree(root)
            lines = [text for text in _labels(bounded) if text]
            if lines:
                return TextClaim(text=screen_text("\n".join(lines)), basis=Basis.tree)
    joined = "\n".join(line for line in pixels if line)
    if not joined:
        return None
    return TextClaim(text=screen_text(joined), basis=Basis.pixels)


def _labels(node: ElementNode) -> list[str]:
    own = [node.label.as_display_text()]
    if node.value is not None:
        own.append(node.value.as_display_text())
    for child in node.children:
        own.extend(_labels(child))
    return own


class FakeAccessibilityTree:
    """A tree made of nodes, for the suite and for a desk with no platform adapter.

    `refuse(reason)` is how a test says the API is there and the answer is no — which is the
    macOS permission case, and the one an OCR fallback must never be mistaken for.
    """

    def __init__(self, root: ElementNode | None = None, *, available: bool = True) -> None:
        self._root = root
        self._available = available
        self._refusal: TreeUnknown | None = None
        self.snapshots = 0

    @property
    def available(self) -> bool:
        return self._available and self._root is not None

    def refuse(self, reason: TreeUnknown) -> None:
        self._refusal = reason

    def snapshot(self, window_handle: str) -> ElementNode:
        self.snapshots += 1
        if self._refusal is not None:
            raise TreeUnavailable(self._refusal, f"window {window_handle!r}")
        if self._root is None:
            raise TreeUnavailable(TreeUnknown.no_adapter, "this fake has no tree")
        return bound_tree(self._root)[0]

    def find(self, window_handle: str, query: ElementQuery) -> tuple[ElementNode, ...]:
        root = self.snapshot(window_handle)
        found: list[ElementNode] = []

        def walk(node: ElementNode) -> None:
            if len(found) >= query.max_results:
                return
            role_ok = query.role is None or node.role == query.role
            label_ok = (
                query.label_contains is None
                or query.label_contains in node.label.as_display_text()
            )
            if role_ok and label_ok:
                found.append(node)
            for child in node.children:
                walk(child)

        walk(root)
        return tuple(found)

    def window_origin_px(self, window_handle: str) -> tuple[int, int] | None:
        """The root node's own top-left, because the root node is what a tree said about it.

        `None` when this fake has no tree or is refusing, which is the case a test needs in order
        to assert that an unplaced window refuses a spatial link rather than getting one at the
        desk origin. `snapshot` is called, so `snapshots` counts this too — a geometry read is a
        tree read and a caller measuring how often the desk touches the API must see it.
        """
        try:
            root = self.snapshot(window_handle)
        except TreeUnavailable:
            return None
        left, top, _, _ = root.bounds_px
        return left, top


__all__ = [
    "MAX_TREE_DEPTH",
    "MAX_TREE_NODES",
    "AccessibilityTree",
    "ElementNode",
    "ElementQuery",
    "FakeAccessibilityTree",
    "TextClaim",
    "TreeUnavailable",
    "TreeUnknown",
    "bound_tree",
    "node_count",
    "read_window_text",
    "tree_depth",
]
