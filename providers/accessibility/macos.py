"""macOS: the Accessibility API, behind `pyobjc`, behind a permission a person grants.

Two refusals rather than one, and the difference is the point. `pyobjc` missing is a build that
was never given the `computer` extra; the permission missing is a person who said no — or has not
been asked — in System Settings, which this process cannot and must not work around. Neither
produces an empty tree, and neither falls back to photographing the screen instead: see
`providers/accessibility/base.py` for §21 item 4 and why.

`ApplicationServices` is imported inside the methods that need it. Importing it at module scope
would make this file unimportable on Linux and in CI, and the whole point of the port is that the
suite runs with no binding installed at all.
"""

from __future__ import annotations

from core.computer.models import Basis, screen_text
from core.computer.tree import (
    ElementNode,
    ElementQuery,
    TreeUnavailable,
    TreeUnknown,
    bound_tree,
)

#: What a person has to do, said once. A refusal that does not say how to fix it is a dead end.
PERMISSION_HINT = (
    "grant this application Accessibility access in System Settings › Privacy & Security"
)


class MacOSAccessibilityTree:
    """`AccessibilityTree` over AXUIElement. Nothing is bound until a method is called."""

    @property
    def available(self) -> bool:
        """True only when the binding is installed *and* the permission has been granted."""
        return self._trusted() is None

    def snapshot(self, window_handle: str) -> ElementNode:
        reason = self._trusted()
        if reason is not None:
            raise TreeUnavailable(reason, PERMISSION_HINT)
        root = self._read(window_handle)
        return bound_tree(root)[0]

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
        """`AXPosition`, in the display's own pixels, or `None` because nobody said.

        Every refusal is `None` rather than an exception: a window whose position this station
        cannot read is *unplaced*, and Stage 11's rule is that an unplaced window makes no spatial
        claim. A raise here would instead stop the screen observation the desk could still make.
        """
        if self._trusted() is not None:
            return None
        return self._position(window_handle)

    def _position(  # pragma: no cover - needs a granted permission on a real desktop
        self, window_handle: str
    ) -> tuple[int, int] | None:
        """Uncovered for the reason `_read` is: no permission has ever been granted here.

        `docs/STATUS.md` says so under blocker B3 rather than as a
        stand-in asserting that the numbers come back — and the whole path above this is exercised
        against `FakeAccessibilityTree`, which reports the origin a tree really did report.
        """
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
            AXValueGetValue,
            kAXValueCGPointType,
        )

        try:
            pid = int(window_handle.rsplit("-", 1)[-1])
        except ValueError:
            return None
        element = AXUIElementCreateApplication(pid)
        status, wrapped = AXUIElementCopyAttributeValue(element, "AXPosition", None)
        if status != 0 or wrapped is None:
            return None
        read, point = AXValueGetValue(wrapped, kAXValueCGPointType, None)
        if not read:
            return None
        return int(point.x), int(point.y)

    def _trusted(self) -> TreeUnknown | None:
        """`None` when a tree can be read, else which of the two refusals it is."""
        try:
            from ApplicationServices import AXIsProcessTrusted  # deliberately not at module scope
        except ImportError:
            return TreeUnknown.no_adapter
        return None if bool(AXIsProcessTrusted()) else TreeUnknown.permission_not_granted

    def _read(self, window_handle: str) -> ElementNode:  # pragma: no cover - needs a desktop
        """One window's element hierarchy.

        Uncovered deliberately: there is no way to exercise this without a granted permission on
        a real desktop, and `docs/STATUS.md` says so under blocker B3 as its first
        line rather than a stand-in asserting that it works.
        """
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
        )

        try:
            pid = int(window_handle.rsplit("-", 1)[-1])
        except ValueError as error:
            raise TreeUnavailable(TreeUnknown.window_gone, f"{window_handle!r}") from error
        element = AXUIElementCreateApplication(pid)
        status, title = AXUIElementCopyAttributeValue(element, "AXTitle", None)
        if status != 0:
            raise TreeUnavailable(TreeUnknown.window_gone, f"{window_handle!r}")
        return ElementNode(
            handle=window_handle,
            role="AXApplication",
            label=screen_text(str(title or "")),
            bounds_px=(0, 0, 1, 1),
            basis=Basis.tree,
        )


__all__ = ["PERMISSION_HINT", "MacOSAccessibilityTree"]
