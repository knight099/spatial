"""Linux: AT-SPI, behind `pyatspi`, behind a session bus.

The same two refusals as macOS and for the same reason: `pyatspi` missing is a build without the
`computer` extra, and a session with accessibility switched off (`toolkit-accessibility` false, or
no bus to talk to) is the platform's own answer of no. Neither is an empty tree.

`pyatspi` is imported inside the methods that need it — importing it at module scope would make
this file unimportable on macOS and in CI.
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

#: What a person has to do. Said once, and said in the refusal.
SESSION_HINT = "enable assistive technologies for this session (AT-SPI needs a session bus)"


class AtSpiAccessibilityTree:
    """`AccessibilityTree` over AT-SPI. Nothing is bound until a method is called."""

    @property
    def available(self) -> bool:
        return self._reachable() is None

    def snapshot(self, window_handle: str) -> ElementNode:
        reason = self._reachable()
        if reason is not None:
            raise TreeUnavailable(reason, SESSION_HINT)
        return bound_tree(self._read(window_handle))[0]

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
        """The application's component position in desktop coordinates, or `None`.

        Same shape as the macOS adapter's: a refusal is `None`, because an unplaced window is what
        refuses a spatial link, and a raise would stop an observation the desk could still make.
        """
        if self._reachable() is not None:
            return None
        return self._position(window_handle)

    def _position(  # pragma: no cover - needs a session bus
        self, window_handle: str
    ) -> tuple[int, int] | None:
        """Uncovered for the reason `_read` is: no session bus has ever been reached from here."""
        import pyatspi

        desktop = pyatspi.Registry.getDesktop(0)
        for application in desktop:
            if f"{application.name}-{application.get_process_id()}" != window_handle:
                continue
            try:
                component = application.queryComponent()
            except NotImplementedError:
                # An application that exposes no component exposes no position, which is a
                # window this desk cannot place rather than one at the origin.
                return None
            left, top = component.getPosition(pyatspi.DESKTOP_COORDS)
            return int(left), int(top)
        return None

    def _reachable(self) -> TreeUnknown | None:
        try:
            import pyatspi  # deliberately not at module scope
        except ImportError:
            return TreeUnknown.no_adapter
        try:
            desktop = pyatspi.Registry.getDesktop(0)
        except (RuntimeError, OSError):  # pragma: no cover - needs a session bus
            # A bus that is not there surfaces as a transport error from the binding, and the
            # answer is the same either way: the platform said no.
            return TreeUnknown.permission_not_granted
        return None if desktop is not None else TreeUnknown.permission_not_granted

    def _read(self, window_handle: str) -> ElementNode:  # pragma: no cover - needs a desktop
        """One application's element hierarchy.

        Uncovered deliberately, for the reason the macOS adapter's is: no session bus has ever
        been reached from this repository, and the carry-forward says so rather than a stand-in
        asserting that it works.
        """
        import pyatspi

        desktop = pyatspi.Registry.getDesktop(0)
        for application in desktop:
            if f"{application.name}-{application.get_process_id()}" != window_handle:
                continue
            return ElementNode(
                handle=window_handle,
                role=str(application.getRoleName()),
                label=screen_text(str(application.name or "")),
                bounds_px=(0, 0, 1, 1),
                basis=Basis.tree,
            )
        raise TreeUnavailable(TreeUnknown.window_gone, f"{window_handle!r}")


__all__ = ["SESSION_HINT", "AtSpiAccessibilityTree"]
