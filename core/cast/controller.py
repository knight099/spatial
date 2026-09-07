"""Pane lifecycle: how often a window is grabbed, and what reaches the desk when it is.

The one owner of the `cast-` id namespace, written the way `core.guidance.controller` is written and
for the same reasons: it holds the panes, it writes only its own ids through `SceneStore.mutate`,
and it broadcasts through a Protocol because `core/` cannot import `apps/`.

Four decisions:

**Ten frames a second, counted in grabs.** The cap is enforced before the source is touched, not
after, so a loop calling `refresh` every frame at 30 Hz costs ten captures a second rather than
thirty encodes it then throws away. `refresh` takes `now_s`; nothing here reads a clock.

**A window that vanished closes its pane and says so.** `grab()` returning `None` removes the pane,
evicts its bytes and appends a notice naming the window. The alternative — leaving the last frame
up — is the worst outcome available: a still picture of a window that no longer exists, which the
operator will read as live and act on.

**An unchanged frame produces no scene op.** The store's hash is the address, so a static window
re-hashes to what the element already says and `_commit` finds nothing to write. That is what keeps
a cast pane off the transport when nothing is happening in it.

**Panes are capped at four.** Opening a fifth refuses with a plain sentence rather than closing
somebody's first pane to make room; which pane to lose is the operator's decision.

There is deliberately no `shell: ShellController` here, which the plan asked for. A pane owns its
own element ids and its own transform, and every other feature that draws on this desk reaches it
the same way — `SceneStore` plus a broadcaster. Routing pane frames through the shell would give
one rectangle two owners, and the shell would then hold a transform it cannot keep in step with a
grab it does not make. `PanelKind.cast` stays in `core.shell.providers.PENDING_KINDS` for the same
reason: a cast pane is not a panel's *content* today, and saying so is honest.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable
from typing import Protocol

from core.cast.pane import CAST_ID_PREFIX, MAX_PANES, CastPane, TooManyPanes, pane_element
from core.cast.source import CaptureSource, source_label
from core.cast.store import PaneImageStore
from core.cast.window import WindowBackedSource
from core.surface.diff import AddOp, RemoveOp, SceneOp, UpdateOp
from core.surface.scene import RectMM, SceneElement
from core.surface.store import SceneStore

logger = logging.getLogger(__name__)

#: Frames a second, per pane. Ten is the plan's number: a projected window is for reading and
#: pointing at, not for watching video, and thirty would spend the transport budget on the
#: difference between the two.
MAX_FPS = 10.0

#: How many notices are kept. Bounded for the reason `Timeline` is bounded — an append-only list
#: of strings on a long-running desk is an unbounded store by another name.
MAX_NOTICES = 8


class UnknownSource(LookupError):
    """No capture source with that id was given to this controller."""


class SceneBroadcaster(Protocol):
    """Push what the scene store now holds. `SurfaceHub` satisfies it structurally."""

    async def broadcast(self) -> None: ...


class CastController:
    """Every open pane, when each was last grabbed, and what the desk is showing of it."""

    def __init__(
        self,
        sources: Iterable[CaptureSource],
        store: PaneImageStore,
        scene: SceneStore,
        hub: SceneBroadcaster | None = None,
        *,
        max_fps: float = MAX_FPS,
        max_panes: int = MAX_PANES,
    ) -> None:
        if max_fps <= 0.0:
            raise ValueError("a pane refreshed zero times a second is a screenshot")
        self._sources: dict[str, CaptureSource] = {source.id: source for source in sources}
        self._store = store
        self._scene = scene
        self._hub = hub
        self._min_interval_s = 1.0 / max_fps
        self._max_panes = max_panes
        self._panes: dict[str, CastPane] = {}
        self._grabbed_at_s: dict[str, float] = {}
        self._notices: deque[str] = deque(maxlen=MAX_NOTICES)
        self.grabs = 0
        self.broadcasts = 0

    # --- reading ---------------------------------------------------------------

    @property
    def panes(self) -> tuple[CastPane, ...]:
        return tuple(self._panes.values())

    @property
    def notices(self) -> tuple[str, ...]:
        return tuple(self._notices)

    def pane(self, pane_id: str) -> CastPane | None:
        return self._panes.get(pane_id)

    def sources(self) -> tuple[str, ...]:
        return tuple(self._sources)

    def source(self, source_id: str) -> CaptureSource | None:
        """One open source, by id. A read: the caller may grab, and nothing here schedules it."""
        return self._sources.get(source_id)

    # --- writing ---------------------------------------------------------------

    async def open(self, source_id: str, bounds_mm: RectMM) -> CastPane:
        """Put one host window on the desk. Its first frame is grabbed here, so it is never blank."""
        source = self._sources.get(source_id)
        if source is None:
            raise UnknownSource(f"no capture source called {source_id!r} was given to this desk")
        if len(self._panes) >= self._max_panes:
            raise TooManyPanes(
                f"this desk already shows {self._max_panes} cast panes, which is as many as fit "
                f"legibly; close one before opening {source_label(source)!r}"
            )
        pane = CastPane(
            id=f"pane-{len(self._panes) + 1}-{source_id}",
            source_id=source_id,
            title=source.title,
            bounds_mm=bounds_mm,
            source_size_px=source.size_px,
            # Structurally, so the port stays about pixels: a display-backed source has no window
            # to name and leaves this empty. See `core.cast.window.WindowBackedSource`.
            window_handle=source.window_handle if isinstance(source, WindowBackedSource) else "",
        )
        self._panes[pane.id] = pane
        await self._grab_one(pane, 0.0, force=True)
        return self._panes[pane.id]

    async def close(self, pane_id: str) -> None:
        if self._panes.pop(pane_id, None) is None:
            return
        self._grabbed_at_s.pop(pane_id, None)
        self._store.evict(pane_id)
        await self._draw()

    async def move(self, pane_id: str, bounds_mm: RectMM) -> CastPane | None:
        """Move or resize a pane. The transform travels with it, so a touch cannot use a stale one."""
        pane = self._panes.get(pane_id)
        if pane is None:
            return None
        moved = pane.placed(bounds_mm)
        self._panes[pane_id] = moved
        # Grabbed again rather than rescaling the frame we have: the store's target size changed
        # with the pane, and a frame stored for the old size would be soft or oversized.
        await self._grab_one(moved, self._grabbed_at_s.get(pane_id, 0.0), force=True)
        return self._panes[pane_id]

    async def refresh(self, now_s: float) -> tuple[CastPane, ...]:
        """Grab whichever panes are due, store what changed, and redraw if anything did."""
        for pane in tuple(self._panes.values()):
            last = self._grabbed_at_s.get(pane.id)
            if last is not None and now_s - last < self._min_interval_s:
                continue
            await self._grab_one(pane, now_s, force=False)
        return self.panes

    # --- internals -------------------------------------------------------------

    async def _grab_one(self, pane: CastPane, now_s: float, *, force: bool) -> None:
        source = self._sources.get(pane.source_id)
        if source is None:  # pragma: no cover - a pane cannot outlive its source's registration
            return
        self._grabbed_at_s[pane.id] = now_s
        frame = source.grab()
        self.grabs += 1
        if frame is None:
            await self._vanished(pane)
            return
        content_hash = self._store.put(pane.id, frame, pane.projected_size_px)
        if content_hash == pane.content_hash and not force:
            return
        self._panes[pane.id] = pane.showing(content_hash)
        await self._draw()

    async def _vanished(self, pane: CastPane) -> None:
        """The window closed. The pane goes, and the desk is told which window it was."""
        self._panes.pop(pane.id, None)
        self._grabbed_at_s.pop(pane.id, None)
        self._store.evict(pane.id)
        self._notices.append(
            f"{pane.label} has closed, so its pane is no longer on the desk."
        )
        logger.info("cast: source %s vanished, pane %s closed", pane.source_id, pane.id)
        await self._draw()

    async def _draw(self) -> None:
        if self._commit() and self._hub is not None:
            self.broadcasts += 1
            await self._hub.broadcast()

    def _commit(self) -> bool:
        """Write only the `cast-` namespace. Returns whether anything changed."""
        showing = {
            element.id: element
            for element in self._scene.scene.elements
            if element.id.startswith(CAST_ID_PREFIX)
        }
        wanted: dict[str, SceneElement] = {}
        for pane in self._panes.values():
            element = pane_element(pane)
            wanted[element.id] = element
        ops: list[SceneOp] = [
            RemoveOp(id=element_id) for element_id in showing if element_id not in wanted
        ]
        for element_id, element in wanted.items():
            previous = showing.get(element_id)
            if previous is None:
                ops.append(AddOp(element=element))
            elif previous != element:
                ops.append(UpdateOp(element=element))
        return bool(self._scene.mutate(*ops).ops)


def pane_at(panes: Iterable[CastPane], point_mm: tuple[float, float]) -> CastPane | None:
    """Which pane a desk point is over. `None` when it is over none of them.

    Walked in reverse, so the most recently opened pane wins an overlap: every pane sits at the
    same `CAST_Z`, so there is no depth to compare, and the newest is the one the operator was
    looking at when they reached out.
    """
    for pane in reversed(tuple(panes)):
        if pane.contains(point_mm):
            return pane
    return None


__all__ = [
    "MAX_FPS",
    "MAX_NOTICES",
    "CastController",
    "SceneBroadcaster",
    "TooManyPanes",
    "UnknownSource",
    "pane_at",
]
