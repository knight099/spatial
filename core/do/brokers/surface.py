"""The surface broker: the desk's panels, as handles.

This broker owns no panel state. `PanelHost` is a port, and the server implements
it over `PlanarSurfaceController`, which is already the single authority for what
is projected — a second list of panels here would be a second answer to "where is
the SOP panel", which is the one question this codebase insists has one answer.

Panels are addressed by handle rather than by id for the same reason files are: a
handle is minted per session, so a panel id learnt from a screenshot or guessed by
a model is not a key to anything.
"""

from __future__ import annotations

import secrets
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from core.do.tokens import Capability

_HANDLE_BYTES = 16


class UnknownPanel(KeyError):
    """This session has no handle for that panel."""


class PanelView(BaseModel):
    """What a skill may know about a panel."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    visible: bool
    bounds_m: tuple[float, float, float, float]


@runtime_checkable
class PanelHost(Protocol):
    """What the surface broker needs from whoever owns the projected scene."""

    def panels(self) -> tuple[PanelView, ...]: ...

    def set_visible(self, panel_id: str, visible: bool) -> bool: ...

    def set_position(self, panel_id: str, x_m: float, y_m: float) -> bool: ...


class SurfaceBroker:
    """Handles for the panels the desk is currently able to draw."""

    def __init__(self, host: PanelHost) -> None:
        self._host = host
        self._handles: dict[tuple[str, str], str] = {}

    @property
    def name(self) -> str:
        return "surface"

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.surface_read, Capability.surface_write})

    def surface(self, session_id: str) -> tuple[tuple[str, PanelView], ...]:
        """Every panel, each with a fresh handle for this session."""
        surfaced: list[tuple[str, PanelView]] = []
        for panel in self._host.panels():
            handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
            self._handles[(session_id, handle_id)] = panel.id
            surfaced.append((handle_id, panel))
        return tuple(surfaced)

    def view(self, session_id: str, handle_id: str) -> PanelView:
        panel_id = self._panel_id(session_id, handle_id)
        for panel in self._host.panels():
            if panel.id == panel_id:
                return panel
        # The panel went away between surfacing and use — the handle is stale, which
        # is the same answer as never having existed.
        raise UnknownPanel(handle_id)

    def set_visible(self, session_id: str, handle_id: str, visible: bool) -> PanelView:
        panel_id = self._panel_id(session_id, handle_id)
        if not self._host.set_visible(panel_id, visible):
            raise UnknownPanel(handle_id)
        return self.view(session_id, handle_id)

    def set_position(self, session_id: str, handle_id: str, x_m: float, y_m: float) -> PanelView:
        panel_id = self._panel_id(session_id, handle_id)
        if not self._host.set_position(panel_id, x_m, y_m):
            raise UnknownPanel(handle_id)
        return self.view(session_id, handle_id)

    def forget(self, session_id: str) -> None:
        for key in [key for key in self._handles if key[0] == session_id]:
            del self._handles[key]

    def handle_count(self, session_id: str) -> int:
        return sum(1 for key in self._handles if key[0] == session_id)

    def _panel_id(self, session_id: str, handle_id: str) -> str:
        panel_id = self._handles.get((session_id, handle_id))
        if panel_id is None:
            raise UnknownPanel(handle_id)
        return panel_id
