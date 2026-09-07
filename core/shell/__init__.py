"""The projected shell: panels on the desk, for the workshop and developer editions.

This package does not exist in the industrial edition. That is not a flag —
`core.editions.manifest.INDUSTRIAL` forbids `core.shell`, `scripts/build_edition.py` does not
copy it, and the artefact is re-scanned after the copy. A factory station cannot be talked
into growing a note pad, because there is nothing there to enable.

The shell is a layout manager over the Stage 0 scene, and it owns exactly one id namespace:
`shell-`. It never calls `SceneStore.set_scene` — the fast loop writes `pointer` into the same
scene thirty times a second and guidance owns `guidance-`, so the shell diffs its own prefix
and calls `mutate`, exactly as `core/guidance/controller.py` does.

Nothing here imports `ai`, `providers`, `core.verify` or `core.guidance`. The shell is not a
work-instruction system and must not become a second route into a verdict.
"""

from __future__ import annotations

from core.shell.models import (
    MAX_PANELS,
    MIN_PANEL_MM,
    Panel,
    PanelId,
    PanelKind,
    Setup,
    Workspace,
)

__all__ = [
    "MAX_PANELS",
    "MIN_PANEL_MM",
    "Panel",
    "PanelId",
    "PanelKind",
    "Setup",
    "Workspace",
]
