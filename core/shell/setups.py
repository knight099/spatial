"""Named setups: "morning setup" as a thing the desk can be asked for.

A setup is a **preference, not a command** (spec §4.7). It records what to open, how big, and
where the operator would like it — and recall asks Desk Sense afresh, on the desk as it is at
that moment. The desk a setup is recalled onto is not the desk it was saved from: the spot the
notes lived in yesterday may hold a torque wrench now.

Three decisions the obvious version gets wrong:

- **A panel that stated no preference is saved as stating none.** Writing down wherever the desk
  happened to put it would silently turn one of our own decisions into the operator's, and every
  later recall would report it as a relocation.

- **Recall keeps pinned panels.** A pin says "leave this alone", and a recall is not an exception
  to that. Everything unpinned is closed.

- **Saving over an existing name is refused unless the caller says `replace=True`.** The
  `shell.save_setup` skill is `consequential` for the same reason: overwriting a layout somebody
  arranged is a small, quiet data loss, and small quiet data losses are what stop people trusting
  a desk with anything.
"""

from __future__ import annotations

from core.shell.models import MAX_PANELS, Panel, Setup, Workspace
from core.shell.persistence import SetupRepository, setup_id
from core.shell.workspace import WorkspaceManager


class UnknownSetup(KeyError):
    """No setup is saved under that name."""


class SetupExists(RuntimeError):
    """A setup of that name is already saved, and the caller did not ask to replace it."""


class SetupTooLarge(RuntimeError):
    """Recalling this setup would need more panels than the desk may hold."""


class SetupManager:
    """Save, recall, list, delete and rename the named layouts.

    Holds no workspace: `recall` takes the current one and returns a new one, so a recall can be
    laid out and refused without anything having changed.
    """

    def __init__(self, repository: SetupRepository, *, max_panels: int = MAX_PANELS) -> None:
        self.repository = repository
        self.max_panels = max_panels

    def save(self, workspace: Workspace, name: str, now_s: float, *, replace: bool = False) -> Setup:
        """Record the current panels under `name`. Refuses to overwrite unless asked to."""
        identifier = setup_id(name)
        if not replace and self.repository.load_optional(identifier) is not None:
            raise SetupExists(f"a setup called {name!r} is already saved; replacing it is a choice")
        setup = Setup(
            id=identifier,
            name=name.strip(),
            panels=tuple(_as_saved(panel) for panel in workspace.visible_panels()),
            created_at_s=now_s,
        )
        self.repository.save(setup)
        return setup

    def recall(self, name: str, workspace: Workspace) -> Workspace:
        """Close everything unpinned, open the setup's panels, and state their preferences.

        No position is decided here. Every panel comes back with the size it was saved at and
        the origin the operator preferred, and `resolve_layout` is what asks the desk.
        """
        setup = self.get(name)
        kept = tuple(panel for panel in workspace.panels if panel.pinned)
        if len(kept) + len(setup.panels) > self.max_panels:
            raise SetupTooLarge(
                f"{setup.name!r} needs {len(setup.panels)} panels and {len(kept)} are pinned, "
                f"which is more than the {self.max_panels} this desk holds"
            )
        focused = workspace.focused
        if focused is not None and not any(
            panel.id == focused and panel.visible for panel in kept
        ):
            focused = None
        manager = WorkspaceManager(
            workspace.with_panels(kept, focused=focused), max_panels=self.max_panels
        )
        # In saved stacking order, so the panel that was on top is on top again — `open` raises
        # each new panel above the last.
        for panel in sorted(setup.panels, key=lambda item: item.z):
            manager.open(
                panel.kind,
                panel.title,
                preferred_origin_mm=panel.preferred_origin_mm,
                size_mm=panel.size_mm,
                config=dict(panel.config),
            )
        return manager.workspace

    def get(self, name: str) -> Setup:
        setup = self.repository.load_optional(setup_id(name))
        if setup is None:
            raise UnknownSetup(f"no setup called {name!r} is saved on this desk")
        return setup

    def list(self) -> tuple[Setup, ...]:
        return self.repository.all()

    def delete(self, name: str) -> None:
        if not self.repository.delete(setup_id(name)):
            raise UnknownSetup(f"no setup called {name!r} is saved on this desk")

    def rename(self, old: str, new: str) -> Setup:
        """The same panels under a new name. Refuses to land on a name already in use."""
        setup = self.get(old)
        identifier = setup_id(new)
        if identifier != setup.id and self.repository.load_optional(identifier) is not None:
            raise SetupExists(f"a setup called {new!r} is already saved")
        renamed = Setup(
            id=identifier,
            name=new.strip(),
            panels=setup.panels,
            created_at_s=setup.created_at_s,
        )
        self.repository.save(renamed)
        if identifier != setup.id:
            self.repository.delete(setup.id)
        return renamed


def _as_saved(panel: Panel) -> Panel:
    """The panel as a setup keeps it: kind, title, size, config, z — and its *stated* preference.

    `preferred_origin_mm` is carried across verbatim, `None` included. A `None` here means the
    operator never said where they wanted it, and that is still true tomorrow.
    """
    return panel.model_copy(update={"visible": True, "pinned": False})


__all__ = [
    "SetupExists",
    "SetupManager",
    "SetupTooLarge",
    "UnknownSetup",
]
