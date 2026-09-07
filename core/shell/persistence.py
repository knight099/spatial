"""JSON on disk for a workspace and for the named setups, in the shape the repositories here
have taken since `core/calibration/persistence.py`: a directory, `save`, `load`, `load_optional`.

Two decisions worth stating:

- **A file name is derived from a normalised id, never from what somebody typed.** A setup is
  addressed by `normalize(name)`, which is lowercase letters, digits and single spaces and
  nothing else, so no name an operator can say reaches the filesystem as a path component. A
  setup called "../../etc" normalises to "etc" and cannot climb out of the directory.

- **A workspace is written whole.** There is no per-panel file: the invariants that make
  hit-testing deterministic (unique ids, unique z, a focused panel that exists and is visible)
  are properties of the *workspace*, and half a workspace on disk could not satisfy them.
"""

from __future__ import annotations

from pathlib import Path

from core.listen.phrases import normalize
from core.shell.models import Setup, Workspace


class BadSetupName(ValueError):
    """A name with nothing left in it after normalisation cannot address a setup."""


def setup_id(name: str) -> str:
    """The id a spoken or typed name resolves to: `"Morning Setup."` → `"morning setup"`.

    Stage 4's `normalize` rather than a second normaliser, so a phrase and a saved setup agree
    about what one name is.
    """
    normalised = normalize(name)
    if not normalised:
        raise BadSetupName(f"{name!r} has no name in it once punctuation is taken away")
    return normalised


def _setup_file(directory: Path, identifier: str) -> Path:
    return directory / f"{identifier.replace(' ', '-')}.setup.json"


class WorkspaceRepository:
    """One JSON file per workspace, named by its id."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, workspace: Workspace) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(workspace.id)
        path.write_text(workspace.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, workspace_id: str) -> Workspace:
        return Workspace.model_validate_json(
            self._path(workspace_id).read_text(encoding="utf-8")
        )

    def load_optional(self, workspace_id: str) -> Workspace | None:
        path = self._path(workspace_id)
        return None if not path.exists() else self.load(workspace_id)

    def _path(self, workspace_id: str) -> Path:
        return self.directory / f"{workspace_id}.workspace.json"


class SetupRepository:
    """One JSON file per named setup, addressed by `setup_id`."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, setup: Setup) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = _setup_file(self.directory, setup.id)
        path.write_text(setup.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, identifier: str) -> Setup:
        path = _setup_file(self.directory, identifier)
        return Setup.model_validate_json(path.read_text(encoding="utf-8"))

    def load_optional(self, identifier: str) -> Setup | None:
        path = _setup_file(self.directory, identifier)
        return None if not path.exists() else self.load(identifier)

    def all(self) -> tuple[Setup, ...]:
        """Every setup on disk, by name, so a spoken list is in a stable order."""
        if not self.directory.is_dir():
            return ()
        setups = [
            Setup.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.directory.glob("*.setup.json"))
        ]
        return tuple(sorted(setups, key=lambda setup: setup.name.casefold()))

    def delete(self, identifier: str) -> bool:
        """`True` if a file went. A delete of something absent is not an error here — the
        manager is what knows whether the operator named a setup that exists."""
        path = _setup_file(self.directory, identifier)
        if not path.exists():
            return False
        path.unlink()
        return True


__all__ = [
    "BadSetupName",
    "SetupRepository",
    "WorkspaceRepository",
    "setup_id",
]
