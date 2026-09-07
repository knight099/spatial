"""The process broker: aliases, never commands.

An alias is registered once, with its complete argv fixed at registration. `launch`
takes the alias name and nothing else — no extra arguments, no working directory,
no environment. A skill cannot append `; rm -rf ~` to something it cannot append to,
and a model that asks for "run this command" has no parameter to put it in.

`subprocess.Popen` with a list, `shell=False` always. There is no code path here
that builds a string for a shell to parse.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from core.do.risk import RiskTier
from core.do.tokens import Capability


class UnknownAlias(KeyError):
    """Not a registered alias. Nothing was launched."""


class ProcessAlias(BaseModel):
    """A launchable thing, named once and frozen with its argv."""

    model_config = ConfigDict(frozen=True)

    name: str
    argv: tuple[str, ...]
    tier: RiskTier


class ProcessBroker:
    """Launches registered aliases and refuses everything else."""

    def __init__(self, aliases: Mapping[str, ProcessAlias]) -> None:
        for name, alias in aliases.items():
            if name != alias.name:
                raise ValueError(f"Alias {name!r} is registered under the wrong name")
            if not alias.argv:
                raise ValueError(f"Alias {name!r} has no argv")
        self._aliases = dict(aliases)
        self._launched: dict[str, list[int]] = {}

    @property
    def name(self) -> str:
        return "process"

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.process_launch})

    def aliases(self) -> tuple[str, ...]:
        return tuple(self._aliases)

    def describe(self, alias: str) -> ProcessAlias:
        found = self._aliases.get(alias)
        if found is None:
            raise UnknownAlias(alias)
        return found

    def launch(self, alias: str) -> int:
        """Start a registered alias and return its pid. No other parameter exists."""
        found = self._aliases.get(alias)
        if found is None:
            raise UnknownAlias(alias)
        process = subprocess.Popen(list(found.argv), shell=False)  # fixed argv
        self._launched.setdefault(alias, []).append(process.pid)
        return process.pid

    def forget(self, session_id: str) -> None:
        """Nothing is minted per session here; aliases are process-wide by design."""
        return

    def launched_pids(self, alias: str) -> tuple[int, ...]:
        return tuple(self._launched.get(alias, ()))
