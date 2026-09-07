"""A read-only broker over the undo journal.

It exists so a skill can *describe* the next undo ("Undo: put the parts panel
back") without being able to perform one. Performing an undo re-enters the
gateway, and nothing a handler holds may re-enter the gateway.
"""

from __future__ import annotations

from core.do.tokens import Capability
from core.do.undo import UndoEntry, UndoJournal


class UndoBroker:
    """Peeks. Never pops: popping belongs to `DoGateway.undo`."""

    def __init__(self, journal: UndoJournal) -> None:
        self._journal = journal

    @property
    def name(self) -> str:
        return "undo"

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.surface_read})

    def peek(self, session_id: str, now_s: float) -> UndoEntry | None:
        return self._journal.peek(session_id, now_s)

    def depth(self, session_id: str) -> int:
        return self._journal.depth(session_id)

    def forget(self, session_id: str) -> None:
        self._journal.forget(session_id)
