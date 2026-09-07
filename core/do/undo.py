"""The undo journal.

A reversal is expressed as *another registered skill request*, never as a stored
callable. That is the whole design: a closure captured at execution time would hold
a broker, a handle and a session, and would keep working after the session ended and
after the licence narrowed — a second execution path with no policy engine in front
of it. A skill request goes back through the gateway and is authorised again like
anything else.

The journal is bounded three ways: by depth, by a five-minute window, and by
session. An entry is marked `undone` before its reversal runs, so a reversal that
fails cannot be retried into a double-undo.

There is intentionally no import of `Callable`, `functools.partial` or `pickle` in
this module; `test_no_reversal_stores_a_callable_or_a_path` greps for them.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr

UNDO_DEPTH = 20
UNDO_WINDOW_S = 300.0
_ENTRY_BYTES = 8


class NothingToUndo(RuntimeError):
    """No entry in this session's window is still undoable."""


class Reversal(BaseModel):
    """How to undo one action: a skill and scalar arguments. Nothing else fits."""

    model_config = ConfigDict(frozen=True)

    skill: str
    arguments: Mapping[str, StrictStr | StrictBool | StrictInt | StrictFloat] = {}
    label: str = ""


class UndoEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    entry_id: str
    session_id: str
    skill: str
    reversal: Reversal
    at_s: float
    undone: bool = False


class UndoJournal:
    """Session-scoped, depth-bounded, time-bounded history of reversible actions."""

    def __init__(self, *, depth: int = UNDO_DEPTH, window_s: float = UNDO_WINDOW_S) -> None:
        if depth <= 0 or window_s <= 0.0:
            raise ValueError("Undo depth and window must be positive")
        self._depth = depth
        self._window_s = window_s
        self._entries: list[UndoEntry] = []

    def record(self, session_id: str, skill: str, reversal: Reversal, now_s: float) -> UndoEntry:
        entry = UndoEntry(
            entry_id=secrets.token_urlsafe(_ENTRY_BYTES),
            session_id=session_id,
            skill=skill,
            reversal=reversal,
            at_s=now_s,
        )
        self._entries.append(entry)
        self._prune(session_id)
        return entry

    def peek(self, session_id: str, now_s: float) -> UndoEntry | None:
        for entry in reversed(self._entries):
            if self._undoable(entry, session_id, now_s):
                return entry
        return None

    def pop(self, session_id: str, now_s: float) -> UndoEntry:
        for index in range(len(self._entries) - 1, -1, -1):
            entry = self._entries[index]
            if self._undoable(entry, session_id, now_s):
                # Marked before the reversal runs, not after: a reversal that raises
                # must not leave an entry a second undo would try again.
                self._entries[index] = entry.model_copy(update={"undone": True})
                return self._entries[index]
        raise NothingToUndo("There is nothing recent left to undo.")

    def depth(self, session_id: str) -> int:
        return sum(1 for entry in self._entries if entry.session_id == session_id)

    def forget(self, session_id: str) -> None:
        self._entries = [entry for entry in self._entries if entry.session_id != session_id]

    def _undoable(self, entry: UndoEntry, session_id: str, now_s: float) -> bool:
        return (
            entry.session_id == session_id
            and not entry.undone
            and now_s - entry.at_s <= self._window_s
        )

    def _prune(self, session_id: str) -> None:
        for_session = [entry for entry in self._entries if entry.session_id == session_id]
        excess = len(for_session) - self._depth
        if excess <= 0:
            return
        dropped = {entry.entry_id for entry in for_session[:excess]}
        self._entries = [entry for entry in self._entries if entry.entry_id not in dropped]
