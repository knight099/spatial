"""The decision record. Append-only, one JSON object per line.

There is deliberately no method here that changes or removes a line. Not a
private one, not a "for tests" one: the class exposes `append` and `read_all` and
nothing else, and `test_audit_log_is_append_only` asserts that by name so a helpful
`clear()` added later fails the suite rather than the audit.

Both allowed and denied decisions are recorded. A log of failures only tells you
what was stopped; a log of successes only tells you what worked. Answering "what
happened at this desk" needs both.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path


class AuditLog:
    """One JSON object per line, flushed on every append."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def append(self, entry: Mapping[str, object]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            # `default=str` rather than a failure: an unserialisable value must not
            # be the reason a denial goes unrecorded.
            handle.write(json.dumps(dict(entry), sort_keys=True, default=str) + "\n")

    def read_all(self) -> tuple[dict[str, object], ...]:
        if not self._path.exists():
            return ()
        lines = self._path.read_text(encoding="utf-8").splitlines()
        return tuple(json.loads(line) for line in lines if line.strip())
