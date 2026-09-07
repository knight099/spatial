"""Brokers own the only handles to real resources.

A skill never receives a path, a file object, or a command string; it receives a
broker and an opaque handle id that the broker minted for its own session. That is
the whole security argument of this package: traversal is not filtered, it is
unrepresentable, because there is no parameter anywhere that means "a place on
this disk".
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from core.do.tokens import Capability


@runtime_checkable
class ResourceBroker(Protocol):
    """What the gateway hands a skill handler."""

    @property
    def name(self) -> str: ...

    @property
    def required_capabilities(self) -> frozenset[Capability]: ...

    def forget(self, session_id: str) -> None:
        """Drop every handle minted for a session that has ended."""
        ...


__all__ = ["ResourceBroker"]
