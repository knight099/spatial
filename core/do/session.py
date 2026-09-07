"""Authenticated sessions: the thing a capability token is minted against.

Two clocks bound a session, and both matter. The TTL says "this login is a day's
work at most"; the idle timeout says "the desk has been unattended for half an
hour". Only the second one protects a shared desk in a workshop, which is the
room this system is built for, so activity extends the idle window and never the
TTL — a session cannot be kept alive forever by being used.

Time is passed in (`now_s`) rather than read from a clock, because a store that
reads `time.monotonic` internally cannot be tested for expiry without sleeping.

A session ends in three ways and this store is the only place that knows which:
a person signed out, the clock ran out, or a credential was rotated under them.
`SessionEnded` is how the one thing that minted handles against that session gets
told, **once**, whichever way it happened. Before it existed only `logout` reached
a broker, so a session that merely expired left every handle it had minted alive
for the life of the process — the store forgot the session and nothing forgot the
session's things.
"""

from __future__ import annotations

import secrets
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from core.do.identity import CredentialStore, Principal

SESSION_TTL_S = 8 * 3600.0
SESSION_IDLE_TIMEOUT_S = 1800.0
_SESSION_ID_BYTES = 32


class AuthenticationFailed(PermissionError):
    """Wrong principal, wrong secret, or an inactive principal. Never says which."""


class SessionExpired(PermissionError):
    """The session id was real once. It is not usable now."""


class SessionEnd(StrEnum):
    """Why a session stopped existing. Three reasons, and none of them is the others.

    An operator reading the log acts differently on each: `logged_out` is somebody
    finishing, `expired` is a desk left unattended, and `credential_revoked` is an
    administrator taking a login away mid-shift.
    """

    logged_out = "logged_out"
    expired = "expired"
    credential_revoked = "credential_revoked"


@runtime_checkable
class SessionEnded(Protocol):
    """Told at the moment a session stops existing, however it stopped.

    Exactly once per session: the store only calls this when it really removed one,
    so a caller polling a dead session id does not re-trigger a teardown.
    """

    def session_ended(self, session_id: str, reason: SessionEnd, at_s: float) -> None: ...


class Session(BaseModel):
    """One authenticated sitting. Frozen; the store replaces rather than mutates."""

    model_config = ConfigDict(frozen=True)

    id: str
    principal: Principal
    created_at_s: float
    expires_at_s: float
    last_seen_at_s: float
    idle_timeout_s: float = SESSION_IDLE_TIMEOUT_S

    def is_expired(self, now_s: float) -> bool:
        return now_s >= self.expires_at_s or now_s - self.last_seen_at_s >= self.idle_timeout_s

    def seen_at(self, now_s: float) -> Session:
        return self.model_copy(update={"last_seen_at_s": now_s})


class SessionStore:
    """Logins in, sessions out. The only place a `Principal` becomes a session id."""

    def __init__(
        self,
        credentials: CredentialStore,
        *,
        ttl_s: float = SESSION_TTL_S,
        idle_timeout_s: float = SESSION_IDLE_TIMEOUT_S,
    ) -> None:
        if ttl_s <= 0.0 or idle_timeout_s <= 0.0:
            raise ValueError("Session lifetimes must be positive")
        self._credentials = credentials
        self._ttl_s = ttl_s
        self._idle_timeout_s = idle_timeout_s
        self._sessions: dict[str, Session] = {}
        self._ended: SessionEnded | None = None

    def notify(self, sink: SessionEnded) -> None:
        """Register the one thing told when a session ends. Refuses a second.

        One slot rather than a list, and it raises rather than replacing: a station has
        one gateway, and two teardowns over one store would each believe they had
        released everything while one of them had not been told.
        """
        if self._ended is not None:
            raise RuntimeError("this session store already has a teardown registered")
        self._ended = sink

    def _end(self, session_id: str, reason: SessionEnd, now_s: float) -> None:
        """Announce a session this store really removed. Never called for an absent id."""
        if self._ended is not None:
            self._ended.session_ended(session_id, reason, now_s)

    def login(self, principal_id: str, secret: str, now_s: float) -> Session:
        principal = self._credentials.verify(principal_id, secret)
        if principal is None:
            raise AuthenticationFailed("Those credentials were not accepted.")
        session = Session(
            id=secrets.token_urlsafe(_SESSION_ID_BYTES),
            principal=principal,
            created_at_s=now_s,
            expires_at_s=now_s + self._ttl_s,
            last_seen_at_s=now_s,
            idle_timeout_s=self._idle_timeout_s,
        )
        self._sessions[session.id] = session
        return session

    def get(self, session_id: str, now_s: float) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionExpired("That session is not signed in.")
        if session.is_expired(now_s):
            # Purged on the way out: an expired session must not be resurrected by
            # a caller whose clock disagrees with this one.
            del self._sessions[session_id]
            # Announced here and not by the caller: this is the only line in the
            # repository that removes a session nobody asked to remove, so it is the
            # only place that can say a session's handles are now unowned.
            self._end(session_id, SessionEnd.expired, now_s)
            raise SessionExpired("That session has expired. Sign in again.")
        refreshed = session.seen_at(now_s)
        self._sessions[session_id] = refreshed
        return refreshed

    def logout(self, session_id: str, now_s: float) -> None:
        """Sign a session out. Silent about an id that was never here."""
        if self._sessions.pop(session_id, None) is None:
            return
        self._end(session_id, SessionEnd.logged_out, now_s)

    def revoke_all(self, principal_id: str, now_s: float) -> int:
        """Every session for one principal, gone. Used when a credential rotates."""
        doomed = [
            session_id
            for session_id, session in self._sessions.items()
            if session.principal.id == principal_id
        ]
        for session_id in doomed:
            del self._sessions[session_id]
            self._end(session_id, SessionEnd.credential_revoked, now_s)
        return len(doomed)

    def active_count(self, now_s: float) -> int:
        return sum(1 for session in self._sessions.values() if not session.is_expired(now_s))
