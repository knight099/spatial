"""Capability tokens: what a session may ask for, for the next five minutes.

A token is not a session. The session says who is at the desk and lasts a working
day; the token says which coarse capabilities the next few requests may use and
lasts five minutes, so a token captured off the wire is worth almost nothing.

The wire format is `base64url(payload) . base64url(hmac_sha256)` over the same
payload bytes, signed with a secret this process holds. Standard library only:
`hmac` and `hashlib` are enough, and a JWT library would add a dependency whose
algorithm-confusion history is the exact failure this format cannot have — there
is one algorithm and the header does not name it.

Two narrowings apply, in this order and never the other way: the role narrows the
full capability set, and the licence narrows the role's (spec §11). A licence can
only ever take capabilities away.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from collections.abc import Iterable, Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from core.do.identity import Role
from core.do.session import Session

TOKEN_TTL_S = 300.0
_NONCE_BYTES = 12


class Capability(StrEnum):
    """Coarse verbs. Deliberately few: a capability nobody can explain is a
    capability nobody can audit."""

    surface_read = "surface.read"
    surface_write = "surface.write"
    files_list = "files.list"
    files_read = "files.read"
    files_write = "files.write"
    files_delete = "files.delete"
    process_launch = "process.launch"
    sop_advance = "sop.advance"
    sop_approve = "sop.approve"
    verify_record = "verify.record"
    # The two desktop editions only: `core.editions.licence.CAPABILITY_MODULES` maps both to
    # `core.shell.skills`, which the industrial manifest excludes, so no licence and no role can
    # grant either on a build that does not contain the shell.
    shell_layout = "shell.layout"
    shell_setup = "shell.setup"
    # The two desktop editions only, for the same reason and by the same mechanism: mapped to
    # `core.cast.skills`, which the industrial manifest excludes beside `core.cast` itself.
    cast_panes = "cast.panes"
    # Typing and clicking into the *host*, which is a different thing from typing into the desk:
    # mapped to `core.input.host`, the one module of `core/input/` the industrial manifest
    # excludes. The projected keyboard itself needs no capability — it produces `KeyEvent`s the
    # desk owns, and only this capability turns one into a keystroke on somebody's computer.
    input_inject = "input.inject"
    # The machine on the desk (spec §18.4), and two capabilities rather than one because §11.3
    # sells them apart: a desk may be bought the ability to *read* a screen without the ability
    # to drive it. Both map to `core.computer`, which the industrial manifest excludes as a whole
    # package, so no licence and no role can grant either on a factory build.
    #
    # `screen_read` never implies `computer_control`. Reading is an accessibility tree, a window
    # list and a screenshot that is thrown away; driving is a pointer, a key combination and a
    # launched application on somebody else's machine.
    screen_read = "screen.read"
    computer_control = "computer.control"
    # What this bench remembers across restarts, mapped to `core.agent.memory`. Two verbs
    # rather than one because they are not the same risk: reading back a remembered line
    # changes nothing, and `memory.forget` destroys it with no way to put it back.
    memory_read = "memory.read"
    memory_write = "memory.write"
    admin_configure = "admin.configure"


EVERY_CAPABILITY: frozenset[Capability] = frozenset(Capability)

_OPERATOR: frozenset[Capability] = frozenset(
    {
        Capability.surface_read,
        Capability.surface_write,
        Capability.files_list,
        Capability.files_read,
        Capability.files_write,
        Capability.sop_advance,
        Capability.verify_record,
        # Arranging one's own panels is what an operator does all day, so it is granted at the
        # lowest role rather than earned. A desk without the shell grants neither anyway.
        Capability.shell_layout,
        Capability.shell_setup,
        # Putting one's own machine on one's own bench is the same kind of thing. It is granted
        # at the lowest role and still confirmed every time: `cast.open_pane` is
        # `consequential`, because it starts photographing a screen.
        Capability.cast_panes,
        # And typing on one's own machine with one's own hands. Granted at the lowest role for
        # the same reason and gated far harder: `input.type` is `consequential`, so every
        # injection is a fresh single-use confirmation bound to that one call.
        Capability.input_inject,
        # A person's own memory of their own bench: reading it back is what makes the desk
        # useful, and forgetting is theirs to ask for. `memory.forget` is `consequential`, so
        # the grant buys a confirmation prompt rather than a silent deletion.
        Capability.memory_read,
        Capability.memory_write,
    }
)
# A service acts without a person watching, so it reads and records and nothing else.
_SERVICE: frozenset[Capability] = frozenset(
    {Capability.surface_read, Capability.files_list, Capability.verify_record}
)
_APPROVER: frozenset[Capability] = _OPERATOR | {Capability.sop_approve, Capability.files_delete}
_ADMIN: frozenset[Capability] = EVERY_CAPABILITY

ROLE_GRANTS: Mapping[Role, frozenset[Capability]] = {
    Role.operator: _OPERATOR,
    Role.service: _SERVICE,
    Role.approver: _APPROVER,
    Role.admin: _ADMIN,
}


class InvalidToken(PermissionError):
    """Unparseable, unsigned, wrongly signed, or expired. Never says which."""


class CapabilityToken(BaseModel):
    """A verified token. Frozen, and its capabilities are a `frozenset`: there is
    nowhere to put a capability after minting."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    principal_id: str
    capabilities: frozenset[Capability]
    issued_at_s: float
    expires_at_s: float
    nonce: str

    def allows(self, capability: Capability) -> bool:
        return capability in self.capabilities

    def is_expired(self, now_s: float) -> bool:
        return now_s >= self.expires_at_s


def capabilities_for(role: Role, licensed: frozenset[Capability]) -> frozenset[Capability]:
    """The role's grant, narrowed by the licence. Intersection, never union."""
    grant = ROLE_GRANTS.get(role)
    if grant is None:
        # Deny by default: an unmapped role is a programming error, not a licence
        # to do everything the enum happens to contain.
        raise ValueError(f"Role {role!r} has no capability grant")
    return grant & licensed


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


class TokenMinter:
    """Signs and verifies capability tokens with one secret and one algorithm."""

    def __init__(self, secret: bytes, *, ttl_s: float = TOKEN_TTL_S) -> None:
        if len(secret) < 16:
            raise ValueError("The token secret must be at least 16 bytes")
        if ttl_s <= 0.0:
            raise ValueError("Token TTL must be positive")
        self._secret = secret
        self._ttl_s = ttl_s

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def mint(
        self, session: Session, capabilities: Iterable[Capability], now_s: float
    ) -> tuple[CapabilityToken, str]:
        token = CapabilityToken(
            session_id=session.id,
            principal_id=session.principal.id,
            capabilities=frozenset(capabilities),
            issued_at_s=now_s,
            expires_at_s=now_s + self._ttl_s,
            nonce=secrets.token_urlsafe(_NONCE_BYTES),
        )
        return token, self._encode(token)

    def verify(self, wire: str, now_s: float) -> CapabilityToken:
        payload, _, signature = wire.partition(".")
        if not payload or not signature:
            raise InvalidToken("That capability token is malformed.")
        expected = self._sign(payload.encode("ascii"))
        if not hmac.compare_digest(signature, expected):
            raise InvalidToken("That capability token is not signed by this desk.")
        try:
            fields = json.loads(_unb64(payload))
        except (ValueError, UnicodeDecodeError) as error:
            raise InvalidToken("That capability token is malformed.") from error
        token = CapabilityToken.model_validate(fields)
        if token.is_expired(now_s):
            raise InvalidToken("That capability token has expired.")
        return token

    def _encode(self, token: CapabilityToken) -> str:
        body = token.model_dump(mode="json")
        # Sorted so the same token always signs to the same bytes, and the
        # capability list is a sorted array rather than set-iteration order.
        body["capabilities"] = sorted(str(item) for item in token.capabilities)
        payload = _b64(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return f"{payload}.{self._sign(payload.encode('ascii'))}"

    def _sign(self, payload: bytes) -> str:
        return _b64(hmac.new(self._secret, payload, hashlib.sha256).digest())
