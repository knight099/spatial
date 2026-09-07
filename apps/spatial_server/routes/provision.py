"""`/api/provision/*`: two routes, one of which works exactly once per desk.

This is the only route module besides `routes/do.py` that changes anything a gateway would
otherwise own, and the boundary is drawn on purpose. It creates the *first* principal and a
signing key, and there is nothing else it can express: no role parameter, no second
principal, no path, no skill. It imports no broker, no `SkillRegistry` and no `DoGateway` —
`tests/test_stage5_7_provision.py` reads this module with `ast` and asserts that.

Three things must all be true for a claim to succeed: no principal exists yet, the caller is
on this machine or its own network, and they can read the code projected on the desk. The
first is read from the credentials file, so a restart cannot re-open the route; the second
and third are what stand in for a password nobody has set yet.

`GET /api/provision/state` never returns the pairing code. The code is on the desk, and
being able to read it is the whole point.
"""

from __future__ import annotations

from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.provision_runtime import (
    MIN_SECRET_LENGTH,
    PROVISION_ROLE,
    is_local_client,
    is_provisioned,
    provision,
)
from core.config import settings
from core.do.gateway import monotonic_s
from core.do.tokens import Capability

router = APIRouter()

ContextDep = Annotated[ServerContext, Depends(get_context)]

# The one capability this surface amounts to. Provisioning configures the desk and does
# nothing else; a second entry here would mean the route had grown a second purpose.
PROVISION_CAPABILITIES: frozenset[Capability] = frozenset({Capability.admin_configure})

_GONE = "This desk is already provisioned. Manage principals through the gateway."
_NOT_LOCAL = "Provisioning is only possible from this desk's own network."


class ClaimRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    principal_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    secret: str


@router.get("/api/provision/state")
async def provision_state(context: ContextDep) -> dict[str, object]:
    """Whether this desk needs provisioning, and how many wrong codes it has been sent."""
    return {
        "provisioned": is_provisioned(settings),
        "role": PROVISION_ROLE.value,
        "capabilities": sorted(item.value for item in PROVISION_CAPABILITIES),
        "min_secret_length": MIN_SECRET_LENGTH,
        # The count, never the code.
        "attempts": context.provision.attempts,
        "claims": context.provision.claims,
    }


@router.post("/api/provision/claim")
async def provision_claim(
    context: ContextDep,
    request: Request,
    body: ClaimRequest,
    origin: Annotated[str, Header(alias="Origin")] = "",
) -> dict[str, object]:
    """Create the first principal. `410` forever afterwards."""
    if is_provisioned(settings):
        raise HTTPException(status_code=410, detail=_GONE)
    client = request.client
    if not is_local_client(None if client is None else client.host):
        raise HTTPException(status_code=403, detail=_NOT_LOCAL)
    if origin and not is_local_client(urlsplit(origin).hostname):
        # A page on the open internet must not be able to drive this from a browser that
        # happens to be sitting on the desk's network.
        raise HTTPException(status_code=403, detail=_NOT_LOCAL)
    if len(body.secret) < MIN_SECRET_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"That secret is too short; use at least {MIN_SECRET_LENGTH} characters.",
        )
    if not context.provision.check_code(body.code):
        raise HTTPException(
            status_code=403, detail="That is not the code on the desk. Read it off the surface."
        )
    principal_id = provision(
        settings, context.provision, body.principal_id, body.secret, now_s=monotonic_s()
    )
    # The gateway remembers its refusal, so a desk that answered 503 before this must be
    # allowed to build one now. A fresh runtime, not a mutated one: `DoRuntime.ensure`
    # caches the gateway *and* the reason there is none, and half-clearing that is how a
    # provisioned desk would keep reporting that it has no secret.
    context.do = DoRuntime()
    return {
        "ok": True,
        "principal_id": principal_id,
        "role": PROVISION_ROLE.value,
        # Said rather than shown: the key exists, and nobody needs its value.
        "token_secret_written": True,
    }
