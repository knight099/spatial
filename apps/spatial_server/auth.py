"""Who is asking, at the HTTP edge.

Three dependencies and one rule: the desk's own routes decide nothing about
permission. They establish a session and hand the request to the gateway, which is
the only thing that says yes.

`Authorization: Bearer <session id>` replaces the `X-Spatial-Role` header this server
used to trust. A caller-supplied role string is not authentication — anybody could
send `X-Spatial-Role: admin` — so approvals now need a session that was signed in
with an approver's credentials.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException

from apps.spatial_server.context import ServerContext, get_context
from core.do.gateway import DoGateway, monotonic_s
from core.do.identity import Role
from core.do.session import Session, SessionExpired


def require_gateway(context: Annotated[ServerContext, Depends(get_context)]) -> DoGateway:
    gateway = context.do.ensure(context)
    if gateway is None:
        raise HTTPException(
            status_code=503,
            detail=context.do.error or "This desk has no Do gateway configured.",
        )
    return gateway


GatewayDep = Annotated[DoGateway, Depends(require_gateway)]


def require_session(
    gateway: GatewayDep,
    authorization: Annotated[str, Header(alias="Authorization")] = "",
) -> Session:
    scheme, _, credential = authorization.partition(" ")
    if scheme.lower() != "bearer" or not credential:
        raise HTTPException(
            status_code=401, detail="Sign in first: Authorization: Bearer <session id>"
        )
    try:
        return gateway.session(credential, monotonic_s())
    except SessionExpired as error:
        raise HTTPException(status_code=401, detail=str(error)) from error


SessionDep = Annotated[Session, Depends(require_session)]


def require_role(session: Session, minimum: Role) -> Session:
    if not session.principal.role.at_least(minimum):
        raise HTTPException(
            status_code=403,
            detail=f"This needs the {minimum.value} role; you are signed in as "
            f"{session.principal.role.value}.",
        )
    return session


def require_admin(session: SessionDep) -> Session:
    return require_role(session, Role.admin)


AdminDep = Annotated[Session, Depends(require_admin)]
