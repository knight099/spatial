"""The `/api/do/*` surface: nine routes, none of which decides anything.

Each route establishes a session, translates JSON into a `SkillRequest`, and hands it
to the gateway. Denials come back as 200 with `ok: false` and the reason, because a
refusal an operator can read is part of the product; only "you are not signed in"
(401), "not your role" (403) and "no gateway on this desk" (503) are HTTP errors.

There is no path parameter anywhere in this module, and no route accepts a command.
Files are named by handle and processes by alias, so the request that would traverse a
directory or inject a shell has nothing to travel in.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr

from apps.spatial_server.auth import AdminDep, GatewayDep, SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.pilot_runtime import pilot_sink
from core.do.gateway import monotonic_s
from core.do.registry import SkillRequest
from core.do.session import AuthenticationFailed, SessionExpired
from core.do.tokens import InvalidToken
from core.do.undo import NothingToUndo
from core.do.untrusted import UntrustedSource, UntrustedText

router = APIRouter()

ContextDep = Annotated[ServerContext, Depends(get_context)]

_AUDIT_TAIL = 100


class LoginRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    principal_id: str
    secret: str


class ActionRequest(BaseModel):
    """A skill request as it arrives over HTTP. Scalars only, like the domain model."""

    model_config = ConfigDict(frozen=True)

    token: str
    skill: str
    arguments: dict[str, StrictStr | StrictBool | StrictInt | StrictFloat] = {}
    rationale: str | None = None
    confirmation_id: str | None = None

    def to_request(self) -> SkillRequest:
        return SkillRequest(
            skill=self.skill,
            arguments=self.arguments,
            # Whatever explained this request came from outside the desk, so it is
            # untrusted text: audited and displayed, never parsed into a decision.
            rationale=None
            if self.rationale is None
            else UntrustedText(value=self.rationale, source=UntrustedSource.network),
            confirmation_id=self.confirmation_id,
        )


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    skill: str
    arguments: dict[str, StrictStr | StrictBool | StrictInt | StrictFloat] = {}


class UndoRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str


@router.post("/api/do/login")
async def do_login(
    gateway: GatewayDep, context: ContextDep, request: LoginRequest
) -> dict[str, object]:
    now_s = monotonic_s()
    try:
        session = gateway.login(request.principal_id, request.secret, now_s)
    except AuthenticationFailed as error:
        # One message for every failure: unknown principal and wrong secret must not
        # be distinguishable, or the endpoint enumerates the operator list.
        raise HTTPException(status_code=401, detail=str(error)) from error
    # After the session exists, and only then: a refused attempt is not a login, and
    # counting one would both overstate the number and put a pseudonym in the file for a
    # principal id nobody authenticated.
    pilot = pilot_sink(context)
    if pilot is not None:
        pilot.note_login(session.principal.id, now_s)
    return {
        "session_id": session.id,
        "principal_id": session.principal.id,
        "display_name": session.principal.display_name,
        "role": session.principal.role.value,
        "expires_at_s": session.expires_at_s,
    }


@router.post("/api/do/logout")
async def do_logout(
    gateway: GatewayDep, session: SessionDep, context: ContextDep
) -> dict[str, object]:
    gateway.logout(session.id, monotonic_s())
    # Signing out takes the microphone's borrowed authority with it. Leaving it armed
    # would let a voice keep acting as somebody who has left the bench.
    context.listen.disarm(session.id)
    return {"signed_out": True, "principal_id": session.principal.id}


@router.post("/api/do/token")
async def do_token(gateway: GatewayDep, session: SessionDep) -> dict[str, object]:
    token, wire = gateway.issue_token(session.id, monotonic_s())
    return {
        "token": wire,
        "capabilities": sorted(capability.value for capability in token.capabilities),
        "expires_at_s": token.expires_at_s,
    }


@router.get("/api/do/skills")
async def do_skills(gateway: GatewayDep, session: SessionDep) -> dict[str, object]:
    return {
        "skills": [
            {
                "name": spec.name,
                "tier": spec.tier.value,
                "description": spec.description,
                "capabilities": sorted(item.value for item in spec.capabilities),
                "arguments": sorted(spec.argument_schema),
                "reversible": spec.reverser is not None,
            }
            for spec in gateway.describe(session.id, monotonic_s())
        ]
    }


@router.post("/api/do/confirm")
async def do_confirm(
    gateway: GatewayDep, session: SessionDep, request: ConfirmRequest
) -> dict[str, object]:
    confirmation_id = gateway.request_confirmation(
        session.id,
        SkillRequest(skill=request.skill, arguments=request.arguments),
        monotonic_s(),
    )
    return {"confirmation_id": confirmation_id, "skill": request.skill}


@router.post("/api/do/execute")
async def do_execute(
    gateway: GatewayDep, session: SessionDep, request: ActionRequest
) -> dict[str, object]:
    try:
        result = gateway.execute(request.token, request.to_request(), monotonic_s())
    except InvalidToken as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    except SessionExpired as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    return {"ok": result.ok, "summary": result.summary, "data": dict(result.data)}


@router.get("/api/do/undo")
async def do_undo_peek(gateway: GatewayDep, session: SessionDep) -> dict[str, object]:
    entry = gateway.peek_undo(session.id, monotonic_s())
    if entry is None:
        return {"available": False, "label": None, "skill": None}
    return {
        "available": True,
        "label": entry.reversal.label,
        "skill": entry.skill,
        "entry_id": entry.entry_id,
        "at_s": entry.at_s,
    }


@router.post("/api/do/undo")
async def do_undo(
    gateway: GatewayDep, session: SessionDep, request: UndoRequest
) -> dict[str, object]:
    try:
        result = gateway.undo(request.token, monotonic_s())
    except NothingToUndo as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except InvalidToken as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    return {"ok": result.ok, "summary": result.summary, "data": dict(result.data)}


@router.get("/api/do/audit")
async def do_audit(gateway: GatewayDep, session: AdminDep) -> dict[str, object]:
    """The tail of the audit log. Admin only, and read-only: the log has no other verb."""
    lines = gateway.audit.read_all()
    return {"total": len(lines), "entries": [dict(line) for line in lines[-_AUDIT_TAIL:]]}
