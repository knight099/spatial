"""Deny by default.

`evaluate` is a sequence of refusals with one `allow` at the end. It has no `else:
allow` branch and no blanket `except`. The order matters and is tested: the token is
checked before the registry is consulted, so an expired token cannot even learn
whether a skill exists.

Confirmation ids live here rather than in the gateway because "is this confirmation
still valid for this exact request" is a policy question. An id is bound to the
skill *and* its arguments, so a confirmation for deleting one file cannot be spent
on another, and it dies after sixty seconds.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Mapping
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from core.do.registry import SkillRegistry, SkillRequest, UnknownSkill
from core.do.risk import ConfirmationRequirement, RiskTier, requirement_for
from core.do.tokens import Capability, CapabilityToken

CONFIRMATION_TTL_S = 60.0
_CONFIRMATION_BYTES = 12


class Decision(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: str
    requirement: ConfirmationRequirement
    tier: RiskTier


def _fingerprint(request: SkillRequest) -> str:
    """A confirmation binds to what was actually shown to the person."""
    body = json.dumps(
        {"skill": request.skill, "arguments": dict(sorted(request.arguments.items()))},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class ConfirmationStore:
    """Short-lived, single-use, request-bound confirmations."""

    def __init__(self, *, ttl_s: float = CONFIRMATION_TTL_S) -> None:
        if ttl_s <= 0.0:
            raise ValueError("Confirmation TTL must be positive")
        self._ttl_s = ttl_s
        self._issued: dict[str, tuple[str, str, float]] = {}

    def issue(self, session_id: str, request: SkillRequest, now_s: float) -> str:
        confirmation_id = secrets.token_urlsafe(_CONFIRMATION_BYTES)
        self._issued[confirmation_id] = (session_id, _fingerprint(request), now_s)
        return confirmation_id

    def is_valid(self, session_id: str, request: SkillRequest, now_s: float) -> bool:
        held = self._issued.get(request.confirmation_id or "")
        if held is None:
            return False
        owner, fingerprint, issued_at_s = held
        return (
            owner == session_id
            and fingerprint == _fingerprint(request)
            and now_s - issued_at_s <= self._ttl_s
        )

    def consume(self, confirmation_id: str) -> None:
        self._issued.pop(confirmation_id, None)

    def forget(self, session_id: str) -> None:
        for key in [key for key, held in self._issued.items() if held[0] == session_id]:
            del self._issued[key]


class SkillGate(Protocol):
    """Something outside this package that may hold a skill by name, with a reason.

    It exists because one refusal cannot be expressed as a capability set: a desk whose
    licence has lapsed must still be able to seal the unit on the bench, and
    `verify.start_unit` and `verify.seal` require the identical capability at the identical
    tier. The narrowed licence does the rest; this is the layer that tells the two apart.

    A Protocol rather than an import because the thing that satisfies it —
    `core.editions.licence.LicenceState` — imports `core.do.tokens`, and `core/do/` may not
    import back. The composition at the edge hands one in; `None` means nothing holds
    anything, which is what a desk with no licence configured has.
    """

    def refuse(self, skill: str) -> str | None: ...


class PolicyEngine:
    """The one place a request becomes an allowed or a denied thing."""

    def __init__(
        self,
        registry: SkillRegistry,
        *,
        licensed: frozenset[Capability],
        confirmations: ConfirmationStore | None = None,
        gate: SkillGate | None = None,
    ) -> None:
        self._registry = registry
        self._licensed = licensed
        self._gate = gate
        self.confirmations = confirmations or ConfirmationStore()

    @property
    def licensed(self) -> frozenset[Capability]:
        return self._licensed

    def narrow_licence(self, licensed: frozenset[Capability]) -> None:
        """Licences change (spec §11). They only ever narrow through this method."""
        self._licensed = self._licensed & licensed

    def evaluate(self, request: SkillRequest, token: CapabilityToken, now_s: float) -> Decision:
        if token.is_expired(now_s):
            # Before the registry is touched: an expired token learns nothing, not
            # even whether the skill it named exists.
            return self._deny("The capability token has expired.", RiskTier.info)
        try:
            spec = self._registry.get(request.skill)
        except UnknownSkill:
            return self._deny(f"Skill {request.skill!r} is not registered.", RiskTier.info)

        requirement = requirement_for(spec.tier)
        missing = spec.capabilities - token.capabilities
        if missing:
            return self._deny(
                "The token lacks " + ", ".join(sorted(missing)) + ".", spec.tier, requirement
            )
        unlicensed = spec.capabilities - self._licensed
        if unlicensed:
            return self._deny(
                "This desk's licence does not include " + ", ".join(sorted(unlicensed)) + ".",
                spec.tier,
                requirement,
            )
        if self._gate is not None:
            held = self._gate.refuse(request.skill)
            if held is not None:
                # After the token and the capability checks, so a dead token still learns
                # nothing — not even that this desk is degraded. Before the arguments,
                # because a held skill is held whatever it was asked to do.
                return self._deny(held, spec.tier, requirement)
        argument_problem = _check_arguments(spec.argument_schema, request.arguments)
        if argument_problem is not None:
            return self._deny(argument_problem, spec.tier, requirement)
        if requirement is ConfirmationRequirement.explicit_confirm:
            if request.confirmation_id is None:
                return self._deny(
                    f"{spec.name} needs to be confirmed before it runs.", spec.tier, requirement
                )
            if not self.confirmations.is_valid(token.session_id, request, now_s):
                return self._deny(
                    "That confirmation has expired or was for a different request.",
                    spec.tier,
                    requirement,
                )
        elif requirement is not ConfirmationRequirement.none:
            # `approver_role` belongs to `prohibited`, which cannot be registered.
            # Reaching here means a tier grew a rule without a code path: deny.
            return self._deny(
                f"{spec.name} requires {requirement.value}, which nothing can satisfy.",
                spec.tier,
                requirement,
            )
        return Decision(
            allowed=True, reason=f"{spec.name} is allowed.", requirement=requirement, tier=spec.tier
        )

    @staticmethod
    def _deny(
        reason: str,
        tier: RiskTier,
        requirement: ConfirmationRequirement = ConfirmationRequirement.none,
    ) -> Decision:
        return Decision(allowed=False, reason=reason, requirement=requirement, tier=tier)


def _check_arguments(
    schema: Mapping[str, type], arguments: Mapping[str, str | int | float | bool]
) -> str | None:
    unexpected = set(arguments) - set(schema)
    if unexpected:
        # An extra argument is a denial, not an ignored extra: silently dropping it
        # is how a request means something different from what was confirmed.
        return "Unexpected argument: " + ", ".join(sorted(unexpected)) + "."
    absent = set(schema) - set(arguments)
    if absent:
        return "Missing argument: " + ", ".join(sorted(absent)) + "."
    for name, expected in schema.items():
        value = arguments[name]
        if expected is float and type(value) is int:
            continue  # A whole number is a float a person typed without a point.
        if type(value) is not expected:
            return f"Argument {name!r} must be {expected.__name__}."
    return None
