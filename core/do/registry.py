"""What a skill is, and the only place skills come from.

A skill is a declaration before it is code: a name, a risk tier, the capabilities
it needs, the arguments it accepts, and — if it claims to be reversible — the
function that says how to reverse it. The registry refuses anything that does not
declare all of that, which is why "reversible" is a property of this system rather
than a label in a docstring.

`prohibited` cannot be registered at all. A prohibited action is one whose code
does not exist; gating it at runtime would mean the code exists and one `if`
statement stands between it and the host.

A handler receives a `SkillContext`, which carries the session, the brokers, and
the audit log — and deliberately no minter, no registry and no policy engine. A
skill that could reach the minter could mint itself a wider token, and the choke
point would be decorative.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.risk import RiskTier
from core.do.session import Session
from core.do.tokens import Capability
from core.do.undo import Reversal
from core.do.untrusted import UntrustedText


class UnknownSkill(KeyError):
    """Not registered. Deny, and say so by name."""


class SkillRequest(BaseModel):
    """One asked-for action. Arguments are scalars: there is nowhere to nest a path.

    `rationale` is whatever explained the request — usually a model's sentence — and
    it is `UntrustedText` because it is going into an audit line and a panel, never
    into a decision.
    """

    model_config = ConfigDict(frozen=True)

    skill: str
    arguments: Mapping[str, StrictStr | StrictBool | StrictInt | StrictFloat] = {}
    rationale: UntrustedText | None = None
    confirmation_id: str | None = None


class SkillResult(BaseModel):
    """What a handler returns. `data` is `object`-valued, not `Any`: the route
    serialises it, so nothing may assume a shape it did not check."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    summary: str
    data: Mapping[str, object] = {}


@dataclass(frozen=True)
class SkillContext:
    """Everything a handler is allowed to reach."""

    session: Session
    brokers: Mapping[str, ResourceBroker]
    audit: AuditLog
    # The same clock reading the policy engine judged the request with, so a handler
    # cannot see a different "now" than the decision that let it run.
    now_s: float = 0.0


Handler = Callable[[SkillContext, SkillRequest], SkillResult]
Reverser = Callable[[SkillRequest, SkillResult], Reversal | None]


@dataclass(frozen=True)
class SkillSpec:
    """A declared skill. Frozen, so a tier cannot be lowered after registration."""

    name: str
    tier: RiskTier
    capabilities: frozenset[Capability]
    argument_schema: Mapping[str, type]
    handler: Handler
    description: str
    reverser: Reverser | None = None
    recordable: bool = field(default=True)


class SkillRegistry:
    """The set of skills that exist. Nothing outside it can be invoked."""

    def __init__(self) -> None:
        self._specs: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Skill {spec.name!r} is already registered")
        if spec.tier is RiskTier.prohibited:
            raise ValueError(
                f"Skill {spec.name!r} is prohibited: a prohibited action must not be written, "
                "not registered and refused at runtime"
            )
        if not spec.capabilities:
            raise ValueError(f"Skill {spec.name!r} declares no capabilities")
        if spec.tier is RiskTier.reversible and spec.reverser is None:
            raise ValueError(
                f"Skill {spec.name!r} claims to be reversible but declares no reverser"
            )
        self._specs[spec.name] = spec

    def get(self, name: str) -> SkillSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise UnknownSkill(name)
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def specs(self) -> tuple[SkillSpec, ...]:
        return tuple(self._specs[name] for name in self.names())
