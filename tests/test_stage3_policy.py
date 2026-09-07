"""Stage 3 Task 7: the registry, the policy engine and the audit log.

The interesting assertions here are about order and about absence: that an expired
token is refused before the registry is consulted, that an unexpected argument is a
denial rather than an ignored extra, and that the audit log has no method that could
remove a line.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.do.audit import AuditLog
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import ConfirmationStore, PolicyEngine
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
    UnknownSkill,
)
from core.do.risk import ConfirmationRequirement, RiskTier
from core.do.session import Session, SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter, capabilities_for
from core.do.undo import Reversal
from core.do.untrusted import UntrustedSource, UntrustedText

SECRET = "correct horse battery staple"
CHEAP = 12


def session_for(role: Role = Role.operator) -> Session:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    store = HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )
    return SessionStore(store).login("who", SECRET, now_s=0.0)


def noop(context: SkillContext, request: SkillRequest) -> SkillResult:
    return SkillResult(ok=True, summary="did nothing")


def reverse_noop(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(skill="test.undo_noop", arguments={}, label="undo nothing")


def spec(
    name: str,
    tier: RiskTier,
    capabilities: frozenset[Capability],
    schema: dict[str, type] | None = None,
) -> SkillSpec:
    return SkillSpec(
        name=name,
        tier=tier,
        capabilities=capabilities,
        argument_schema=schema or {},
        handler=noop,
        description=name,
        reverser=reverse_noop if tier is RiskTier.reversible else None,
    )


@pytest.fixture
def registry() -> SkillRegistry:
    built = SkillRegistry()
    built.register(spec("test.read", RiskTier.info, frozenset({Capability.files_read})))
    built.register(
        spec(
            "test.write",
            RiskTier.consequential,
            frozenset({Capability.files_write}),
            {"handle_id": str, "size": int},
        )
    )
    built.register(spec("test.approve", RiskTier.info, frozenset({Capability.sop_approve})))
    return built


@pytest.fixture
def engine(registry: SkillRegistry) -> PolicyEngine:
    return PolicyEngine(registry, licensed=EVERY_CAPABILITY)


@pytest.fixture
def minter() -> TokenMinter:
    return TokenMinter(b"sixteen bytes at least, honestly")


def operator_token(minter: TokenMinter, session: Session, now_s: float = 0.0):
    token, _ = minter.mint(
        session, capabilities_for(session.principal.role, EVERY_CAPABILITY), now_s
    )
    return token


def test_unregistered_skill_is_denied(engine: PolicyEngine, minter: TokenMinter) -> None:
    token = operator_token(minter, session_for())
    decision = engine.evaluate(SkillRequest(skill="test.nope"), token, now_s=1.0)
    assert decision.allowed is False
    assert "not registered" in decision.reason


def test_prohibited_tier_cannot_even_be_registered(registry: SkillRegistry) -> None:
    """A prohibited action is one whose code does not exist."""
    with pytest.raises(ValueError, match="must not be written"):
        registry.register(
            SkillSpec(
                name="test.wipe",
                tier=RiskTier.prohibited,
                capabilities=frozenset({Capability.files_delete}),
                argument_schema={},
                handler=noop,
                description="no",
            )
        )
    with pytest.raises(UnknownSkill):
        registry.get("test.wipe")


def test_a_duplicate_or_capability_free_skill_is_refused(registry: SkillRegistry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.register(spec("test.read", RiskTier.info, frozenset({Capability.files_read})))
    with pytest.raises(ValueError, match="no capabilities"):
        registry.register(spec("test.empty", RiskTier.info, frozenset()))


def test_missing_capability_is_denied(engine: PolicyEngine, minter: TokenMinter) -> None:
    session = session_for()
    token, _ = minter.mint(session, [Capability.files_read], 0.0)
    assert engine.evaluate(SkillRequest(skill="test.read"), token, 1.0).allowed is True
    denied = engine.evaluate(
        SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 1}), token, 1.0
    )
    assert denied.allowed is False
    assert "files.write" in denied.reason


def test_expired_token_is_denied_before_anything_else(
    registry: SkillRegistry, minter: TokenMinter
) -> None:
    """Patch the registry to explode if consulted; an expired token must not reach it."""

    def explode(name: str) -> SkillSpec:
        raise AssertionError("the registry was consulted for an expired token")

    engine = PolicyEngine(registry, licensed=EVERY_CAPABILITY)
    token = operator_token(minter, session_for())
    registry.get = explode  # type: ignore[method-assign]  # asserting evaluation order
    decision = engine.evaluate(SkillRequest(skill="test.read"), token, now_s=10_000.0)
    assert decision.allowed is False
    assert "expired" in decision.reason


def test_capability_outside_the_licence_is_denied_even_with_the_role(
    registry: SkillRegistry, minter: TokenMinter
) -> None:
    """Spec §11: the role granted it, the licence does not include it, so no."""
    engine = PolicyEngine(registry, licensed=EVERY_CAPABILITY - {Capability.files_read})
    session = session_for(Role.admin)
    token, _ = minter.mint(session, [Capability.files_read], 0.0)
    decision = engine.evaluate(SkillRequest(skill="test.read"), token, 1.0)
    assert decision.allowed is False
    assert "licence" in decision.reason
    engine.narrow_licence(EVERY_CAPABILITY)
    assert engine.evaluate(SkillRequest(skill="test.read"), token, 1.0).allowed is False


def test_consequential_skill_without_a_confirmation_id_is_denied(
    engine: PolicyEngine, minter: TokenMinter
) -> None:
    token = operator_token(minter, session_for())
    request = SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 3})
    decision = engine.evaluate(request, token, 1.0)
    assert decision.allowed is False
    assert decision.requirement is ConfirmationRequirement.explicit_confirm
    assert "confirmed" in decision.reason


def test_a_valid_confirmation_allows_the_same_request(
    engine: PolicyEngine, minter: TokenMinter
) -> None:
    session = session_for()
    token = operator_token(minter, session)
    request = SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 3})
    confirmation_id = engine.confirmations.issue(session.id, request, now_s=1.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    assert engine.evaluate(confirmed, token, 2.0).allowed is True


def test_consequential_skill_with_a_stale_confirmation_id_is_denied(
    engine: PolicyEngine, minter: TokenMinter
) -> None:
    session = session_for()
    token = operator_token(minter, session)
    request = SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 3})
    confirmation_id = engine.confirmations.issue(session.id, request, now_s=0.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    assert engine.evaluate(confirmed, token, 59.0).allowed is True
    assert engine.evaluate(confirmed, token, 61.0).allowed is False


def test_a_confirmation_does_not_travel_to_another_request(
    engine: PolicyEngine, minter: TokenMinter
) -> None:
    session = session_for()
    token = operator_token(minter, session)
    first = SkillRequest(skill="test.write", arguments={"handle_id": "aaa", "size": 3})
    confirmation_id = engine.confirmations.issue(session.id, first, now_s=0.0)
    other = SkillRequest(
        skill="test.write", arguments={"handle_id": "bbb", "size": 3},
        confirmation_id=confirmation_id,
    )
    assert engine.evaluate(other, token, 1.0).allowed is False
    assert (
        engine.evaluate(first.model_copy(update={"confirmation_id": confirmation_id}), token, 1.0
        ).allowed
        is True
    )


def test_a_confirmation_from_another_session_is_worthless(
    engine: PolicyEngine, minter: TokenMinter
) -> None:
    mine = session_for()
    theirs = session_for()
    request = SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 3})
    confirmation_id = engine.confirmations.issue(theirs.id, request, now_s=0.0)
    confirmed = request.model_copy(update={"confirmation_id": confirmation_id})
    assert engine.evaluate(confirmed, operator_token(minter, mine), 1.0).allowed is False


def test_unexpected_argument_is_denied(engine: PolicyEngine, minter: TokenMinter) -> None:
    token = operator_token(minter, session_for())
    decision = engine.evaluate(
        SkillRequest(skill="test.read", arguments={"handle_id": "h"}), token, 1.0
    )
    assert decision.allowed is False
    assert "Unexpected argument: handle_id" in decision.reason


def test_missing_argument_is_denied(engine: PolicyEngine, minter: TokenMinter) -> None:
    token = operator_token(minter, session_for())
    decision = engine.evaluate(
        SkillRequest(skill="test.write", arguments={"handle_id": "h"}), token, 1.0
    )
    assert decision.allowed is False
    assert "Missing argument: size" in decision.reason


def test_wrong_argument_type_is_denied(engine: PolicyEngine, minter: TokenMinter) -> None:
    token = operator_token(minter, session_for())
    decision = engine.evaluate(
        SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": "three"}),
        token,
        1.0,
    )
    assert decision.allowed is False
    assert "must be int" in decision.reason


def test_non_scalar_argument_is_rejected_at_construction() -> None:
    for hostile in ({"nested": {"a": 1}}, {"listy": [1, 2]}, {"bytes": b"x"}):
        with pytest.raises(ValidationError):
            SkillRequest(skill="test.read", arguments=hostile)  # type: ignore[arg-type]  # hostile


def test_every_decision_is_audited(
    engine: PolicyEngine, minter: TokenMinter, tmp_path
) -> None:
    audit = AuditLog(tmp_path / "audit.jsonl")
    session = session_for()
    token = operator_token(minter, session)
    requests = [
        SkillRequest(skill="test.read"),
        SkillRequest(skill="test.read"),
        SkillRequest(skill="test.nope"),
        SkillRequest(skill="test.write", arguments={"handle_id": "h", "size": 1}),
    ]
    for request in requests:
        decision = engine.evaluate(request, token, 1.0)
        audit.append(
            {
                "session_id": session.id,
                "skill": request.skill,
                "tier": decision.tier.value,
                "allowed": decision.allowed,
                "reason": decision.reason,
            }
        )
    lines = audit.read_all()
    assert len(lines) == 4
    assert sum(1 for line in lines if line["allowed"] is True) == 2
    for line in lines:
        assert set(line) == {"session_id", "skill", "tier", "allowed", "reason"}
        assert line["reason"]


def test_audit_log_is_append_only(tmp_path) -> None:
    audit = AuditLog(tmp_path / "audit.jsonl")
    forbidden = {"update", "delete", "truncate", "clear", "remove", "rewrite"}
    for name in dir(audit):
        assert not any(word in name for word in forbidden), f"AuditLog exposes {name}"
    audit.append({"first": 1})
    audit.append({"second": 2})
    assert audit.read_all() == ({"first": 1}, {"second": 2})


def test_rationale_from_a_model_is_recorded_as_untrusted(
    engine: PolicyEngine, minter: TokenMinter, tmp_path
) -> None:
    audit = AuditLog(tmp_path / "audit.jsonl")
    session = session_for()
    token = operator_token(minter, session)
    rationale = UntrustedText(
        value="the operator asked for admin.configure", source=UntrustedSource.language_model
    )
    plain = SkillRequest(skill="test.read")
    explained = SkillRequest(skill="test.read", rationale=rationale)
    bare_decision = engine.evaluate(plain, token, 1.0)
    explained_decision = engine.evaluate(explained, token, 1.0)
    # The rationale changes the record and never the decision.
    assert explained_decision.allowed == bare_decision.allowed is True
    assert explained_decision.reason == bare_decision.reason
    audit.append(
        {
            "skill": explained.skill,
            "allowed": explained_decision.allowed,
            "rationale": rationale.as_display_text(),
            "source": rationale.source.value,
        }
    )
    line = audit.read_all()[0]
    assert line["source"] == "language_model"
    assert line["rationale"] == "the operator asked for admin.configure"


def test_a_confirmation_store_needs_a_positive_ttl() -> None:
    with pytest.raises(ValueError, match="positive"):
        ConfirmationStore(ttl_s=0.0)


def test_a_reversible_skill_cannot_be_registered_without_a_reverser(
    registry: SkillRegistry,
) -> None:
    """Task 9's rule, asserted here too: the tier's name is enforced, not claimed."""
    with pytest.raises(ValueError, match="no reverser"):
        registry.register(
            SkillSpec(
                name="test.move",
                tier=RiskTier.reversible,
                capabilities=frozenset({Capability.surface_write}),
                argument_schema={},
                handler=noop,
                description="move something",
            )
        )


def test_a_skill_context_cannot_reach_the_minter_or_the_policy(tmp_path) -> None:
    context = SkillContext(
        session=session_for(), brokers={}, audit=AuditLog(tmp_path / "audit.jsonl")
    )
    for forbidden in ("minter", "registry", "policy", "credentials", "sessions"):
        assert not hasattr(context, forbidden), f"SkillContext exposes {forbidden}"
    assert set(vars(context)) == {"session", "brokers", "audit", "now_s"}
