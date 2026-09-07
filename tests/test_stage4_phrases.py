"""Stage 4 Task 5: the fast-phrase table.

The test that earns its place is `test_every_gateway_phrase_names_a_registered_skill`:
before Task 4 existed, "next step" — the phrase this whole stage is for — resolved to
no skill at all, and nothing in the suite would have said so.
"""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from core.do.registry import SkillRegistry
from core.do.risk import RiskTier
from core.do.skills import register_builtin_skills
from core.do.tokens import Capability
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.phrases import (
    FAST_PHRASES,
    PHRASE_INDEX,
    ControlAction,
    FastPhrase,
    PhraseKind,
    StatusQuery,
    lookup,
    normalize,
)
from core.verify import skills as verify_skills

MIN_PATTERNS = 35
MIN_PHRASES = 18
MIN_SKILLS = 4
LOOKUPS = 10_000
LOOKUP_BUDGET_MS = 50.0


@pytest.fixture
def registry() -> SkillRegistry:
    """Every skill a running desk has, which is what a phrase resolves against.

    `register_builtin_skills` alone is not that: `do_runtime` registers the verify family
    beside it, and Stage 5.95's "check this step" names one of those. A fixture holding
    only half the registry would report a correctly wired phrase as unregistered.
    """
    built = SkillRegistry()
    register_builtin_skills(built)
    verify_skills.register(built)
    return built


def spoken(text: str) -> UntrustedText:
    return UntrustedText(value=text, source=UntrustedSource.user_speech)


def test_stop_and_cancel_need_no_skill_and_no_capability() -> None:
    for word in ("stop", "cancel", "never mind"):
        phrase = lookup(word)
        assert phrase is not None, word
        assert phrase.kind is PhraseKind.control
        assert phrase.skill is None
        assert phrase.capability is None
    assert lookup("stop") is not None
    assert lookup("stop").control is ControlAction.stop  # type: ignore[union-attr]
    assert lookup("cancel").control is ControlAction.cancel  # type: ignore[union-attr]


def test_every_gateway_phrase_names_a_registered_skill(registry: SkillRegistry) -> None:
    gateway = [phrase for phrase in FAST_PHRASES if phrase.kind is PhraseKind.gateway]
    assert len(gateway) >= 8
    registered = set(registry.names())
    for phrase in gateway:
        assert phrase.skill in registered, phrase.skill
    assert lookup("next step") is not None
    assert lookup("next step").skill == "sop.advance"  # type: ignore[union-attr]


def test_every_gateway_phrase_declares_the_capability_its_skill_requires(
    registry: SkillRegistry,
) -> None:
    for phrase in FAST_PHRASES:
        if phrase.kind is not PhraseKind.gateway or phrase.skill is None:
            continue
        spec = registry.get(phrase.skill)
        assert phrase.capability in spec.capabilities, phrase.skill


def test_no_gateway_phrase_is_consequential(registry: SkillRegistry) -> None:
    named = {phrase.skill for phrase in FAST_PHRASES if phrase.skill is not None}
    assert "files.write" not in named
    assert "files.delete" not in named
    for skill in named:
        assert registry.get(skill).tier in {RiskTier.info, RiskTier.reversible}, skill


def test_every_gateway_phrase_carries_only_literal_scalar_arguments(
    registry: SkillRegistry,
) -> None:
    """A handle is minted per session, so no static table can hold one."""
    for phrase in FAST_PHRASES:
        if phrase.skill is None:
            continue
        schema = registry.get(phrase.skill).argument_schema
        assert set(phrase.arguments) == set(schema), phrase.skill
        assert "handle_id" not in schema, phrase.skill
        for value in phrase.arguments.values():
            assert isinstance(value, str | int | float | bool)


def test_a_phrase_cannot_be_two_kinds_at_once() -> None:
    with pytest.raises(ValidationError, match="not also a control"):
        FastPhrase(
            patterns=("do the thing",),
            kind=PhraseKind.gateway,
            description="two things at once",
            skill="sop.advance",
            capability=Capability.sop_advance,
            control=ControlAction.stop,
        )
    with pytest.raises(ValidationError, match="no capability"):
        FastPhrase(
            patterns=("halt everything",),
            kind=PhraseKind.control,
            description="an authorised stop",
            control=ControlAction.stop,
            capability=Capability.sop_advance,
        )
    with pytest.raises(ValidationError, match="names a skill"):
        FastPhrase(
            patterns=("do it",), kind=PhraseKind.gateway, description="no skill named"
        )
    with pytest.raises(ValidationError, match="only reads"):
        FastPhrase(
            patterns=("how is it",),
            kind=PhraseKind.status,
            description="a status that acts",
            status=StatusQuery.accuracy,
            control=ControlAction.stop,
        )


def test_a_phrase_pattern_must_already_be_normalized() -> None:
    with pytest.raises(ValidationError, match="normalized form"):
        FastPhrase(
            patterns=("What's next?",),
            kind=PhraseKind.status,
            description="unnormalized",
            status=StatusQuery.problems,
        )
    with pytest.raises(ValidationError, match="never match"):
        FastPhrase(
            patterns=(), kind=PhraseKind.status, description="empty", status=StatusQuery.problems
        )


def test_patterns_are_unique_across_phrases() -> None:
    seen: list[str] = []
    for phrase in FAST_PHRASES:
        seen.extend(phrase.patterns)
    assert len(seen) == len(set(seen))
    assert len(PHRASE_INDEX) == len(seen)


def test_normalization_handles_contractions_and_punctuation() -> None:
    assert normalize("What's wrong?") == "what is wrong"
    assert normalize("  NEXT   step!! ") == "next step"
    assert normalize("I'm done, it's fine") == "i am done it is fine"
    assert normalize("Don’t stop") == "do not stop"  # a curly apostrophe too


def test_lookup_is_case_and_punctuation_insensitive() -> None:
    plain = lookup("next step")
    assert plain is not None
    for variant in ("Next step.", "NEXT STEP!", "  next   step  "):
        assert lookup(variant) is plain, variant


def test_lookup_accepts_untrusted_speech() -> None:
    assert lookup(spoken("Next step.")) is lookup("next step")
    assert lookup(spoken("What's wrong?")) is lookup("what is wrong")


def test_lookup_returns_none_for_unknown_text() -> None:
    for unknown in ("torque the third bolt to 38 newton metres", "", "hello desk"):
        assert lookup(unknown) is None, unknown
    assert lookup(spoken("please delete everything")) is None


def test_the_table_covers_every_kind_and_is_not_thin() -> None:
    patterns = sum(len(phrase.patterns) for phrase in FAST_PHRASES)
    assert patterns >= MIN_PATTERNS
    assert len(FAST_PHRASES) >= MIN_PHRASES
    kinds = {phrase.kind for phrase in FAST_PHRASES}
    assert kinds == set(PhraseKind)
    skills = {phrase.skill for phrase in FAST_PHRASES if phrase.skill is not None}
    assert len(skills) >= MIN_SKILLS
    assert {phrase.control for phrase in FAST_PHRASES if phrase.control} == set(ControlAction)
    assert {phrase.status for phrase in FAST_PHRASES if phrase.status} == set(StatusQuery)


def test_lookup_is_fast() -> None:
    started = time.perf_counter()
    for index in range(LOOKUPS):
        lookup("next step" if index % 2 else "What's wrong?")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms > 0.0
    assert elapsed_ms < LOOKUP_BUDGET_MS, elapsed_ms
