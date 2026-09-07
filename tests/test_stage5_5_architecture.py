"""Stage 5.5 Task 11: the hard gate to Stage 6A, asserted by reading the source.

One sentence carries this file: **no code path may produce a `PASS` from a language-model
output.** Stage 6A puts this desk in a factory, where a verdict is a document somebody may
have to defend years later, so the claim has to be structural rather than remembered — a
model cannot be trusted not to be persuasive, and a reviewer cannot be trusted to notice the
import that would let it be.

Nine assertions, each naming the rule it protects:

- `core/verify/` imports no model, provider or listener.
- No verifier accepts free text, and `VerificationContext` carries none.
- A `Verdict` is constructed in exactly two places.
- No verifier method returns `bool`, because two values cannot carry three outcomes.
- The strings `"PASS"` and `"FAIL"` do not appear in `ai/` or `core/listen/`, so no prompt
  and no router can even name a verdict.
- No registered skill constructs a `Verdict`; the two that record one go through the service.
- Every comparison against an `Outcome` member is an enumerated identity check.
- No verifier writes to the world timeline it judges over.
- Verification did not move a Stage 0 latency budget.

Every negative assertion is paired with a positive one over the same walk, because a mistyped
directory, an empty import list or a matcher that found nothing would otherwise satisfy the
whole file — the failure this repository has made twenty-two times.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import get_type_hints

import pytest

from core.do.registry import SkillRegistry
from core.do.skills import register_builtin_skills
from core.do.untrusted import UntrustedText
from core.guidance import skills as guidance_skills
from core.guidance.controller import GuidanceController
from core.guidance.loader import load_procedure
from core.guidance.models import ProcedureStep
from core.surface.store import SceneStore
from core.telemetry import STAGE0_BUDGETS, LatencyRecorder
from core.verify import skills as verify_skills
from core.verify.base import VerificationContext, Verifier
from core.verify.registry import PENDING_KINDS, VERIFIERS
from core.verify.service import VerificationService
from tests.test_stage5_controller import FIXTURE, CountingHub, FakeHost, session

REPO = Path(__file__).resolve().parent.parent
VERIFY = REPO / "core" / "verify"
CORE = REPO / "core"
SERVER = REPO / "apps" / "spatial_server"
AI = REPO / "ai"
LISTEN = REPO / "core" / "listen"

# A model, a provider or a spoken turn reached from a verifier would be the one import that
# makes "no code path can produce a PASS from a language-model output" untrue.
FORBIDDEN_MODULES = ("ai", "providers", "core.listen")

# The only two modules that may construct a `Verdict`: the base class's `_mint`, which is
# handed the calibration id, the p95 error and the clock, and the service, which signs an
# operator's or an approver's resolution. Anywhere else bypasses those invariants.
VERDICT_SITES = ("core/verify/base.py", "core/verify/service.py")

# Every identity comparison against an `Outcome` member in production, enumerated so that a
# tenth one is a visible diff rather than a silent regression.
OUTCOME_COMPARISONS = {
    ("core/verify/models.py", "self.outcome is Outcome.PASS"),
    ("core/verify/models.py", "outcome is Outcome.UNCERTAIN"),
    ("core/verify/models.py", "outcome is not Outcome.UNCERTAIN"),
    ("core/verify/record.py", "outcome is Outcome.FAIL"),
    ("core/verify/record.py", "outcome is Outcome.UNCERTAIN"),
    ("core/verify/service.py", "outcome is Outcome.UNCERTAIN"),
    ("core/verify/service.py", "prior.outcome is Outcome.PASS"),
    ("core/verify/service.py", "prior.outcome is Outcome.FAIL"),
    ("core/verify/service.py", "verdict.outcome is Outcome.FAIL"),
    ("core/verify/service.py", "verdict.outcome is Outcome.UNCERTAIN"),
    ("core/verify/service.py", "entry.verdict.outcome is Outcome.FAIL"),
    ("core/verify/service.py", "outcome is Outcome.PASS"),
    ("core/verify/service.py", "outcome is Outcome.FAIL"),
    # Stage 6A telemetry: an `UNCERTAIN` event carries a reason and no other outcome may, so
    # the pilot's breakdown by reason cannot be built from an outcome nobody explained.
    ("core/telemetry/pilot.py", "self.outcome is Outcome.UNCERTAIN"),
    # Stage 12's two readers, and the reason they are in this module rather than in the runtime
    # that asks: both reduce three states to "does a person still owe this step an answer", and
    # the package that wants the answer may not name an `Outcome` at all. Neither *produces*
    # one — a `bool` about who decides is not a judgement about a unit.
    ("apps/spatial_server/verify_runtime.py", "standing.verdict.outcome is not Outcome.PASS"),
    ("apps/spatial_server/verify_runtime.py", "standing.outcome is Outcome.PASS"),
}


def modules(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)


def parsed(directory: Path, minimum: int) -> list[tuple[Path, ast.Module]]:
    found = modules(directory)
    # A mistyped directory would otherwise make every walk below vacuously true.
    assert len(found) >= minimum, found
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in found]


def imported_modules(tree: ast.Module) -> set[str]:
    """Every imported module path, at any scope, so a function-scope import cannot hide."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.add(node.module)
    return names


def relative(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def test_verify_never_imports_ai_providers_or_listen() -> None:
    """No code path may produce a `PASS` from a language-model output."""
    walked = parsed(VERIFY, 14)
    every_module: set[str] = set()
    for path, tree in walked:
        imported = imported_modules(tree)
        every_module |= imported
        for name in imported:
            root = name.split(".")[0]
            assert root not in ("ai", "providers"), f"{path.name} imports {name}"
            for forbidden in FORBIDDEN_MODULES:
                assert name != forbidden and not name.startswith(f"{forbidden}."), (
                    f"{path.name} imports {name}"
                )

    # The positive half: the walk really did read imports, and found the ones verification
    # is supposed to have. An `imported_modules` returning `set()` would pass the loop above.
    assert "core.verify.models" in every_module
    assert "core.desk_sense.normalize" in every_module
    assert "core.do.untrusted" in every_module  # the one text seam, and it is wrapped
    assert len(every_module) > 20


def test_no_verifier_accepts_free_text() -> None:
    """A verifier that can read a model's explanation is a verifier a model can steer."""
    subclasses = sorted(VERIFIERS.values(), key=lambda verifier: verifier.name)
    # Every registered kind, and no pending ones left to register.
    assert len(subclasses) == 7, [verifier.name for verifier in subclasses]
    assert PENDING_KINDS == frozenset()

    for verifier in subclasses:
        assert isinstance(verifier, Verifier), verifier
        hints = get_type_hints(type(verifier)._observe)
        assert set(hints) == {"expected", "context", "region_mm", "return"}, verifier.name
        for parameter, annotation in hints.items():
            assert annotation is not str, f"{verifier.name}._observe({parameter}: str)"
            assert annotation is not UntrustedText, f"{verifier.name} reads {parameter}"

    # And the context they are all handed carries no text and no session either. The one
    # field that carries a payload wraps it: `ScanResult.text` is `UntrustedText`.
    context_hints = get_type_hints(VerificationContext)
    assert "symbols" in context_hints
    for field, annotation in context_hints.items():
        assert annotation is not str, f"VerificationContext.{field} is free text"
        assert annotation is not UntrustedText, f"VerificationContext.{field} is untrusted"
        assert "session" not in field
        assert "prompt" not in field
        assert "explanation" not in field


def test_verdict_construction_sites_are_enumerated() -> None:
    """A verdict minted anywhere else bypasses the invariants `_mint` enforces."""
    sites: list[str] = []
    for path, tree in parsed(CORE, 200):
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Verdict"
            ):
                sites.append(relative(path))
    assert sorted(set(sites)) == sorted(VERDICT_SITES), sorted(set(sites))
    # The positive half: three real construction sites, so a matcher that found none — or a
    # `Verdict` that had been renamed out from under this test — cannot pass.
    assert len(sites) == 3, sites

    # And nothing under `apps/` constructs one at all: a route that minted a verdict would
    # be a second way to record a judgement, outside the service and outside the gateway.
    for path, tree in parsed(SERVER, 30):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Verdict", relative(path)


def test_no_public_verifier_method_returns_bool() -> None:
    """Two values cannot carry three outcomes; a `bool` here would collapse `UNCERTAIN`."""
    judging = ("verify", "_observe", "check", "may_advance")
    seen: list[str] = []
    for path, tree in parsed(VERIFY, 14):
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name not in judging:
                continue
            seen.append(f"{path.name}:{node.name}")
            returns = node.returns
            assert returns is not None, f"{path.name}:{node.name} has no return annotation"
            assert ast.unparse(returns) != "bool", f"{path.name}:{node.name} -> bool"

    # The positive half: the walk found every `_observe` and the two `verify` entry points.
    assert len([name for name in seen if name.endswith(":_observe")]) == 8, seen
    assert "base.py:verify" in seen
    assert "service.py:check" in seen

    # And the one place a bool would be most tempting returns a reason instead: `may_advance`
    # answers with the sentence an operator reads, or `None`.
    hints = get_type_hints(VerificationService.may_advance)
    assert hints["return"] == (str | None)


def test_pass_never_appears_in_the_ai_or_listen_packages() -> None:
    """No prompt and no router may even name a verdict, let alone write one."""
    verdict_words = {"PASS", "FAIL", "UNCERTAIN"}
    constants: list[str] = []
    for directory, minimum in ((AI, 8), (LISTEN, 12)):
        for path, tree in parsed(directory, minimum):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                constants.append(node.value)
                assert node.value not in verdict_words, f"{relative(path)} names {node.value!r}"

    # The positive half: the walk really did read string constants, thousands of them
    # including prompt and phrase text. A parser that found none would satisfy the loop.
    assert len(constants) > 300, len(constants)
    assert any("wake" in value for value in constants)


def test_the_gateway_has_no_skill_that_writes_a_verdict_directly() -> None:
    """Every recorded verdict goes through `VerificationService`, which asks the invariants."""
    registry = SkillRegistry()
    register_builtin_skills(registry)
    guidance_skills.register(registry)
    verify_skills.register(registry)

    names = registry.names()
    # The positive half first: the registry really is populated, and holds the skills whose
    # handlers this test is about. An empty registry would satisfy every loop below.
    assert len(names) > 10, names
    assert {"verify.check", "verify.resolve", "verify.seal", "guidance.load"} <= set(names)

    minting: list[str] = []
    for spec in registry.specs():
        source = inspect.getsource(spec.handler)
        assert "Verdict(" not in source, f"{spec.name} constructs a Verdict"
        if "verdict" in source.lower():
            minting.append(spec.name)
        module = inspect.getmodule(spec.handler)
        assert module is not None
        assert "verify.base" not in module.__name__

    # And the two that record one name the service rather than the verifier: a handler that
    # called a `Verifier` itself would skip `check`'s "was this step observable at all".
    assert set(minting) <= {"verify.check", "verify.discard_check", "verify.resolve"}, minting
    check = inspect.getsource(registry.get("verify.check").handler)
    assert "broker" in check
    assert "verifier_for" not in check


def test_uncertain_is_never_collapsed() -> None:
    """`!= Outcome.FAIL` reads `UNCERTAIN` as a pass. There is no such comparison."""
    identity: set[tuple[str, str]] = set()
    for directory, minimum in ((CORE, 200), (SERVER, 30)):
        for path, tree in parsed(directory, minimum):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                for operator, comparator in zip(node.ops, node.comparators, strict=True):
                    rendered = ast.unparse(comparator)
                    if rendered not in ("Outcome.PASS", "Outcome.FAIL", "Outcome.UNCERTAIN"):
                        continue
                    assert isinstance(operator, (ast.Is, ast.IsNot)), (
                        f"{relative(path)} compares to {rendered} with "
                        f"{type(operator).__name__}: a three-state value needs identity"
                    )
                    identity.add((relative(path), ast.unparse(node)))

    # The positive half, and the enumeration: exactly these sites, so a tenth comparison
    # anywhere in `core/` or `apps/` shows up as a diff on this list.
    assert identity == OUTCOME_COMPARISONS, sorted(identity ^ OUTCOME_COMPARISONS)


def test_no_verifier_writes_to_the_world_timeline() -> None:
    """A verifier that can write the history it judges can manufacture its own evidence.

    The timeline is written by perception, touch and the audited gateway only (spec §2.5).
    """
    read_attributes: set[str] = set()
    for path, tree in parsed(VERIFY, 14):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                receiver = ast.unparse(node.func.value)
                assert not (node.func.attr == "append" and "timeline" in receiver), (
                    f"{path.name} appends to {receiver}"
                )
            if isinstance(node, ast.Attribute):
                # Every read *of* a timeline, and every read *off* one.
                if node.attr == "timeline":
                    read_attributes.add("timeline")
                elif isinstance(node.value, ast.Name) and node.value.id == "timeline":
                    read_attributes.add(node.attr)
            for target in getattr(node, "targets", []):
                if isinstance(target, ast.Attribute):
                    assert target.attr != "timeline", f"{path.name} assigns a timeline"

    # The positive half: the package really does reach the timeline, through the query side
    # of it. A walk that found nothing to look at would satisfy every assertion above.
    assert "timeline" in read_attributes  # `context.timeline`, handed over by the base class
    assert "for_region" in read_attributes  # the read that a temporal verdict rests on
    assert {"max_age_s", "max_events", "oldest_at_s"} <= read_attributes  # both bounds
    assert "append" not in read_attributes
    temporal = (VERIFY / "temporal.py").read_text(encoding="utf-8")
    assert "presence_history" in temporal
    assert "def append" not in temporal


@pytest.mark.asyncio
async def test_verification_did_not_move_a_stage_0_budget() -> None:
    """A redraw with a verdict holding the procedure is still a Stage 0 `scene_diff`.

    Measured, not asserted: the recorder is read for a percentile, and a redraw that recorded
    nothing fails on `samples`, the way `LatencyBudget.check` already fails an unmeasured one.
    """
    # The budgets themselves are unchanged — five stages have not loosened one.
    limits = {budget.name: budget.limit_ms for budget in STAGE0_BUDGETS}
    assert limits == {
        "scene_diff": 10.0,
        "ws_transport": 10.0,
        "browser_update": 10.0,
        "projector_update": 30.0,
        "end_to_end": 100.0,
        "full_snapshot": 500.0,
        "reconnect_resync": 1000.0,
    }

    class HoldingGate:
        """An `AdvanceGate` that refuses every step, so the gate really is consulted."""

        def __init__(self) -> None:
            self.asked = 0

        def may_advance(self, step: ProcedureStep) -> str | None:
            self.asked += 1
            return f"Step {step.ordinal} has not been verified."

    gate = HoldingGate()
    recorder = LatencyRecorder()
    store = SceneStore(recorder=recorder)
    document = load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))
    controller = GuidanceController(
        FakeHost(document.total_steps), None, store, CountingHub(), gate=gate
    )
    await controller.load(document)
    # And a refusal is a redraw too: the gate holds step one, the message on the desk gains
    # the reason, and that mutation is on the same budget as the step that was drawn.
    assert await controller.advance(session()) is not None

    result = next(item for item in STAGE0_BUDGETS if item.name == "scene_diff").check(recorder)
    assert result.samples >= 1
    assert result.measured_ms > 0.0
    assert result.measured_ms < 10.0
    assert result.ok
    # And the gate was asked, so this measured the path a verified desk really takes.
    assert gate.asked >= 1
