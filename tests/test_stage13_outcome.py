"""An input that landed and an observation that failed are different outcomes.

The case the whole module exists for is `injected=True, outcome=unobserved`: the
click happened, and we cannot prove what it did. Reporting that as `failed` is
what makes a caller click twice.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.computer.models import Basis, ScreenSnapshot, ScreenUnknown, WindowInfo, screen_text
from core.computer.outcome import (
    ActionOutcome,
    ActionResult,
    Postcondition,
    UnobservedReason,
    observe_after,
    observe_version_moved,
    outcome_data,
)


def _window() -> WindowInfo:
    """Minimal window for building snapshots with a window count."""
    return WindowInfo(
        handle="window-0",
        title=screen_text("Test Window"),
        width_px=800,
        height_px=600,
    )


def _snapshot(version: int, content_hash: str, windows: int = 0) -> ScreenSnapshot:
    return ScreenSnapshot(
        observed_at_s=1.0,
        basis=Basis.pixels,
        version=version,
        content_hash=content_hash,
        windows=tuple(_window() for _ in range(windows)),
    )


def _blind() -> ScreenSnapshot:
    return ScreenSnapshot(
        observed_at_s=2.0,
        basis=Basis.pixels,
        unknown=ScreenUnknown.capture_unavailable,
    )


def test_a_moved_version_is_a_click_that_worked() -> None:
    result = observe_after(
        _snapshot(1, "aaa"),
        _snapshot(2, "bbb"),
        Postcondition.screen_version_moved,
        injected=True,
    )
    assert result.outcome is ActionOutcome.worked
    assert result.injected is True
    assert result.reason is None
    assert result.postcondition is Postcondition.screen_version_moved


def test_an_unchanged_screen_is_unobserved_and_never_failed() -> None:
    # We do not sleep in `core/`, so "nothing moved yet" and "nothing will move"
    # are indistinguishable from here. `failed` would be a claim we cannot make.
    result = observe_after(
        _snapshot(1, "aaa"),
        _snapshot(1, "aaa"),
        Postcondition.screen_version_moved,
        injected=True,
    )
    assert result.outcome is ActionOutcome.unobserved
    assert result.reason is UnobservedReason.version_did_not_move
    assert result.injected is True


def test_a_failed_capture_after_an_injected_click_is_unobserved() -> None:
    result = observe_after(
        _snapshot(1, "aaa"), _blind(), Postcondition.screen_version_moved, injected=True
    )
    assert result.outcome is ActionOutcome.unobserved
    assert result.reason is UnobservedReason.capture_failed
    assert result.injected is True


def test_an_action_that_never_injected_is_a_failure() -> None:
    # A refused click did not happen. That is the one honest `failed`.
    result = observe_after(
        _snapshot(1, "aaa"), _snapshot(1, "aaa"), None, injected=False
    )
    assert result.outcome is ActionOutcome.failed
    assert result.injected is False
    assert result.reason is None


def test_an_injected_action_with_nothing_to_look_for_is_unobserved() -> None:
    result = observe_after(_snapshot(1, "aaa"), _snapshot(2, "bbb"), None, injected=True)
    assert result.outcome is ActionOutcome.unobserved
    assert result.reason is UnobservedReason.no_expectation


def test_a_content_hash_expectation_is_judged_on_the_hash() -> None:
    # A version that moved because a capture failed in between must not satisfy a
    # hash expectation; the hash is the stricter question and is asked directly.
    unchanged = observe_after(
        _snapshot(1, "aaa"),
        _snapshot(2, "aaa"),
        Postcondition.content_hash_changed,
        injected=True,
    )
    assert unchanged.outcome is ActionOutcome.unobserved
    changed = observe_after(
        _snapshot(1, "aaa"),
        _snapshot(2, "bbb"),
        Postcondition.content_hash_changed,
        injected=True,
    )
    assert changed.outcome is ActionOutcome.worked


def test_a_window_count_expectation_is_judged_on_the_count() -> None:
    same = observe_after(
        _snapshot(1, "aaa", windows=1),
        _snapshot(2, "bbb", windows=1),
        Postcondition.window_count_changed,
        injected=True,
    )
    assert same.outcome is ActionOutcome.unobserved
    opened = observe_after(
        _snapshot(1, "aaa", windows=1),
        _snapshot(2, "bbb", windows=2),
        Postcondition.window_count_changed,
        injected=True,
    )
    assert opened.outcome is ActionOutcome.worked


def test_a_missing_before_snapshot_is_unobserved_rather_than_worked() -> None:
    result = observe_after(
        None, _snapshot(2, "bbb"), Postcondition.screen_version_moved, injected=True
    )
    assert result.outcome is ActionOutcome.unobserved
    assert result.reason is UnobservedReason.capture_failed


def test_two_version_numbers_reach_the_same_three_outcomes() -> None:
    """The reader a `GatedPointer` uses: it holds a version, never a picture."""
    moved = observe_version_moved(1, 2, Postcondition.screen_version_moved, injected=True)
    assert moved.outcome is ActionOutcome.worked
    assert moved.postcondition is Postcondition.screen_version_moved
    still = observe_version_moved(2, 2, Postcondition.screen_version_moved, injected=True)
    assert still.outcome is ActionOutcome.unobserved
    assert still.reason is UnobservedReason.version_did_not_move
    refused = observe_version_moved(2, 2, Postcondition.screen_version_moved, injected=False)
    assert refused.outcome is ActionOutcome.failed
    assert refused.injected is False


def test_a_desk_with_no_observation_source_cannot_say_what_it_did() -> None:
    # Both versions absent is "we did not look", which is `capture_failed` and not
    # a click that failed: `injected` stays `True`.
    blind = observe_version_moved(None, None, None, injected=True)
    assert blind.outcome is ActionOutcome.unobserved
    assert blind.reason is UnobservedReason.capture_failed
    assert blind.injected is True
    # One side alone is the same answer: an action needs both readings.
    half = observe_version_moved(1, None, Postcondition.screen_version_moved, injected=True)
    assert half.reason is UnobservedReason.capture_failed


def test_a_version_is_never_asked_a_question_it_cannot_answer() -> None:
    # A window count read off two integers would be a confident wrong answer, which
    # is the one thing this module exists to refuse. It raises rather than guessing.
    for unanswerable in (Postcondition.content_hash_changed, Postcondition.window_count_changed):
        with pytest.raises(ValueError, match="version"):
            observe_version_moved(1, 2, unanswerable, injected=True)
    # Paired positive: the one it can answer does not raise.
    assert (
        observe_version_moved(1, 2, Postcondition.screen_version_moved, injected=True).outcome
        is ActionOutcome.worked
    )


def test_the_data_a_handler_publishes_holds_a_reason_only_when_there_is_one() -> None:
    landed = observe_version_moved(1, 2, Postcondition.screen_version_moved, injected=True)
    assert outcome_data(landed) == {"outcome": "worked", "injected": True}
    unseen = observe_version_moved(2, 2, Postcondition.screen_version_moved, injected=True)
    assert outcome_data(unseen) == {
        "outcome": "unobserved",
        "injected": True,
        "unobserved_reason": "version_did_not_move",
    }
    refused = observe_version_moved(2, 2, Postcondition.screen_version_moved, injected=False)
    assert outcome_data(refused) == {"outcome": "failed", "injected": False}


def test_the_unobserved_outcome_and_its_reason_are_tied_together() -> None:
    with pytest.raises(ValidationError):
        ActionResult(outcome=ActionOutcome.unobserved, injected=True, reason=None)
    with pytest.raises(ValidationError):
        ActionResult(
            outcome=ActionOutcome.worked,
            injected=True,
            reason=UnobservedReason.capture_failed,
        )


def test_the_three_outcomes_are_not_the_verify_vocabulary() -> None:
    # `PASS`/`FAIL`/`UNCERTAIN` in this package would be the first step towards a
    # screen-derived verdict, which the Stage 11 gate exists to prevent.
    #
    # The check is on `core/verify/`'s *vocabulary*, not on the substring
    # `"Outcome."` — `ActionOutcome.worked` contains it, so forbidding the
    # substring only ever bought `self.outcome.value == "unobserved"` in place of
    # an identity check, which is the precise anti-pattern CLAUDE.md forbids.
    assert {member.value for member in ActionOutcome} == {
        "worked",
        "failed",
        "unobserved",
    }
    source = Path("core/computer/outcome.py").read_text(encoding="utf-8")
    for forbidden in (
        '"PASS"',
        '"FAIL"',
        '"UNCERTAIN"',
        "Outcome.PASS",
        "Outcome.FAIL",
        "Outcome.UNCERTAIN",
        "Verdict",
    ):
        assert forbidden not in source
    # The paired positive over the same text: this module really does name its own
    # three members, so the absences above are about the words and not an empty read.
    for present in ("ActionOutcome.worked", "ActionOutcome.failed", "ActionOutcome.unobserved"):
        assert present in source


def test_nothing_in_this_module_imports_verification_at_any_scope() -> None:
    """`ast`, not grep: the module docstring names `core/verify/` on purpose.

    A substring list cannot see an import inside a function body, which is exactly
    where one would be added — every runtime import in this package is deferred.
    """
    tree = ast.parse(Path("core/computer/outcome.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    for module in imported:
        assert not module.startswith("core.verify"), module
    # Paired positive over the same walk: it found the imports this module has, so
    # the absence above is a fact about `core.verify` and not about an empty set.
    assert "core.computer.models" in imported
    assert "core.computer.models.ScreenSnapshot" in imported


def test_no_production_type_ignore_under_apps_or_core() -> None:
    """CLAUDE.md's audit grep, as an assertion.

    A `type: ignore` is how a broken annotation passes mypy, so `python3 -m mypy .`
    being green says nothing on its own — the grep is the only thing that catches
    it, and a grep nobody runs catches nothing.
    """
    repo_root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    scanned = 0
    for directory in ("apps", "core"):
        root = repo_root / directory
        assert root.is_dir(), f"expected {directory}/ to exist at {root}"
        for path in sorted(root.rglob("*.py")):
            scanned += 1
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if "type: ignore" in line:
                    offenders.append(f"{path.relative_to(repo_root)}:{number}")
    # Bounded from below as well: zero files scanned would satisfy an empty list.
    assert scanned > 300, scanned
    assert offenders == [], f"# type: ignore in production: {offenders}"


def test_the_three_unobserved_reasons_do_not_collapse() -> None:
    assert len(list(UnobservedReason)) == 3
    assert len(list(Postcondition)) == 3


def test_nothing_here_sleeps() -> None:
    source = Path("core/computer/outcome.py").read_text(encoding="utf-8")
    for forbidden in ("sleep", "import time", "monotonic", "asyncio"):
        assert forbidden not in source
