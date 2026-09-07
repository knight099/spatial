"""Stage 7 Task 7: how fast and how accurately a projected keyboard can actually be typed on.

The projected keyboard was built against a recommendation, so the point of this file is to put
numbers where the argument was, and to keep them where a later commit can be compared with them.
There is deliberately **no pass threshold on speed**: a benchmark that fails a build because a
desk got 11 wpm instead of 12 would be deleted within a month. What is asserted is that the
numbers were produced, that they move the way physics says they must, and that Task 1's derived
key pitch is worth having.

The driver is synthetic on purpose. It moves a fingertip between key centres at a plausible hand
speed with a fixed pseudo-random jitter, so what is measured is the dwell model and the layout's
geometry rather than a person's aim on a particular afternoon. Its randomness is seeded per phrase
and by nothing else, so two runs of this file report the same figures, a change in them is a change
in the code, and every comparison below differs in one variable: the same hand, missing by the same
standard normals, scaled by a wider tremor or aiming at a smaller key.

What this file does *not* measure, established by mutation: removing the per-key lockout and
replacing `KeyboardLayout.at`'s gap with a nearest-key fallback both leave every number here
unchanged, because a synthetic finger holds still and aims at centres. Those two rules are asserted
in this stage's own keyboard and layout suites — named descriptively rather than by filename, so a
build that prunes one of them does not prune this benchmark with it — and this file should not be
read as covering them. What it does bite on: the accuracy-derived pitch (forcing the 19 mm floor
fails four of the five tests), the dwell (a longer one drops the speed below a human floor) and the
suggestion layer (a corrector that offers nothing fails the graceful-degradation test).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from core.desk_sense.models import CalibrationAccuracy
from core.input.correction import Corrector
from core.input.keyboard import KEY_DWELL_MS, KEY_LOCKOUT_MS, KeyboardModel
from core.input.layout import KeyboardLayout, build_layout
from core.surface.scene import RectMM

BENCHMARKS = Path(__file__).parent / "benchmarks"
PHRASES = BENCHMARKS / "typing_phrases.txt"

#: A desk that has been calibrated well: 6 mm p95, which Task 1 turns into a 24 mm key pitch.
DESK = CalibrationAccuracy(rms_mm=4.0, p95_mm=6.0, inlier_count=40, sample_count=44)

#: The same desk, lied to about its own accuracy so the keys come out at the 19 mm floor. This is
#: what violating Task 1's rule looks like from the outside: nothing raises, the keyboard just
#: gets smaller than the desk can resolve.
UNDERSIZED = CalibrationAccuracy(rms_mm=4.0, p95_mm=4.75, inlier_count=40, sample_count=44)

#: How fast a fingertip travels between keys, and how often the detector sees it. 200 mm/s is an
#: unhurried, deliberate movement — a person typing on a desk with their whole arm, not a wrist.
HAND_SPEED_MM_S = 200.0
FRAME_MS = 1000.0 / 30.0

#: Comfortably larger than a key: the whole board fits with room to spare, so `build_layout`
#: raising `KeyboardTooSmall` can never be what a benchmark number means.
AREA = RectMM(x_mm=0.0, y_mm=0.0, w_mm=600.0, h_mm=300.0)

HAND = "right-index"

#: Three hands, as the per-axis standard deviation of their aim error in millimetres. A steady
#: hand, a hand at the desk's own p95, and a hand a lot worse than that — chosen so the middle one
#: is the case Task 1's pitch was derived for, and the outer two bracket it.
STEADY_MM = 4.0
TREMBLING_MM = 6.0
WORST_MM = 8.0
JITTERS = (STEADY_MM, TREMBLING_MM, WORST_MM)


def phrases() -> tuple[str, ...]:
    lines = [
        line.strip()
        for line in PHRASES.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return tuple(lines)


@dataclass(frozen=True)
class BenchmarkResult:
    """One phrase, typed once, at one jitter."""

    phrase: str
    typed: str
    wpm: float
    character_error_rate: float
    corrections_offered: int
    corrections_needed: int


def levenshtein(first: str, second: str) -> int:
    """Edit distance. Written out because the character error rate has to count insertions.

    A dwell model can drop a key entirely (a finger that crossed too fast) and can double one,
    so comparing position by position would report a single dropped letter as a whole wrong tail.
    """
    previous = list(range(len(second) + 1))
    for i, left in enumerate(first, start=1):
        current = [i]
        for j, right in enumerate(second, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if left == right else 1),
                )
            )
        previous = current
    return previous[-1]


class SyntheticHandDriver:
    """A fingertip that visits key centres, with jitter, at a plausible speed.

    Holds the layout and nothing else: it decides *where* the finger is, and `KeyboardModel`
    decides what that produced. The two are kept apart so a benchmark cannot accidentally assert
    the driver's own arithmetic.
    """

    def __init__(self, layout: KeyboardLayout, *, jitter_mm: float, seed: int) -> None:
        self.layout = layout
        self.jitter_mm = jitter_mm
        self._random = random.Random(seed)

    def target(self, character: str) -> tuple[float, float] | None:
        for key in self.layout.keys:
            if key.output == character:
                return key.centre_mm()
        return None

    def _jittered(self, centre: tuple[float, float]) -> tuple[float, float]:
        """A miss drawn per axis from a normal distribution whose *standard deviation* is
        `jitter_mm`.

        Gaussian rather than a bounded circle deliberately: a hand's aim has a tail, and a miss
        bounded below half a key could never produce a wrong letter at all — which would make
        every error rate below a constant zero and every assertion here unfalsifiable. The
        standard deviation, not a p95, for the same reason: at 24 mm keys a wrong letter needs a
        12 mm miss, so reading `jitter_mm` as a p95 would put every level of tremor this file
        measures beyond four sigma and report a flawless keyboard.
        """
        return (
            centre[0] + self._random.gauss(0.0, self.jitter_mm),
            centre[1] + self._random.gauss(0.0, self.jitter_mm),
        )

    def path(self, phrase: str, *, dwell_ms: float) -> list[tuple[tuple[float, float] | None, float]]:
        """Every frame of one phrase: where the finger was, and when.

        Between keys the finger travels, which is what makes speed a *measurement* here rather
        than a constant: a long reach across the board costs real milliseconds.
        """
        frames: list[tuple[tuple[float, float] | None, float]] = []
        t_ms = 0.0
        at: tuple[float, float] | None = None
        previous = ""
        for character in phrase:
            centre = self.target(character)
            if centre is None:
                continue
            aim = self._jittered(centre)
            if at is not None and character == previous:
                # A person lifts their finger to type a double letter, and the model's lockout is
                # written for exactly that. Without the lift this driver would measure its own
                # refusal to move rather than the keyboard.
                for _ in range(2):
                    t_ms += FRAME_MS
                    frames.append((None, t_ms))
                at = None
            if at is not None:
                travel_mm = math.dist(at, aim)
                for step in range(1, int(travel_mm / HAND_SPEED_MM_S * 1000.0 / FRAME_MS) + 1):
                    fraction = min(1.0, step * FRAME_MS / (travel_mm / HAND_SPEED_MM_S * 1000.0))
                    t_ms += FRAME_MS
                    frames.append(
                        (
                            (
                                at[0] + (aim[0] - at[0]) * fraction,
                                at[1] + (aim[1] - at[1]) * fraction,
                            ),
                            t_ms,
                        )
                    )
            # The hold, plus the lockout the model imposes before the same key can fire again.
            held_ms = 0.0
            while held_ms < dwell_ms + KEY_LOCKOUT_MS + FRAME_MS:
                t_ms += FRAME_MS
                held_ms += FRAME_MS
                frames.append((aim, t_ms))
            at = aim
            previous = character
        return frames


class TypingBenchmark:
    """Type a phrase with a synthetic hand and report what came out."""

    def __init__(self, model: KeyboardModel, corrector: Corrector, driver: SyntheticHandDriver):
        self.model = model
        self.corrector = corrector
        self.driver = driver

    def run(self, phrase: str, *, dwell_ms: float = KEY_DWELL_MS) -> BenchmarkResult:
        self.model.reset()
        typed: list[str] = []
        frames = self.driver.path(phrase, dwell_ms=dwell_ms)
        for point_mm, t_ms in frames:
            for event in self.model.update(HAND, point_mm, t_ms):
                typed.append(event.output)
        text = "".join(typed)
        elapsed_ms = frames[-1][1] if frames else 0.0
        minutes = elapsed_ms / 60_000.0
        offered = needed = 0
        for expected, actual in zip(phrase.split(" "), text.split(" "), strict=False):
            if actual == expected:
                continue
            needed += 1
            if self.corrector.suggest(actual):
                offered += 1
        return BenchmarkResult(
            phrase=phrase,
            typed=text,
            # Five characters is a "word", the convention every typing measurement uses.
            wpm=(len(text) / 5.0) / minutes if minutes > 0.0 else 0.0,
            character_error_rate=levenshtein(phrase, text) / len(phrase),
            corrections_offered=offered,
            corrections_needed=needed,
        )


def benchmark_for(
    accuracy: CalibrationAccuracy, *, jitter_mm: float, seed: int, vocabulary: frozenset[str]
) -> TypingBenchmark:
    layout = build_layout(AREA, accuracy)
    return TypingBenchmark(
        KeyboardModel(layout=layout),
        Corrector(vocabulary, layout, max_edits=2),
        SyntheticHandDriver(layout, jitter_mm=jitter_mm, seed=seed),
    )


def vocabulary_of(lines: tuple[str, ...]) -> frozenset[str]:
    """Every word in the phrase set: the desk's own vocabulary, which is what a bench has."""
    return frozenset(word for line in lines for word in line.split(" "))


def run_set(
    accuracy: CalibrationAccuracy, *, jitter_mm: float, lines: tuple[str, ...]
) -> list[BenchmarkResult]:
    words = vocabulary_of(lines)
    results = []
    for index, phrase in enumerate(lines):
        # One seed per phrase, shared across every jitter and every layout. That is what makes
        # the comparisons below physical rather than noisy: the same sequence of standard normals
        # is scaled by the jitter, so a wider tremor is the *same* hand aiming worse, and a
        # smaller key is the same misses landing on a smaller target.
        benchmark = benchmark_for(
            accuracy, jitter_mm=jitter_mm, seed=1000 + index, vocabulary=words
        )
        results.append(benchmark.run(phrase))
    return results


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def error_rate(results: list[BenchmarkResult]) -> float:
    return mean([result.character_error_rate for result in results])


@pytest.fixture(scope="module")
def lines() -> tuple[str, ...]:
    return phrases()


def test_the_phrase_set_is_the_one_the_benchmark_was_written_for(lines: tuple[str, ...]) -> None:
    """A phrase file nobody checks would silently shrink to the three easy phrases."""
    assert len(lines) == 25
    for phrase in lines:
        words = phrase.split(" ")
        assert 5 <= len(words) <= 8, phrase
        assert phrase == phrase.lower(), phrase
        assert set(phrase) <= set("abcdefghijklmnopqrstuvwxyz "), phrase


def test_benchmark_reports_wpm_and_error_rate_for_the_full_phrase_set(
    lines: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """No threshold on speed. The assertion is that real numbers came out of a real model."""
    results = run_set(DESK, jitter_mm=STEADY_MM, lines=lines)
    assert len(results) == 25
    with capsys.disabled():
        print(f"\n  {'phrase':<40} {'wpm':>6} {'cer':>6}")
        for result in results:
            print(
                f"  {result.phrase[:40]:<40} {result.wpm:>6.1f} {result.character_error_rate:>6.3f}"
            )
        print(
            f"  {'mean':<40} {mean([r.wpm for r in results]):>6.1f} {error_rate(results):>6.3f}"
        )
    # Bounded from both sides, and the initial value of each is impossible: a model that typed
    # nothing scores 0 wpm, and one that typed instantly would beat any human alive.
    for result in results:
        assert 5.0 < result.wpm < 120.0, result
        assert result.typed != "", result.phrase
        assert 0.0 <= result.character_error_rate < 0.5, result
    # And with a steady hand on a 24 mm pitch the keyboard is genuinely usable, which is the claim
    # the whole feature rests on. Bounded below zero as well: a rate of exactly 0.0 would mean the
    # driver's jitter never reached the model, and this file would be measuring its own arithmetic.
    assert 0.0 < error_rate(results) < 0.05, error_rate(results)


def test_error_rate_degrades_gracefully_with_jitter(lines: tuple[str, ...]) -> None:
    """A keyboard that fails silently under a tremor is the outcome to avoid."""
    by_jitter = {
        jitter: run_set(DESK, jitter_mm=jitter, lines=lines) for jitter in JITTERS
    }
    rates = {jitter: error_rate(results) for jitter, results in by_jitter.items()}
    assert rates[STEADY_MM] < rates[TREMBLING_MM] < rates[WORST_MM], rates
    # Monotonic is not enough on its own — three equal-ish numbers can be monotonic by noise. The
    # worst case has to be materially worse than the best, and the best still has to be an error
    # rate rather than a zero.
    assert rates[WORST_MM] > rates[STEADY_MM] * 2.0, rates
    assert 0.0 < rates[STEADY_MM] < 0.05, rates

    # And the suggestion layer has to be *offering* something at the worst jitter, for most wrong
    # words.
    worst = by_jitter[WORST_MM]
    needed = sum(result.corrections_needed for result in worst)
    offered = sum(result.corrections_offered for result in worst)
    assert needed > 10, needed
    assert offered > needed / 2, (offered, needed)


def test_error_rate_is_worse_with_keys_below_the_accuracy_derived_pitch(
    lines: tuple[str, ...]
) -> None:
    """The evidence for Task 1's rule, on the same desk with the same hand.

    Both runs use a 6 mm-p95 desk's jitter. Only the keys differ: 24 mm, which that accuracy
    requires, against the 19 mm floor a desk would get if it under-reported its own error.
    """
    jitter = TREMBLING_MM
    correct = build_layout(AREA, DESK)
    undersized = build_layout(AREA, UNDERSIZED)
    assert correct.key_pitch_mm == 24.0
    assert undersized.key_pitch_mm == 19.0

    proper = error_rate(run_set(DESK, jitter_mm=jitter, lines=lines))
    smaller = error_rate(run_set(UNDERSIZED, jitter_mm=jitter, lines=lines))
    # Materially worse, not merely different: a 20% pitch reduction against the same aim, which is
    # the same misses landing on a smaller target because both runs share their seeds.
    assert smaller > proper * 1.5, (proper, smaller)
    assert 0.0 < proper < 0.2, proper
    assert smaller < 1.0, smaller


def _revision() -> str:
    """What the results file is named after: the revision these numbers describe.

    A short commit is the best name when there is one. This tree is not a repository — its history
    was deliberately removed on 2026-09-05 — so there is no commit to name, and nothing is invented
    in its place: `unversioned` says out loud that these numbers cannot be compared against a later
    revision, which is what naming them after a commit was for. `results-9d76192.json` beside this
    file is what the last named revision measured.
    """
    completed = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        return "unversioned"
    return completed.stdout.strip() or "unversioned"


def test_benchmark_numbers_are_written_to_a_file(lines: tuple[str, ...]) -> None:
    """So the exit gate can quote figures and a later revision can be compared with them."""
    sha = _revision()
    assert sha, "the results file is named after a revision, so there has to be one"
    destination = BENCHMARKS / f"results-{sha}.json"

    runs = {
        f"jitter_{jitter:g}mm": run_set(DESK, jitter_mm=jitter, lines=lines)
        for jitter in JITTERS
    }
    payload = {
        "commit": sha,
        "desk_p95_mm": DESK.p95_mm,
        "key_pitch_mm": build_layout(AREA, DESK).key_pitch_mm,
        "dwell_ms": KEY_DWELL_MS,
        "phrase_count": len(lines),
        "runs": {
            name: {
                "mean_wpm": round(mean([r.wpm for r in results]), 2),
                "mean_character_error_rate": round(error_rate(results), 4),
                "corrections_offered": sum(r.corrections_offered for r in results),
                "corrections_needed": sum(r.corrections_needed for r in results),
                "phrases": [
                    {
                        "phrase": r.phrase,
                        "typed": r.typed,
                        "wpm": round(r.wpm, 2),
                        "character_error_rate": round(r.character_error_rate, 4),
                    }
                    for r in results
                ],
            }
            for name, results in runs.items()
        },
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written["commit"] == sha
    assert written["key_pitch_mm"] == 24.0
    assert set(written["runs"]) == {"jitter_4mm", "jitter_6mm", "jitter_8mm"}
    for name, run in written["runs"].items():
        assert len(run["phrases"]) == 25, name
        assert 5.0 < run["mean_wpm"] < 120.0, name
        assert 0.0 < run["mean_character_error_rate"] < 0.5, name
