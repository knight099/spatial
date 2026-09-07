"""Stage 9 Task 3 — "did it work" answered by reading the desk.

Each condition is exercised three ways, because two of the three are where the dishonesty
would live: the change happened, the change did not happen, and *nobody could say*. The third
is the one an accidentally-passing test loses — a `None` scene version or an empty verdict list
looks exactly like a desk that was not touched, so every condition here is asserted `False` for
it explicitly rather than left to a default.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.agent.postconditions import (
    DEFAULT_POST_CONDITIONS,
    DeskReading,
    HandleExists,
    NothingObservable,
    SceneVersionMoved,
    TimelineEventAppeared,
    VerdictRecorded,
    post_condition_for,
    read_desk,
)
from core.world.timeline import EventKind, Timeline, TimelineEvent

MODULE = Path("core/agent/postconditions.py")


class FakeScene:
    """A version and nothing else — the narrow read `SceneStore` satisfies."""

    def __init__(self, version: int = 7) -> None:
        self.version = version

    def bump(self) -> None:
        self.version += 1


class FakeHandles:
    def __init__(self, *handles: str) -> None:
        self._handles: dict[str, tuple[str, ...]] = {"session-1": handles}

    def handles(self, session_id: str) -> tuple[str, ...]:
        return self._handles.get(session_id, ())

    def mint(self, handle_id: str) -> None:
        self._handles["session-1"] = (*self._handles["session-1"], handle_id)


class FakeVerification:
    def __init__(self) -> None:
        self._verdicts: dict[str, str] = {}

    def step_verdicts(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._verdicts.items()))

    def record(self, step_id: str, verdict: str) -> None:
        self._verdicts[step_id] = verdict


def test_a_scene_that_did_not_move_did_not_work() -> None:
    scene = FakeScene(version=7)
    before = read_desk(now_s=1.0, scene=scene)
    unmoved = read_desk(now_s=2.0, scene=scene)
    scene.bump()
    after = read_desk(now_s=3.0, scene=scene)

    condition = SceneVersionMoved()
    assert before.scene_version == 7
    assert unmoved.scene_version == 7
    assert after.scene_version == 8
    assert condition.holds(before=before, after=unmoved) is False
    assert condition.holds(before=before, after=after) is True
    # Backwards is not "moved" either: the store's version only ever increases, so a lower
    # one is a different store and not this action's effect.
    assert condition.holds(before=after, after=before) is False


def test_an_unknown_scene_version_is_not_a_success() -> None:
    """No surface connected is not a drawn panel, however much a model says it is."""
    silent = read_desk(now_s=1.0)
    assert silent.scene_version is None
    assert SceneVersionMoved().holds(before=silent, after=silent) is False
    # And half-known is still unknown, in both directions.
    known = read_desk(now_s=2.0, scene=FakeScene(version=99))
    assert SceneVersionMoved().holds(before=silent, after=known) is False
    assert SceneVersionMoved().holds(before=known, after=silent) is False


def test_a_handle_that_was_already_there_is_not_this_action_s_work() -> None:
    handles = FakeHandles("panel-old")
    before = read_desk(now_s=1.0, handles=handles, session_id="session-1")
    handles.mint("panel-new")
    after = read_desk(now_s=2.0, handles=handles, session_id="session-1")

    assert before.handles == ("panel-old",)
    assert after.handles == ("panel-old", "panel-new")
    assert HandleExists("panel-new").holds(before=before, after=after) is True
    # Present on both sides: nothing changed, so nothing is verified.
    assert HandleExists("panel-old").holds(before=before, after=after) is False
    assert HandleExists("panel-missing").holds(before=before, after=after) is False
    # A different session's handles are not this session's: the wrong id reads as none.
    elsewhere = read_desk(now_s=3.0, handles=handles, session_id="session-2")
    assert elsewhere.handles == ()
    assert HandleExists("panel-new").holds(before=before, after=elsewhere) is False


def test_a_verdict_appearing_is_the_change_and_its_content_is_not() -> None:
    """The condition asks whether a verdict was recorded — never which one."""
    verification = FakeVerification()
    verification.record("step-1", "PASS")
    before = read_desk(now_s=1.0, verification=verification)
    verification.record("step-2", "FAIL")
    after = read_desk(now_s=2.0, verification=verification)

    assert before.verdict_for("step-1") == "PASS"
    assert before.verdict_for("step-2") is None
    assert VerdictRecorded("step-2").holds(before=before, after=after) is True
    # A `FAIL` verifies the action just as a `PASS` does: a post-condition that preferred one
    # would be a way for a plan to demand it.
    assert after.verdict_for("step-2") == "FAIL"
    # Unchanged means unverified, even though a verdict is sitting right there.
    assert VerdictRecorded("step-1").holds(before=before, after=after) is False
    assert VerdictRecorded("step-9").holds(before=before, after=after) is False
    # A verdict that changed for the same step does verify — rework is a real change.
    verification.record("step-1", "FAIL")
    reworked = read_desk(now_s=3.0, verification=verification)
    assert VerdictRecorded("step-1").holds(before=before, after=reworked) is True


def test_an_event_already_on_the_timeline_is_not_a_new_one() -> None:
    timeline = Timeline()
    timeline.append(TimelineEvent(kind=EventKind.object_appeared, at_s=1.0, object_id="obj-1"))
    before = read_desk(now_s=2.0, timeline=timeline)
    timeline.append(TimelineEvent(kind=EventKind.object_moved, at_s=3.0, object_id="obj-1"))
    after = read_desk(now_s=4.0, timeline=timeline)

    assert len(before.event_keys) == 1
    assert len(after.event_keys) == 2
    assert TimelineEventAppeared("object_moved").holds(before=before, after=after) is True
    assert TimelineEventAppeared("object_appeared").holds(before=before, after=after) is False
    assert TimelineEventAppeared("object_lost").holds(before=before, after=after) is False
    # A *second* event of a kind already seen is still new — the keys carry the moment.
    timeline.append(TimelineEvent(kind=EventKind.object_appeared, at_s=5.0, object_id="obj-2"))
    again = read_desk(now_s=6.0, timeline=timeline)
    assert len(again.event_keys) == 3
    assert TimelineEventAppeared("object_appeared").holds(before=before, after=again) is True


def test_an_unlisted_skill_is_never_assumed_to_have_worked() -> None:
    moved = read_desk(now_s=2.0, scene=FakeScene(version=8))
    started = read_desk(now_s=1.0, scene=FakeScene(version=7))

    nothing = post_condition_for("files.read")
    assert isinstance(nothing, NothingObservable)
    # Not even a desk that moved underneath it makes it hold: this skill's effect is not the
    # scene, so a scene that moved for some other reason must not be credited to it.
    assert nothing.holds(before=started, after=moved) is False
    assert nothing.holds(before=started, after=started) is False
    assert "nothing" in nothing.describe()

    # Paired positive: the listed ones really are listed, and really are the scene condition.
    assert isinstance(post_condition_for("surface.show_panel"), SceneVersionMoved)
    assert len(DEFAULT_POST_CONDITIONS) == 6
    assert set(DEFAULT_POST_CONDITIONS) == {
        "surface.show_panel",
        "surface.move_panel",
        "surface.close_panel",
        "guidance.load",
        "sop.advance",
        "sop.go_back",
    }
    # A caller's own table is honoured, and an absence in it is still `NothingObservable`.
    mine = {"my.skill": HandleExists("h-1")}
    assert isinstance(post_condition_for("my.skill", mine), HandleExists)
    assert isinstance(post_condition_for("surface.show_panel", mine), NothingObservable)


def test_a_description_is_authored_before_the_outcome() -> None:
    """`describe` takes no reading, so there is nowhere to write a rationalisation."""
    conditions = (
        SceneVersionMoved(),
        HandleExists("panel-1"),
        VerdictRecorded("step-1"),
        TimelineEventAppeared("object_moved"),
        NothingObservable(),
    )
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    described = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "describe"
    ]
    # Five implementations plus the Protocol's own declaration, which has the same signature
    # for the same reason.
    assert len(described) == len(conditions) + 1 == 6
    for node in described:
        # `self` only: a description cannot depend on what happened.
        assert [argument.arg for argument in node.args.args] == ["self"]
        assert node.args.kwonlyargs == []

    unchanged = read_desk(now_s=1.0)
    for condition in conditions:
        said = condition.describe()
        assert said == condition.describe()
        condition.holds(before=unchanged, after=unchanged)
        assert condition.describe() == said
        assert said.strip() == said
        assert len(said) > 10


def test_the_post_conditions_read_the_desk_and_nothing_else() -> None:
    """No model, no provider, no `ai.` — and it does read the world it claims to read."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    modules: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
            names.update(alias.name for alias in node.names)

    roots = {module.split(".")[0] for module in modules}
    assert "providers" not in roots, sorted(modules)
    assert "ai" not in roots, sorted(modules)
    assert "apps" not in roots, sorted(modules)
    assert "devices" not in roots, sorted(modules)
    assert "transport" not in roots, sorted(modules)
    assert "LanguageModel" not in names
    # Paired positive over the same walk: the timeline event it reads really is imported, and
    # the scene *version* accessor is a Protocol here rather than a `SceneStore` it could hold.
    assert "core.world.timeline" in modules
    assert "TimelineEvent" in names
    assert "core.surface" not in roots
    assert "SceneStore" not in names
    assert "version" in {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    # And nothing here can write to the timeline it reads, because the Protocol has no `append`.
    protocol = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "TimelineSource"
    )
    methods = {
        node.name for node in protocol.body if isinstance(node, ast.FunctionDef)
    }
    assert methods == {"since"}

    # A reading is strings and numbers: there is nowhere in it to hold a frame, and nowhere
    # to add one, so a post-condition cannot become a second image comparison.
    assert set(DeskReading.model_fields) == {
        "scene_version",
        "handles",
        "verdicts",
        "event_keys",
        "read_at_s",
    }
    for name, field in DeskReading.model_fields.items():
        rendered = str(field.annotation)
        assert "ndarray" not in rendered, name
        assert "bytes" not in rendered, name
    assert DeskReading.model_config["frozen"] is True
    assert DeskReading.model_config["extra"] == "forbid"
