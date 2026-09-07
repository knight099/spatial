"""Did it work? Answered by reading the desk, never by asking the thing that acted.

This module is the whole reason the loop in `loop.py` can be trusted. A model that has just
requested a skill is the worst available witness to whether the skill worked: it will say
"done" over an unchanged bench, and it will say it fluently. So the loop takes a reading of
the desk before it acts and another after, and a `PostCondition` compares the two.

Every reading here is a **deterministic** read of state some other package already owns — a
scene version, the handles a broker minted, the verdicts verification recorded, the events the
timeline holds. There is no threshold to tune, no model in the path, and nothing in this module
can be persuaded.

Two shapes of dishonesty are refused by construction:

- **A missing reading is not a satisfied condition.** A `None` scene version means nobody told
  us what the version was, and every condition answers `False` for it. The loop reports that as
  `unverified`, which is the truthful answer and not a failure of the desk.
- **A condition cannot report *why* it holds.** `holds` returns a `bool` and `describe` returns
  a sentence fixed before the action ran, so there is nowhere for a post-hoc rationalisation to
  be written. The sentence an operator reads was authored before the outcome was known.

`DeskReading` holds strings and numbers only. It is deliberately not a `SpatialContext`: a
context is what a *model* is shown and is capped, truncated and summarised, and a post-condition
that read a truncated list would report "no such handle" for a desk that had one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from core.agent.memory import event_key
from core.world.timeline import TimelineEvent


class VersionSource(Protocol):
    """Anything that versions itself monotonically. `SceneStore` satisfies it.

    A Protocol rather than an import, because a module that named `SceneStore` would be a
    module that could hold one — and this package may not act on the desk.
    """

    @property
    def version(self) -> int: ...


class HandleSource(Protocol):
    """A broker's live handles for one session. `SurfaceBroker` and friends satisfy it."""

    def handles(self, session_id: str) -> tuple[str, ...]: ...


class VerdictSource(Protocol):
    """Verification's own answer, already flattened to strings at the edge.

    The same shape `core.agent.context.VerdictSource` takes, and for the same reason: an
    `Outcome` cannot be named in this package, so what arrives is what the service said.
    """

    def step_verdicts(self) -> tuple[tuple[str, str], ...]: ...


class TimelineSource(Protocol):
    """A read of the world's timeline. `Timeline.since` satisfies it — and only `since`.

    There is no `append` on this Protocol, so nothing here can write the history it judges.
    """

    def since(self, t_s: float) -> tuple[TimelineEvent, ...]: ...


class DeskReading(BaseModel):
    """One deterministic look at the desk. Strings and numbers, frozen, comparable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: `None` when nobody was able to say. Never defaulted to 0 — a version of zero is a
    #: real answer about a desk that has drawn nothing, and "we could not ask" is not that.
    scene_version: int | None = None
    handles: tuple[str, ...] = ()
    verdicts: tuple[tuple[str, str], ...] = ()
    event_keys: tuple[str, ...] = ()
    read_at_s: float = 0.0

    def verdict_for(self, step_id: str) -> str | None:
        for step, verdict in self.verdicts:
            if step == step_id:
                return verdict
        return None


def read_desk(
    *,
    now_s: float,
    scene: VersionSource | None = None,
    handles: HandleSource | None = None,
    session_id: str = "",
    verification: VerdictSource | None = None,
    timeline: TimelineSource | None = None,
    since_s: float = 0.0,
) -> DeskReading:
    """Take one reading. Pure with respect to the desk: nothing here mutates anything."""
    events: Sequence[TimelineEvent] = () if timeline is None else timeline.since(since_s)
    return DeskReading(
        scene_version=None if scene is None else scene.version,
        handles=() if handles is None else handles.handles(session_id),
        verdicts=() if verification is None else verification.step_verdicts(),
        event_keys=tuple(event_key(event) for event in events),
        read_at_s=now_s,
    )


class PostCondition(Protocol):
    """One falsifiable claim about what should have changed."""

    def describe(self) -> str: ...

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool: ...


class SceneVersionMoved:
    """The desk drew something. The version is `SceneStore`'s, and it only ever increases."""

    def describe(self) -> str:
        return "the projected scene's version moves"

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool:
        if before.scene_version is None or after.scene_version is None:
            # Unknown, so not satisfied. A desk with no surface connected has not drawn
            # anything, and reporting success here is exactly how a blank bench passes.
            return False
        return after.scene_version > before.scene_version


class HandleExists:
    """A broker minted the handle the action was supposed to produce."""

    def __init__(self, handle_id: str) -> None:
        self._handle_id = handle_id

    @property
    def handle_id(self) -> str:
        return self._handle_id

    def describe(self) -> str:
        return f"a live handle named {self._handle_id!r} exists"

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool:
        # `before` is read as well, so "it was already there" is not a success this action
        # can claim. An action that changed nothing is unverified, however good the desk looks.
        return self._handle_id not in before.handles and self._handle_id in after.handles


class VerdictRecorded:
    """Verification recorded a verdict for this step that it had not recorded before.

    What the verdict *said* is not this condition's business, and there is no argument here
    for an expected one: a post-condition that could require a `PASS` would be a way for a
    model's plan to demand one.
    """

    def __init__(self, step_id: str) -> None:
        self._step_id = step_id

    @property
    def step_id(self) -> str:
        return self._step_id

    def describe(self) -> str:
        return f"a verdict is recorded for step {self._step_id!r}"

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool:
        recorded = after.verdict_for(self._step_id)
        if recorded is None:
            return False
        return recorded != before.verdict_for(self._step_id)


class TimelineEventAppeared:
    """The world noticed something happen, of the kind the action was supposed to cause."""

    def __init__(self, kind: str) -> None:
        self._kind = kind

    @property
    def kind(self) -> str:
        return self._kind

    def describe(self) -> str:
        return f"a {self._kind} event appears on the timeline"

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool:
        prefix = f"{self._kind}:"
        seen = set(before.event_keys)
        return any(key.startswith(prefix) and key not in seen for key in after.event_keys)


class NothingObservable:
    """The honest post-condition for a skill whose effect this desk cannot read.

    It never holds. A read-only skill therefore reports `unverified` rather than `completed`,
    which is the truth: the desk cannot show that anything happened, because nothing did.
    Named rather than expressed as `None`, so the absence is visible in a `LoopStep`.
    """

    def describe(self) -> str:
        return "nothing this desk can read would change"

    def holds(self, *, before: DeskReading, after: DeskReading) -> bool:
        return False


#: Which claim to check for a skill, by name. A skill absent from the table is
#: `NothingObservable` — unverified, never assumed to have worked.
DEFAULT_POST_CONDITIONS: Mapping[str, PostCondition] = {
    "surface.show_panel": SceneVersionMoved(),
    "surface.move_panel": SceneVersionMoved(),
    "surface.close_panel": SceneVersionMoved(),
    "guidance.load": SceneVersionMoved(),
    "sop.advance": SceneVersionMoved(),
    "sop.go_back": SceneVersionMoved(),
}


def post_condition_for(
    skill: str, table: Mapping[str, PostCondition] = DEFAULT_POST_CONDITIONS
) -> PostCondition:
    """The claim to check, or `NothingObservable` — never a default that holds."""
    return table.get(skill, NothingObservable())


__all__ = [
    "DEFAULT_POST_CONDITIONS",
    "DeskReading",
    "HandleExists",
    "HandleSource",
    "NothingObservable",
    "PostCondition",
    "SceneVersionMoved",
    "TimelineEventAppeared",
    "TimelineSource",
    "VerdictRecorded",
    "VerdictSource",
    "VersionSource",
    "post_condition_for",
    "read_desk",
]
