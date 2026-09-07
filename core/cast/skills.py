"""The `cast.*` skill group: how anything puts a host window on the desk.

There are no `POST /api/cast/*` routes. Opening a pane starts grabbing somebody's screen ten
times a second and moving one changes where a touch through it lands on their computer, so each
is a skill with one authorisation path and one audit line — the same argument Stage 5 made for
`guidance.load`, Stage 5.5 for `verify.*` and Stage 6B for `shell.*`.

Four decisions, and the first is the one that shapes the module:

**A skill enqueues; the perception loop acts.** `CastController.open` grabs a frame, encodes a
PNG and awaits a broadcast — tens of milliseconds — and a skill handler is synchronous and may be
reached from a dwell on the desk. So a handler validates against the current panes, refuses
immediately when it can, and otherwise appends a `PaneCommand` the next cycle drains. That is
`guidance_runtime.incoming`'s pattern: one queue, drained by the loop that already owns the
redraw. Nothing here awaits a socket, and nothing here draws.

**Validation is synchronous even though the act is not.** An unknown source, an unknown pane and a
fifth pane are all refusals the operator gets back from the call rather than discovering as a pane
that never appeared. What a handler cannot promise is that the grab itself will succeed — a window
can close between the request and the cycle — and that is reported as a notice on the desk, not as
a lie in the result.

**One capability, `Capability.cast_panes`, mapped to this module.** `core.editions.licence`'s
`CAPABILITY_MODULES` points it here and the industrial manifest excludes `core.cast`, so on a
factory station no licence and no role can grant it: the boundary is absence, not a flag.

**`cast.open_pane` is `consequential`; the other two are `reversible`.** Opening starts capturing
a person's screen, which is exactly the kind of thing a confirmation exists for, and there is no
reversal that un-sees a frame. Closing and moving are reversible with scalar reversers — a closed
pane reopens from its source id and its rectangle, both of which the result carries.
"""

from __future__ import annotations

from collections import deque
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from core.cast.pane import MAX_PANES, CastPane
from core.do.registry import SkillContext, SkillRegistry, SkillRequest, SkillResult, SkillSpec
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal
from core.surface.scene import RectMM

BROKER_NAME = "cast"

OPEN_SKILL = "cast.open_pane"
CLOSE_SKILL = "cast.close_pane"
MOVE_SKILL = "cast.move_pane"
LIST_SKILL = "cast.list_panes"

#: How many requests may be waiting when the loop next looks. Bounded for the reason every queue
#: in this tree is bounded, and small: a person cannot ask for eight windows before the desk has
#: drawn one, so a queue longer than this means something is asking in a loop.
MAX_PENDING = 8

NO_BROKER = "This desk does not cast, so there are no windows to put on it."
NOTHING_TO_CAST = "This desk can see no window to cast."
QUEUE_FULL = "The desk has not caught up with the last few requests yet; ask again in a moment."
#: Legibility, not performance: see `core.cast.pane.MAX_PANES`.
TOO_MANY = f"The desk already shows {MAX_PANES} windows. Close one first."


class PaneCommand(BaseModel):
    """One requested change to the panes, held as scalars so the queue carries no callable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Literal["open", "move", "close"]
    source_id: str = ""
    pane_id: str = ""
    bounds_mm: RectMM | None = None


class PaneHost(Protocol):
    """What the broker needs of the controller: what is showing, and what could be.

    A Protocol rather than the class, so `core/cast/skills.py` does not have to import the
    controller and the broker can be exercised against a stand-in that draws nothing.
    """

    @property
    def panes(self) -> tuple[CastPane, ...]: ...

    def sources(self) -> tuple[str, ...]: ...


class CastBroker:
    """What a cast skill may reach: this desk's panes, and a queue for changing them.

    Nothing is minted per session and `forget` does nothing, for `ShellBroker`'s reason: a desk
    has one set of panes in front of whoever is standing at it. A pane id is not a handle — it
    names a rectangle the operator can point at, and reaching it still needs
    `Capability.cast_panes` through the gateway.
    """

    def __init__(self, host: PaneHost, *, max_pending: int = MAX_PENDING) -> None:
        self._host = host
        self._pending: deque[PaneCommand] = deque()
        self._max_pending = max_pending

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.cast_panes})

    def forget(self, session_id: str) -> None:
        """One desk, one set of panes: nothing was minted for the session that just ended."""

    @property
    def panes(self) -> tuple[CastPane, ...]:
        return self._host.panes

    def sources(self) -> tuple[str, ...]:
        return self._host.sources()

    def pane(self, pane_id: str) -> CastPane | None:
        for pane in self._host.panes:
            if pane.id == pane_id:
                return pane
        return None

    def enqueue(self, command: PaneCommand) -> bool:
        """Queue one change. `False` when the loop has not caught up — never a silent drop."""
        if len(self._pending) >= self._max_pending:
            return False
        self._pending.append(command)
        return True

    def drain(self) -> tuple[PaneCommand, ...]:
        """Everything waiting, in order, leaving the queue empty."""
        taken = tuple(self._pending)
        self._pending.clear()
        return taken

    @property
    def pending(self) -> int:
        return len(self._pending)


def _broker(context: SkillContext) -> CastBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, CastBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an operator can
        # read, and a TypeError would surface as a crash.
        raise LookupError(NO_BROKER)  # noqa: TRY004
    return broker


def _rect(request: SkillRequest) -> RectMM:
    return RectMM(
        x_mm=float(request.arguments["x_mm"]),
        y_mm=float(request.arguments["y_mm"]),
        w_mm=float(request.arguments["w_mm"]),
        h_mm=float(request.arguments["h_mm"]),
    )


def _pane_data(pane: CastPane) -> dict[str, object]:
    return {
        "pane_id": pane.id,
        "source_id": pane.source_id,
        # The host's own words, unwrapped once through `CastPane.label` — a skill result may be
        # read by a model, and `label` is the only way this text leaves the pane.
        "title": pane.label,
        "x_mm": pane.bounds_mm.x_mm,
        "y_mm": pane.bounds_mm.y_mm,
        "w_mm": pane.bounds_mm.w_mm,
        "h_mm": pane.bounds_mm.h_mm,
    }


def open_pane(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Ask for one host window on the desk. The grab happens on the next perception cycle."""
    broker = _broker(context)
    available = broker.sources()
    if not available:
        return SkillResult(ok=False, summary=NOTHING_TO_CAST)
    source_id = str(request.arguments["source_id"])
    if source_id not in available:
        return SkillResult(
            ok=False,
            summary=f"There is no window called {source_id!r}. This desk can cast: "
            + ", ".join(available)
            + ".",
        )
    if len(broker.panes) >= MAX_PANES:
        return SkillResult(ok=False, summary=TOO_MANY)
    bounds = _rect(request)
    if not broker.enqueue(PaneCommand(action="open", source_id=source_id, bounds_mm=bounds)):
        return SkillResult(ok=False, summary=QUEUE_FULL)
    return SkillResult(
        ok=True,
        # "Will show" rather than "is showing": the frame has not been grabbed yet, and a
        # summary claiming otherwise would be the desk asserting something it has not done.
        summary=f"{source_id} will appear on the desk shortly.",
        data={
            "source_id": source_id,
            "x_mm": bounds.x_mm,
            "y_mm": bounds.y_mm,
            "w_mm": bounds.w_mm,
            "h_mm": bounds.h_mm,
        },
    )


def close_pane(context: SkillContext, request: SkillRequest) -> SkillResult:
    broker = _broker(context)
    pane_id = str(request.arguments["pane_id"])
    pane = broker.pane(pane_id)
    if pane is None:
        return SkillResult(ok=False, summary=f"There is no pane called {pane_id!r} on the desk.")
    if not broker.enqueue(PaneCommand(action="close", pane_id=pane_id)):
        return SkillResult(ok=False, summary=QUEUE_FULL)
    # The whole rectangle travels in the result, so the reverser needs no state of its own and
    # a reopened pane lands exactly where this one was.
    return SkillResult(ok=True, summary=f"Closing {pane.label}.", data=_pane_data(pane))


def move_pane(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Move or resize a pane. The touch mapping travels with it — `CastPane.placed` is why."""
    broker = _broker(context)
    pane_id = str(request.arguments["pane_id"])
    pane = broker.pane(pane_id)
    if pane is None:
        return SkillResult(ok=False, summary=f"There is no pane called {pane_id!r} on the desk.")
    if not broker.enqueue(PaneCommand(action="move", pane_id=pane_id, bounds_mm=_rect(request))):
        return SkillResult(ok=False, summary=QUEUE_FULL)
    return SkillResult(
        ok=True,
        summary=f"Moving {pane.label}.",
        data={
            "pane_id": pane_id,
            "previous_x_mm": pane.bounds_mm.x_mm,
            "previous_y_mm": pane.bounds_mm.y_mm,
            "previous_w_mm": pane.bounds_mm.w_mm,
            "previous_h_mm": pane.bounds_mm.h_mm,
        },
    )


def list_panes(context: SkillContext, request: SkillRequest) -> SkillResult:
    """What is on the desk and what could be. A read: no window content, only rectangles."""
    broker = _broker(context)
    panes = broker.panes
    return SkillResult(
        ok=True,
        summary=(
            "Nothing is cast on the desk."
            if not panes
            else f"{len(panes)} window(s) on the desk: "
            + ", ".join(pane.label for pane in panes)
        ),
        data={
            "panes": [_pane_data(pane) for pane in panes],
            "sources": list(broker.sources()),
            "pending": broker.pending,
        },
    )


def _float(result: SkillResult, key: str) -> float | None:
    value = result.data.get(key)
    return value if isinstance(value, float) else None


def _reverse_close(request: SkillRequest, result: SkillResult) -> Reversal | None:
    """A closed pane reopens from its source and its rectangle, all of them scalars."""
    source_id = result.data.get("source_id")
    corners = [_float(result, key) for key in ("x_mm", "y_mm", "w_mm", "h_mm")]
    if not isinstance(source_id, str) or any(value is None for value in corners):
        return None
    x_mm, y_mm, w_mm, h_mm = (value for value in corners if value is not None)
    return Reversal(
        skill=OPEN_SKILL,
        arguments={
            "source_id": source_id,
            "x_mm": x_mm,
            "y_mm": y_mm,
            "w_mm": w_mm,
            "h_mm": h_mm,
        },
        label="put that window back on the desk",
    )


def _reverse_move(request: SkillRequest, result: SkillResult) -> Reversal | None:
    pane_id = result.data.get("pane_id")
    corners = [
        _float(result, key)
        for key in ("previous_x_mm", "previous_y_mm", "previous_w_mm", "previous_h_mm")
    ]
    if not isinstance(pane_id, str) or any(value is None for value in corners):
        # No prior rectangle means no honest reversal — better than a move to a guessed place.
        return None
    x_mm, y_mm, w_mm, h_mm = (value for value in corners if value is not None)
    return Reversal(
        skill=MOVE_SKILL,
        arguments={
            "pane_id": pane_id,
            "x_mm": x_mm,
            "y_mm": y_mm,
            "w_mm": w_mm,
            "h_mm": h_mm,
        },
        label="put that window back where it was",
    )


def register(registry: SkillRegistry) -> None:
    """Register the four cast skills. Called at the edge, never from `core/do/skills/`.

    `register_builtin_skills` deliberately does not know about these: importing `core.cast` there
    would put casting into every edition, which is what the manifest exists to prevent.
    """
    panes = frozenset({Capability.cast_panes})
    rectangle = {"x_mm": float, "y_mm": float, "w_mm": float, "h_mm": float}
    registry.register(
        SkillSpec(
            name=OPEN_SKILL,
            # `consequential`, not `reversible`: this starts capturing a person's screen, and
            # closing the pane afterwards does not un-see a frame. There is no reverser for the
            # same reason.
            tier=RiskTier.consequential,
            capabilities=panes,
            argument_schema={"source_id": str, **rectangle},
            handler=open_pane,
            description="Put one host window on the desk.",
        )
    )
    registry.register(
        SkillSpec(
            name=CLOSE_SKILL,
            tier=RiskTier.reversible,
            capabilities=panes,
            argument_schema={"pane_id": str},
            handler=close_pane,
            description="Take a cast window off the desk.",
            reverser=_reverse_close,
        )
    )
    registry.register(
        SkillSpec(
            name=MOVE_SKILL,
            tier=RiskTier.reversible,
            capabilities=panes,
            argument_schema={"pane_id": str, **rectangle},
            handler=move_pane,
            description="Move or resize a cast window on the desk.",
            reverser=_reverse_move,
        )
    )
    registry.register(
        SkillSpec(
            name=LIST_SKILL,
            tier=RiskTier.info,
            capabilities=panes,
            argument_schema={},
            handler=list_panes,
            description="Say which windows are on the desk.",
        )
    )


__all__ = [
    "BROKER_NAME",
    "CLOSE_SKILL",
    "LIST_SKILL",
    "MAX_PENDING",
    "MOVE_SKILL",
    "NOTHING_TO_CAST",
    "NO_BROKER",
    "OPEN_SKILL",
    "QUEUE_FULL",
    "TOO_MANY",
    "CastBroker",
    "PaneCommand",
    "PaneHost",
    "close_pane",
    "list_panes",
    "move_pane",
    "open_pane",
    "register",
]
