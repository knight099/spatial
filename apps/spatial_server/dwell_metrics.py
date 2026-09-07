"""What dwell-to-select cost the operator, counted once per transition.

Two of the four pilot kinds `core/telemetry/pilot.py` declares and nothing emitted:
`dwell_activated` and `dwell_abandoned`. They are spec §13.1's interaction number, and the one
worth reading is the *ratio* — a desk whose rings charged four hundred times and selected twice is
a desk whose dwell duration is wrong, and only both counts say so.

Three decisions are worth stating.

**An abandonment needs memory, and this is where it lives.** `DwellTracker` is pure and reports a
*state*, so "this hand was charging and now it is not" is a comparison between two cycles and
nobody was holding the earlier one. One dict of `hand_id -> (target_id, progress)` is that memory,
and it sits here rather than in `core/interaction/`: the tracker must not know a pilot exists.

**The counters are the falsifiable half.** Every desk in this repository has telemetry off, so an
emitter asserted only through a `MetricsSink` would be an emitter asserted on no desk at all.
`activated` and `abandoned` move whether or not a sink is configured, which is what makes "the
desk counted nothing" a measurement rather than a default.

**No target id and no millisecond count leave the desk.** An element id on a projected panel is
composed by whoever owns the workspace and can hold a document's name, so a `dwell_*` line carries
neither it nor a title — `detail` holds the *fraction* of the wait that was thrown away, measured
off `DwellState.progress`. Not `duration_ms`: nothing here holds the dwell duration, and
multiplying a fraction by `settings.dwell_ms` would report milliseconds for a controller that may
have been retuned since.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.interaction.dwell import DwellPhase, DwellState

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.pilot_runtime import PilotMetrics


@dataclass
class DwellMetrics:
    """One cycle's dwell transitions, against the last cycle's charges.

    Held on `ServerContext` because it is exactly one dict of state and two counters, and
    `perception_cycle` is the only caller.
    """

    #: Hands with a charge in flight: `hand_id -> (target_id, progress)`. A hand leaves this the
    #: moment its charge either fires or is lost, so neither transition can be counted twice.
    charging: dict[str, tuple[str, float]] = field(default_factory=dict)
    #: Charges that completed, and charges that did not. Counted apart: a desk that fires often
    #: and a desk that is fought with are the two answers this pair exists to tell apart.
    activated: int = 0
    abandoned: int = 0

    def observe(
        self,
        states: Mapping[str, DwellState],
        *,
        sink: PilotMetrics | None,
        at_s: float,
    ) -> None:
        """Compare this cycle's dwell states with the charges the last one left in flight.

        Called from `perception_cycle` immediately after `PlanarInteractionController.update`,
        which is the only thing that moves a dwell state — so every transition is seen, including
        `DwellPhase.activated`, which is true for exactly one update.
        """
        for hand_id, state in states.items():
            held = self.charging.get(hand_id)
            if state.phase is DwellPhase.activated:
                # Fired. Popped first, so the `cooldown` cycle that follows is not an abandonment.
                self.charging.pop(hand_id, None)
                self.activated += 1
                if sink is not None:
                    sink.note_dwell_activated(at_s)
                continue
            if state.phase is DwellPhase.charging and state.target_id is not None:
                if held is not None and held[0] != state.target_id:
                    # The finger moved to a different element without ever firing: the charge it
                    # was building is gone, and a switch that went uncounted would make a desk
                    # nobody could aim at look like a desk nobody used.
                    self._abandon(held[1], sink=sink, at_s=at_s)
                self.charging[hand_id] = (state.target_id, state.progress)
                continue
            if held is not None:
                # Idle, or a cooldown this hand did not earn: withdrawn, or drifted past the
                # jitter tolerance, which `DwellTracker` cancels to zero progress.
                self.charging.pop(hand_id, None)
                self._abandon(held[1], sink=sink, at_s=at_s)
        for hand_id in tuple(self.charging):
            if hand_id not in states:
                # The hand itself left the desk mid-charge, so there is no state to read.
                _target_id, progress = self.charging.pop(hand_id)
                self._abandon(progress, sink=sink, at_s=at_s)

    def _abandon(self, progress: float, *, sink: PilotMetrics | None, at_s: float) -> None:
        self.abandoned += 1
        if sink is not None:
            sink.note_dwell_abandoned(progress, at_s)


__all__ = ["DwellMetrics", "DwellState"]
