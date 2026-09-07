"""Stopping is one-way, for this process.

The assertion that matters most is structural: there is no `arm`, `enable`,
`reset`, `clear` or `grant` on the public surface. That is the `EvidenceStore`
no-delete precedent — the guarantee is the *absence* of a method, so it is
asserted over the whole public surface rather than by one behavioural case.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.computer.revoke import REVOKED_MESSAGE, EmergencyStop, StopSource
from core.computer.serialize import ActionLock


class _NoControl:
    """Stub control sink for building a router before the pipeline.

    Only alive between the router's construction and the pipeline's."""

    def stop(self) -> None: ...

    def cancel_turn(self) -> None: ...

    def mute(self) -> None: ...

    def unmute(self) -> None: ...

    def repeat(self) -> str | None:
        return None


def test_a_fresh_station_is_not_stopped() -> None:
    stop = EmergencyStop()
    assert stop.engaged is False
    assert stop.engagements == 0
    assert stop.engaged_at_s is None
    assert stop.engaged_by is None
    assert stop.permits("computer.click") is None


def test_engaging_refuses_every_driving_skill() -> None:
    stop = EmergencyStop()
    stop.engage(100.0, StopSource.operator_panel)
    assert stop.engaged is True
    assert stop.engagements == 1
    assert stop.engaged_at_s == 100.0
    assert stop.engaged_by is StopSource.operator_panel
    for skill in ("computer.click", "computer.move", "computer.drag", "computer.press"):
        assert stop.permits(skill) == REVOKED_MESSAGE


def test_stopping_again_is_permitted_and_keeps_the_first_moment() -> None:
    # A second stop must never be refused: refusing to stop a station that is
    # already stopped is the wrong answer to somebody in a hurry.
    stop = EmergencyStop()
    stop.engage(100.0, StopSource.spoken)
    assert stop.permits("computer.revoke") is None
    stop.engage(200.0, StopSource.operator_panel)
    assert stop.engagements == 2
    assert stop.engaged_at_s == 100.0
    assert stop.engaged_by is StopSource.spoken


def test_engaging_drops_a_held_action_lock() -> None:
    lock = ActionLock(timeout_s=5.0)
    lock.begin("session-a", 10.0)
    stop = EmergencyStop(lock=lock)
    stop.engage(11.0, StopSource.spoken)
    assert lock.holder is None
    # And a dropped lock is not an expiry: nothing hung, somebody stopped it.
    assert lock.expiries == 0


def test_the_three_sources_do_not_collapse() -> None:
    assert len(list(StopSource)) == 3
    assert {member.value for member in StopSource} == {
        "spoken",
        "operator_panel",
        "skill",
    }


def test_there_is_no_way_to_un_stop_a_station() -> None:
    source = Path("core/computer/revoke.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    public = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    }
    assert "engage" in public
    for forbidden in (
        "arm",
        "enable",
        "reset",
        "clear",
        "release",
        "resume",
        "grant",
        "disengage",
        "allow",
        "undo",
    ):
        assert forbidden not in public
    # And nothing assigns the flag back to False anywhere in the module.
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    ]
    # Exactly one: the initialiser.
    assert len(assignments) == 1


def test_the_stop_reads_no_clock_of_its_own() -> None:
    source = Path("core/computer/revoke.py").read_text(encoding="utf-8")
    assert "import time" not in source
    assert "monotonic" not in source


def test_the_stop_and_the_commissioning_gate_share_one_always_permitted_set() -> None:
    from core.computer import commissioning, revoke

    assert revoke.ALWAYS_PERMITTED is commissioning.ALWAYS_PERMITTED


def test_the_listen_pipeline_calls_its_stop_callback() -> None:
    from core.listen.buffer import RingBuffer
    from core.listen.pipeline import ListenPipeline
    from core.listen.router import FastPathRouter
    from core.listen.speak import RecordingSpeaker
    from core.listen.stt import ScriptedSTT
    from core.listen.vad import VoiceActivityDetector
    from core.listen.wake import FakeWakeWord
    from tests.test_stage4_router import FakeStatus

    calls: list[int] = []
    router = FastPathRouter(None, FakeStatus(), _NoControl())
    pipeline = ListenPipeline(
        RingBuffer(),
        VoiceActivityDetector(),
        FakeWakeWord(trigger_at_frame=0),
        ScriptedSTT(("hello",)),
        router,
        None,
        RecordingSpeaker(),
        on_stop=lambda: calls.append(1),
    )
    router.attach_control(pipeline)
    pipeline.stop()
    assert calls == [1]


def test_a_pipeline_built_with_no_on_stop_still_stops_without_raising() -> None:
    from core.listen.buffer import RingBuffer
    from core.listen.pipeline import ListenPipeline
    from core.listen.router import FastPathRouter
    from core.listen.speak import RecordingSpeaker
    from core.listen.stt import ScriptedSTT
    from core.listen.vad import VoiceActivityDetector
    from core.listen.wake import FakeWakeWord
    from tests.test_stage4_router import FakeStatus

    router = FastPathRouter(None, FakeStatus(), _NoControl())
    pipeline = ListenPipeline(
        RingBuffer(),
        VoiceActivityDetector(),
        FakeWakeWord(trigger_at_frame=0),
        ScriptedSTT(("hello",)),
        router,
        None,
        RecordingSpeaker(),
        on_stop=None,
    )
    router.attach_control(pipeline)
    pipeline.stop()  # Must not raise


def test_stop_host_control_engages_the_runtimes_stop() -> None:
    from unittest.mock import MagicMock

    from apps.spatial_server.computer_runtime import ComputerRuntime, stop_host_control
    from core.computer.revoke import StopSource

    context = MagicMock()
    context.computer = ComputerRuntime()
    stop_host_control(context, source=StopSource.spoken, now_s=42.0)
    assert context.computer.stop is not None
    assert context.computer.stop.engaged is True
    assert context.computer.stop.engaged_at_s == 42.0
    assert context.computer.stop.engaged_by is StopSource.spoken
    assert context.computer.stop.engagements == 1


def test_stop_built_and_wired_to_the_lock_even_when_runtime_already_built() -> None:
    from unittest.mock import MagicMock

    from apps.spatial_server.computer_runtime import ComputerRuntime

    runtime = ComputerRuntime()
    runtime.built = True  # force the early return
    runtime.ensure(MagicMock())
    assert runtime.stop is not None
    assert runtime.stop.engaged is False
    assert runtime.stop.engagements == 0
    # The stop must hold the runtime's own lock, not a second one.
    assert runtime.lock is not None
    runtime.lock.begin("session-a", 1.0)
    runtime.stop.engage(2.0, StopSource.operator_panel)
    assert runtime.lock.holder is None
    assert runtime.lock.expiries == 0
