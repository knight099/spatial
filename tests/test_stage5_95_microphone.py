"""Stage 5.95 Task 1: the microphone seam, provable with no microphone.

`submit` is the callback's whole contract, so every assertion here is about what a
real capture callback would hand over: chunks that do not align to a 20 ms frame,
more audio than the queue holds, and a drain that must not return the same frame
twice.

Nothing in this file needs a capture device or the `voice` extra, which is the point —
the adapter's arithmetic is where the bugs are, and the driver is where they cannot be
tested. `sounddevice` is imported inside `start` so that this file imports at all on a
machine that has never had the extra installed, which is every machine the default
suite runs on.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from core.listen.models import FRAME_SAMPLES
from devices.microphones.local import LocalMicrophone


def _samples(count: int, value: float = 0.25) -> NDArray[np.float32]:
    return np.full(count, value, dtype=np.float32)


def test_submitted_audio_becomes_whole_frames_and_drains_once() -> None:
    mic = LocalMicrophone(capacity_frames=8)
    assert mic.submit(_samples(FRAME_SAMPLES * 3), t_s=10.0) == 3
    frames = mic.drain()
    assert len(frames) == 3
    assert [frame.samples.shape[0] for frame in frames] == [FRAME_SAMPLES] * 3
    # 20 ms apart, from the timestamp of the chunk they arrived in.
    assert [round(frame.t_s, 3) for frame in frames] == [10.0, 10.02, 10.04]
    assert mic.drain() == []
    assert mic.accepted == 3
    assert mic.dropped == 0


def test_a_partial_chunk_is_held_until_the_rest_arrives() -> None:
    mic = LocalMicrophone(capacity_frames=8)
    assert mic.submit(_samples(FRAME_SAMPLES // 2), t_s=1.0) == 0
    assert mic.drain() == []
    assert mic.submit(_samples(FRAME_SAMPLES // 2), t_s=1.01) == 1
    frames = mic.drain()
    assert len(frames) == 1
    # The frame is stamped from when its *first* sample arrived, not its last.
    assert frames[0].t_s == pytest.approx(1.0)


def test_an_overrun_drops_the_oldest_and_says_how_many() -> None:
    mic = LocalMicrophone(capacity_frames=2)
    assert mic.submit(_samples(FRAME_SAMPLES * 5), t_s=0.0) == 5
    frames = mic.drain()
    assert len(frames) == 2
    assert mic.dropped == 3
    # The two survivors are the newest, so a wake word said 40 ms ago is still there.
    assert [round(frame.t_s, 3) for frame in frames] == [0.06, 0.08]


@pytest.mark.parametrize(
    ("bad", "says"),
    [
        (np.full(FRAME_SAMPLES, 1.5, dtype=np.float32), "clipping"),
        (np.zeros((FRAME_SAMPLES, 2), dtype=np.float32), "mono"),
        (np.zeros(FRAME_SAMPLES, dtype=np.int16), "float32"),
    ],
)
def test_a_bad_chunk_is_refused_and_leaves_nothing_behind(
    bad: NDArray[np.float32], says: str
) -> None:
    """Rejected *before* any state is touched, which is the part `AudioFrame` cannot do.

    Asserting only `pytest.raises(ValueError)` here would be a test that cannot fail:
    `pydantic.ValidationError` is a `ValueError`, and `AudioFrame`'s own validator
    refuses all three of these one layer down — so deleting every guard in `submit`
    would keep such a test green. What only the guard buys is that the bad chunk never
    enters `_pending`, so the *next* good chunk frames cleanly instead of being
    concatenated onto rubbish. That is what the second half asserts.
    """
    mic = LocalMicrophone(capacity_frames=4)
    with pytest.raises(ValueError, match=says):
        mic.submit(bad, t_s=0.0)
    assert mic.accepted == 0
    assert mic.dropped == 0
    assert mic.drain() == []
    # The adapter is still usable, and the frame it now produces is the good audio only.
    assert mic.submit(_samples(FRAME_SAMPLES, value=0.5), t_s=7.0) == 1
    frames = mic.drain()
    assert len(frames) == 1
    assert frames[0].t_s == pytest.approx(7.0)
    assert float(np.max(np.abs(frames[0].samples))) == pytest.approx(0.5)


def test_a_queue_that_holds_nothing_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        LocalMicrophone(capacity_frames=0)


def test_the_name_says_which_device_without_being_a_handle() -> None:
    assert LocalMicrophone(capacity_frames=1).name == "local:default"
    assert LocalMicrophone(capacity_frames=1, device="Scarlett").name == "local:Scarlett"


def test_the_adapter_cannot_persist_audio() -> None:
    """The Stage 4 rule reaches the device layer: parse it, do not grep it."""
    forbidden = {"wave", "soundfile", "pickle", "aifc", "sunau"}
    walked = 0
    for path in sorted(Path("devices/microphones").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            walked += 1
            if isinstance(node, ast.Import):
                assert not {alias.name.split(".")[0] for alias in node.names} & forbidden, path
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, path
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "open", f"{path} opens a file"
    # The paired positive: the walk found a package with code in it. Without this the
    # assertions above would be satisfied by a mistyped directory name.
    assert walked > 200, walked


def test_the_runtime_fills_the_frames_seam_when_a_microphone_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`start` is stubbed because this machine has no capture device and the suite must
    still be able to fail — with the stub in place, a `build_microphone` that forgot to
    construct anything returns `None` and the assertion below catches it. Loosening this
    to "either a microphone or an error" is exactly the shape that cannot fail.
    """
    from apps.spatial_server import listen_runtime
    from core.config import Settings

    monkeypatch.setattr(listen_runtime.LocalMicrophone, "start", lambda self: None)

    off, error = listen_runtime.build_microphone(Settings(microphone_enabled=False))
    assert off is None
    assert error == ""

    mic, error = listen_runtime.build_microphone(
        Settings(microphone_enabled=True, microphone_queue_frames=4)
    )
    assert error == "", error
    assert mic is not None
    assert mic.capacity_frames == 4
    assert mic.name == "local:default"
    assert mic.drain() == []


def test_an_engine_that_will_not_open_is_reported_rather_than_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead capture device must not stop a desk booting, and must not read as no
    microphone having been asked for — the seam stays `None` *and* the reason is text."""
    from apps.spatial_server import listen_runtime

    def _refuse(self: LocalMicrophone) -> None:
        raise listen_runtime.MicrophoneUnavailable("no such device: Scarlett")

    monkeypatch.setattr(listen_runtime.LocalMicrophone, "start", _refuse)
    from core.config import Settings

    mic, error = listen_runtime.build_microphone(
        Settings(microphone_enabled=True, microphone_device="Scarlett")
    )
    assert mic is None
    assert "Scarlett" in error


def test_the_capture_engine_is_not_imported_at_module_scope() -> None:
    """A desk with no `voice` extra must still import this module, and the suite above
    is what proves it does. Asserted structurally so a later edit cannot lift the
    import to the top and only break machines that have the extra."""
    tree = ast.parse(
        (Path("devices/microphones/local.py")).read_text(encoding="utf-8"),
        filename="local.py",
    )
    engine_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name == "sounddevice" for alias in node.names
        ):
            engine_imports += 1
            enclosing = next(
                (
                    parent
                    for parent in ast.walk(tree)
                    if isinstance(parent, ast.FunctionDef)
                    and any(child is node for child in ast.walk(parent))
                ),
                None,
            )
            assert enclosing is not None, f"module-scope sounddevice import at {node.lineno}"
            assert enclosing.name == "start", enclosing.name
    # Equality, not absence: the engine really is imported, once, in one place.
    assert engine_imports == 1
