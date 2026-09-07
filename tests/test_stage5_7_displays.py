"""Stage 5.7 Task 3: which display the projector is, and one surface on it.

The platform call is behind `DisplayEnumerator` and the parsers are pure, so everything
below runs headless on a machine with one display — which is exactly the machine that
must be told it has no projector rather than being given its own screen.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path

import pytest

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from apps.spatial_server.devices_runtime import apply_projector_display
from apps.spatial_server.displays import (
    DiscoveredDisplay,
    choose_projector,
    enumerate_displays,
    parse_system_profiler,
    parse_xrandr_monitors,
)

KIOSK = Path(__file__).resolve().parents[1] / "packaging" / "kiosk.sh"

LAPTOP = DiscoveredDisplay(index=0, resolution=(1920, 1243), is_primary=True, name="Color LCD")
PROJECTOR = DiscoveredDisplay(index=1, resolution=(1280, 720), is_primary=False, name="EPSON")
SECOND_MONITOR = DiscoveredDisplay(index=2, resolution=(2560, 1440), is_primary=False, name="Dell")

# Recorded from `system_profiler SPDisplaysDataType -json` on the development Mac, with a
# second entry added for the projector this station will have.
SYSTEM_PROFILER = json.dumps(
    {
        "SPDisplaysDataType": [
            {
                "_name": "Apple M3",
                "spdisplays_ndrvs": [
                    {
                        "_name": "Color LCD",
                        "_spdisplays_pixels": "3840 x 2486",
                        "_spdisplays_resolution": "1920 x 1243 @ 60.00Hz",
                        "spdisplays_main": "spdisplays_yes",
                    },
                    {
                        "_name": "EPSON PJ",
                        "_spdisplays_resolution": "1280 x 720 @ 60.00Hz",
                        "spdisplays_online": "spdisplays_yes",
                    },
                ],
            }
        ]
    }
)

# Recorded from `xrandr --listmonitors` shape; the `*` marks the primary.
XRANDR = """Monitors: 2
 0: +*eDP-1 1920/344x1080/193+0+0  eDP-1
 1: +HDMI-1 1280/708x720/398+1920+0  HDMI-1
"""


def test_the_primary_display_is_never_chosen_by_default() -> None:
    choice = choose_projector((LAPTOP, PROJECTOR), None)
    assert choice.display == PROJECTOR
    assert choice.display is not LAPTOP
    # Order must not rescue it: the primary listed second is still not the projector.
    reversed_choice = choose_projector((PROJECTOR, LAPTOP), None)
    assert reversed_choice.display == PROJECTOR


def test_the_first_non_primary_display_wins_when_there_are_two() -> None:
    choice = choose_projector((LAPTOP, PROJECTOR, SECOND_MONITOR), None)
    assert choice.display == PROJECTOR
    assert "1" in choice.reason


def test_a_single_display_yields_no_projector() -> None:
    choice = choose_projector((LAPTOP,), None)
    assert choice.display is None
    assert "primary" in choice.reason
    assert choice.reason != ""


def test_no_displays_at_all_yields_a_different_reason() -> None:
    """"Nothing is plugged in" and "only a monitor is plugged in" are different faults."""
    empty = choose_projector((), None)
    single = choose_projector((LAPTOP,), None)
    assert empty.display is None
    assert "no displays" in empty.reason
    assert empty.reason != single.reason


def test_a_configured_index_overrides_the_heuristic() -> None:
    # 0 is the primary, and an operator who says 0 means 0: a projector really can be
    # the main display on a station with no monitor.
    choice = choose_projector((LAPTOP, PROJECTOR), 0)
    assert choice.display == LAPTOP
    assert "configured" in choice.reason
    # And the heuristic's own answer is what changes, not just the reason.
    assert choose_projector((LAPTOP, PROJECTOR), None).display == PROJECTOR


def test_a_configured_index_that_does_not_exist_is_refused_with_a_reason() -> None:
    choice = choose_projector((LAPTOP, PROJECTOR), 7)
    assert choice.display is None
    assert "7" in choice.reason
    assert "2 display" in choice.reason


def test_the_macos_output_parses_into_two_displays_one_primary() -> None:
    displays = parse_system_profiler(SYSTEM_PROFILER)
    assert len(displays) == 2
    assert displays[0] == DiscoveredDisplay(0, (1920, 1243), True, "Color LCD")
    assert displays[1] == DiscoveredDisplay(1, (1280, 720), False, "EPSON PJ")
    # The logical resolution, not the Retina pixel count: 3840x2486 is in the payload.
    assert displays[0].resolution != (3840, 2486)


def test_the_xrandr_output_parses_into_two_displays_one_primary() -> None:
    displays = parse_xrandr_monitors(XRANDR)
    assert len(displays) == 2
    assert displays[0] == DiscoveredDisplay(0, (1920, 1080), True, "eDP-1")
    assert displays[1] == DiscoveredDisplay(1, (1280, 720), False, "HDMI-1")
    # The physical millimetres in `1920/344x1080/193` are not a resolution.
    assert displays[0].resolution != (1920, 344)


def test_unreadable_platform_output_is_no_displays_rather_than_a_guess() -> None:
    assert parse_system_profiler("not json at all") == ()
    assert parse_system_profiler(json.dumps({"SPDisplaysDataType": "wrong shape"})) == ()
    assert parse_xrandr_monitors("Monitors: 0\n") == ()
    # Paired with the positive: the same functions do return displays for real output.
    assert len(parse_system_profiler(SYSTEM_PROFILER)) == 2
    assert len(parse_xrandr_monitors(XRANDR)) == 2


def test_a_platform_that_cannot_enumerate_does_not_stop_the_server() -> None:
    class Broken:
        def displays(self) -> tuple[DiscoveredDisplay, ...]:
            raise OSError("no display server")

    class Working:
        def displays(self) -> tuple[DiscoveredDisplay, ...]:
            return (LAPTOP, PROJECTOR)

    assert enumerate_displays(Broken()) == ()
    assert enumerate_displays(Working()) == (LAPTOP, PROJECTOR)


class _FakeDisplays:
    def __init__(self, *displays: DiscoveredDisplay) -> None:
        self._displays = displays

    def displays(self) -> tuple[DiscoveredDisplay, ...]:
        return self._displays


def test_the_chosen_display_becomes_the_browser_projector_resolution() -> None:
    """The profile has to be the panel's real size, or the server rasterizes to the
    wrong frame while the browser warps to the right one."""
    context = ServerContext.create()
    before = context.projector.get_resolution()
    assert before != PROJECTOR.resolution
    choice = asyncio.run(apply_projector_display(context, _FakeDisplays(LAPTOP, PROJECTOR)))
    assert choice.display == PROJECTOR
    assert context.projector.get_resolution() == PROJECTOR.resolution


def test_a_one_display_machine_keeps_its_profile_and_is_told_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    context = ServerContext.create()
    before = context.projector.get_resolution()
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        choice = asyncio.run(apply_projector_display(context, _FakeDisplays(LAPTOP)))
    assert choice.display is None
    assert context.projector.get_resolution() == before
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "primary" in warnings[0].getMessage()


def _fake_browser(tmp_path: Path) -> Path:
    """A browser that ignores its flags and stays alive: what a live pid looks like.

    A real Chromium cannot run in the suite, and `sleep` would exit on the kiosk flags —
    a browser that dies immediately would make the second launch succeed and the
    idempotence assertion pass for the wrong reason.
    """
    script = tmp_path / "fake-browser"
    script.write_text("#!/bin/sh\nexec sleep 30\n")
    script.chmod(0o755)
    return script


def _kiosk(tmp_path: Path, display_index: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["SPATIAL_KIOSK_RUN_DIR"] = str(tmp_path / "run")
    environment["SPATIAL_KIOSK_BROWSER"] = str(_fake_browser(tmp_path))
    return subprocess.run(
        [str(KIOSK), display_index],
        capture_output=True,
        text=True,
        timeout=30,
        env=environment,
        check=False,
    )


def test_the_kiosk_refuses_a_second_surface_on_the_same_display(tmp_path: Path) -> None:
    display_index = "1"
    first = _kiosk(tmp_path, display_index)
    assert first.returncode == 0, first.stderr
    assert "opened" in first.stdout
    pid_file = tmp_path / "run" / f"display-{display_index}.pid"
    pid = int(pid_file.read_text().strip())
    assert pid > 0
    try:
        second = _kiosk(tmp_path, display_index)
        assert second.returncode == 0, second.stderr
        assert "already open" in second.stderr
        assert "opened" not in second.stdout
        # The refusal did not replace the running surface, and there is still one.
        assert int(pid_file.read_text().strip()) == pid
    finally:
        subprocess.run(["kill", str(pid)], check=False)


def test_the_kiosk_relaunches_over_a_stale_pid_file(tmp_path: Path) -> None:
    """A projector dark because a crashed browser left a file is worse than a relaunch."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # A pid that cannot be alive: the file is written by a process that has exited.
    dead = subprocess.run(["/bin/sh", "-c", "echo $$"], capture_output=True, text=True, check=True)
    (run_dir / "display-3.pid").write_text(dead.stdout.strip())
    result = _kiosk(tmp_path, "3")
    assert result.returncode == 0, result.stderr
    assert "opened" in result.stdout
    assert "already open" not in result.stderr
    pid = int((run_dir / "display-3.pid").read_text().strip())
    assert pid != int(dead.stdout.strip())
    subprocess.run(["kill", str(pid)], check=False)


def test_the_kiosk_refuses_a_display_index_that_is_not_a_number(tmp_path: Path) -> None:
    result = _kiosk(tmp_path, "left")
    assert result.returncode == 64
    assert "usage" in result.stderr
    assert not (tmp_path / "run" / "display-left.pid").exists()
