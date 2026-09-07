"""Stage 5.7 Task 4: the desk boots as an appliance.

The two unit files are configuration and cannot be executed in the suite, so they are read
and asserted against: which user, which restart policy, where the logs go. The two scripts
*can* be executed, and the one that matters most is exercised for real — `surface-up.sh`
waits for `/api/health` to answer rather than sleeping a guess, and a server that never
answers must leave the projector closed rather than opening a surface onto nothing.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Self

PACKAGING = Path(__file__).resolve().parents[1] / "packaging"
SERVICE = PACKAGING / "spatial.service"
PLIST = PACKAGING / "com.spatial.desk.plist"
SURFACE_UP = PACKAGING / "surface-up.sh"
BOOT = PACKAGING / "appliance-boot.sh"
COMMISSIONING = Path(__file__).resolve().parents[1] / "docs" / "commissioning.md"


class _Health:
    """A server that is unhealthy for the first `unhealthy_probes` requests.

    That is the shape of a real cold boot: the port is open (uvicorn binds before the
    lifespan finishes) while `/api/health` is not yet answering. A script that raced would
    pass against a server that is healthy from its first request.
    """

    def __init__(self, unhealthy_probes: int) -> None:
        self.probes = 0
        self._remaining_unhealthy = unhealthy_probes
        outer = self

        class Handler(BaseHTTPRequestHandler):
            # `do_GET` is http.server's own spelling of the handler name.
            def do_GET(self) -> None:
                outer.probes += 1
                if outer._remaining_unhealthy > 0:
                    outer._remaining_unhealthy -= 1
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/api/health"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _surface_up(
    tmp_path: Path, url: str, *, timeout_s: str = "10"
) -> subprocess.CompletedProcess[str]:
    fake_browser = tmp_path / "fake-browser"
    fake_browser.write_text("#!/bin/sh\nexec sleep 30\n")
    fake_browser.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        SPATIAL_HEALTH_URL=url,
        SPATIAL_HEALTH_TIMEOUT_S=timeout_s,
        SPATIAL_HEALTH_INTERVAL_S="0.1",
        SPATIAL_KIOSK_RUN_DIR=str(tmp_path / "run"),
        SPATIAL_KIOSK_BROWSER=str(fake_browser),
    )
    return subprocess.run(
        [str(SURFACE_UP), "2"],
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
        check=False,
    )


def _boot_env(tmp_path: Path, port: str) -> dict[str, str]:
    """Everything `appliance-boot.sh` needs to be harmless in a test.

    Every key here is a guard, not a convenience: without the fake browser this launches a
    real Chromium kiosk window over the operator's screen, and without the unreachable
    health URL and the unused port it does it against whatever is already on 8000.
    """
    fake_browser = tmp_path / "fake-browser"
    fake_browser.write_text("#!/bin/sh\nexec sleep 30\n")
    fake_browser.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        SPATIAL_KIOSK_RUN_DIR=str(tmp_path / "run"),
        SPATIAL_KIOSK_BROWSER=str(fake_browser),
        # Discard-protocol port: nothing answers, so no surface is ever opened.
        SPATIAL_HEALTH_URL="http://127.0.0.1:9/api/health",
        SPATIAL_HEALTH_TIMEOUT_S="1",
        SPATIAL_PORT=port,
    )
    return environment


def _kill_pid_file(pid_file: Path) -> None:
    if pid_file.exists():
        subprocess.run(["kill", pid_file.read_text().strip()], check=False)


def test_the_surface_waits_for_health_before_it_opens(tmp_path: Path) -> None:
    with _Health(unhealthy_probes=3) as health:
        result = _surface_up(tmp_path, health.url)
    pid_file = tmp_path / "run" / "display-2.pid"
    try:
        assert result.returncode == 0, result.stderr
        assert "opening the surface on display 2" in result.stdout
        # It really waited: four probes, not one. A script that opened the browser
        # immediately would report one, and a script that slept a fixed time would still
        # be sleeping.
        assert health.probes == 4
        assert "4 probe(s)" in result.stdout
        assert pid_file.exists()
        assert int(pid_file.read_text().strip()) > 0
    finally:
        _kill_pid_file(pid_file)


def test_a_server_that_never_answers_opens_no_surface(tmp_path: Path) -> None:
    """A surface opened onto nothing is a black desk that never retries the snapshot."""
    with _Health(unhealthy_probes=10_000) as health:
        result = _surface_up(tmp_path, health.url, timeout_s="2")
        probes = health.probes
    assert result.returncode == 75
    assert "did not answer" in result.stderr
    assert "opening the surface" not in result.stdout
    assert not (tmp_path / "run" / "display-2.pid").exists()
    # It did try, repeatedly, rather than failing on the first refusal — and it stopped at
    # the deadline rather than probing forever.
    assert 3 <= probes <= 100


def test_nothing_orders_the_surface_by_sleeping_a_guess() -> None:
    """The one `sleep` in the tree is the interval *between* health probes."""
    for unit in (SERVICE, PLIST):
        assert "sleep" not in unit.read_text()
    assert "sleep" not in BOOT.read_text()
    source = SURFACE_UP.read_text()
    code = [line for line in source.splitlines() if not line.lstrip().startswith("#")]
    assert [line for line in code if "sleep " in line] == ['  sleep "${INTERVAL_S}"']
    # Paired positive: the wait is a health probe, and it is the health *endpoint*.
    assert "curl" in source
    assert "/api/health" in source


def test_the_boot_script_backgrounds_the_surface_and_execs_the_server() -> None:
    source = BOOT.read_text()
    assert "surface-up.sh" in source
    # `exec`, so the process the platform supervises and counts crashes for is uvicorn.
    assert "exec env PYTHONUNBUFFERED=1 python3 -m uvicorn" in source
    assert "python3" in source and "python -m" not in source


def _service() -> dict[str, dict[str, list[str]]]:
    """A systemd unit, by section and key. Hand-parsed: `configparser` lowercases keys,
    which systemd does not, and it keeps only the last of a repeated `Environment=`."""
    sections: dict[str, dict[str, list[str]]] = {}
    current: dict[str, list[str]] = {}
    for raw in SERVICE.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], {})
            continue
        key, _, value = line.partition("=")
        current.setdefault(key, []).append(value)
    return sections


def _one(section: dict[str, list[str]], key: str) -> str:
    values = section[key]
    assert len(values) == 1, f"{key} appears {len(values)} times"
    return values[0]


def test_the_systemd_unit_does_not_run_as_root() -> None:
    service = _service()["Service"]
    assert _one(service, "User") == "spatial"
    assert _one(service, "Group") == "spatial"
    assert "User=root" not in SERVICE.read_text()
    # And the account cannot write the tree it serves.
    assert _one(service, "ProtectSystem") == "strict"
    assert _one(service, "ReadWritePaths") == "/var/lib/spatial"
    assert _one(service, "NoNewPrivileges") == "true"


def test_the_systemd_unit_bounds_its_restarts_and_backs_off() -> None:
    parsed = _service()
    unit = parsed["Unit"]
    service = parsed["Service"]
    assert _one(service, "Restart") == "on-failure"
    # Both sides: a zero backoff is a crash loop at full speed, and a minute is a desk that
    # looks dead.
    assert 1 <= int(_one(service, "RestartSec")) <= 30
    assert 2 <= int(_one(unit, "StartLimitBurst")) <= 10
    assert 60 <= int(_one(unit, "StartLimitIntervalSec")) <= 900


def test_the_systemd_unit_logs_to_the_journal_and_not_to_a_file() -> None:
    service = _service()["Service"]
    assert _one(service, "StandardOutput") == "journal"
    assert _one(service, "StandardError") == "journal"
    assert ".log" not in SERVICE.read_text()


def test_the_systemd_unit_starts_the_shared_boot_script() -> None:
    service = _service()["Service"]
    assert _one(service, "ExecStart") == "/opt/spatial/packaging/appliance-boot.sh"
    # No ExecStartPost ordering the surface a second way: one mechanism, both platforms.
    assert "ExecStartPost" not in SERVICE.read_text()


def _plist() -> dict[str, object]:
    return plistlib.loads(PLIST.read_bytes())


def test_the_launchd_job_restarts_on_failure_only_and_throttles() -> None:
    parsed = _plist()
    assert parsed["Label"] == "com.spatial.desk"
    assert parsed["RunAtLoad"] is True
    keep_alive = parsed["KeepAlive"]
    assert isinstance(keep_alive, dict)
    # A clean stop is an operator's decision, not a crash.
    assert keep_alive["SuccessfulExit"] is False
    throttle = parsed["ThrottleInterval"]
    assert isinstance(throttle, int)
    assert 5 <= throttle <= 60


def test_the_launchd_job_is_an_agent_that_never_runs_as_root() -> None:
    parsed = _plist()
    # A LaunchAgent runs as the logged-in user; `UserName` is a daemon key, and setting it
    # is how a job ends up as root by accident.
    assert "UserName" not in parsed
    assert "GroupName" not in parsed
    arguments = parsed["ProgramArguments"]
    assert isinstance(arguments, list)
    assert "/opt/spatial/packaging/appliance-boot.sh" in " ".join(
        item for item in arguments if isinstance(item, str)
    )


def test_the_launchd_job_logs_to_the_unified_log_and_not_to_a_file() -> None:
    parsed = _plist()
    # launchd sends stdout nowhere unless given a path, and a path is a file the appliance
    # appends to forever. `logger` is the platform's journal.
    assert "StandardOutPath" not in parsed
    assert "StandardErrorPath" not in parsed
    arguments = parsed["ProgramArguments"]
    assert isinstance(arguments, list)
    assert "logger" in " ".join(item for item in arguments if isinstance(item, str))


def test_the_launchd_job_asks_the_crash_loop_guard_to_exit_zero() -> None:
    """launchd stops restarting only on a successful exit; systemd wants the opposite."""
    environment = _plist()["EnvironmentVariables"]
    assert isinstance(environment, dict)
    assert environment["SPATIAL_CRASH_LOOP_EXIT"] == "0"
    assert "SPATIAL_CRASH_LOOP_EXIT" not in SERVICE.read_text()
    assert 'SPATIAL_CRASH_LOOP_EXIT:-78}' in BOOT.read_text()


def test_a_crash_loop_stops_rather_than_restarting_quietly(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    now = int(time.time())
    (state / "recent-starts").write_text(
        "".join(f"{now - offset}\n" for offset in (4, 3, 2, 1))
    )
    environment = _boot_env(tmp_path, "8970")
    environment.update(
        SPATIAL_STATE_DIR=str(state),
        SPATIAL_CRASH_LIMIT="5",
        SPATIAL_CRASH_WINDOW_S="300",
        SPATIAL_CRASH_LOOP_EXIT="78",
    )
    result = subprocess.run(
        [str(BOOT)], capture_output=True, text=True, timeout=60, env=environment, check=False
    )
    assert result.returncode == 78
    assert "crash loop" in result.stderr
    # It refused before starting anything, and it said how many times.
    assert "5 times" in result.stderr


def test_a_start_under_the_limit_is_recorded_and_not_refused(tmp_path: Path) -> None:
    """The paired positive: the guard counts every start, and four in five minutes boots.

    Without this, deleting the whole guard would leave the refusal test green by never
    reaching the branch, and a desk with a stale starts file would refuse to boot forever.
    """
    state = tmp_path / "state"
    state.mkdir()
    starts = state / "recent-starts"
    now = int(time.time())
    starts.write_text("".join(f"{now - offset}\n" for offset in (3, 2, 1)))
    environment = _boot_env(tmp_path, "8971")
    environment.update(
        SPATIAL_STATE_DIR=str(state),
        SPATIAL_CRASH_LIMIT="5",
        SPATIAL_CRASH_WINDOW_S="300",
        SPATIAL_CRASH_LOOP_EXIT="78",
    )
    process = subprocess.Popen(
        [str(BOOT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if len(starts.read_text().split()) == 4:
                break
            time.sleep(0.2)
        # The fourth start was recorded, and the process did not refuse it.
        assert len(starts.read_text().split()) == 4
        assert process.poll() != 78
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_an_old_start_falls_out_of_the_window(tmp_path: Path) -> None:
    """A desk that booted five times last week is not in a crash loop today."""
    state = tmp_path / "state"
    state.mkdir()
    now = int(time.time())
    (state / "recent-starts").write_text(
        "".join(f"{now - offset}\n" for offset in (10_000, 9_000, 8_000, 7_000))
    )
    environment = _boot_env(tmp_path, "8972")
    environment.update(
        SPATIAL_STATE_DIR=str(state),
        SPATIAL_CRASH_LIMIT="2",
        SPATIAL_CRASH_WINDOW_S="300",
        SPATIAL_CRASH_LOOP_EXIT="78",
    )
    process = subprocess.Popen(
        [str(BOOT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    try:
        # Only this start is inside the window, so a limit of 2 does not trip.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if len((state / "recent-starts").read_text().split()) == 1 or process.poll():
                break
            time.sleep(0.2)
        remaining = (state / "recent-starts").read_text().split()
        assert len(remaining) == 1
        # The one survivor is this start, not one of the four old ones. Compared with a
        # tolerance because the script stamps its own clock a moment after the test does.
        assert 0 <= int(remaining[0]) - now <= 30
        assert process.poll() != 78
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_the_commissioning_document_records_the_whole_procedure() -> None:
    text = COMMISSIONING.read_text()
    for index, step in enumerate(
        ("Mount", "Aim", "Plug in", "Install", "Provision", "Calibrate", "Verify"), start=1
    ):
        assert f"## {index}. {step}" in text
    # The two things a commissioned desk is unsafe without.
    assert "must not run as root" in text
    assert "Cold boot" in text
    # Both units are named, so the document is the one an operator can follow end to end.
    assert "spatial.service" in text
    assert "com.spatial.desk.plist" in text
