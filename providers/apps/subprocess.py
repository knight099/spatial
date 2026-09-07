"""Running somebody else's program as a child process: what it inherits, and how it is ended.

The `AppProcess` adapter, and the only place in the repository that starts a third-party program.
Three decisions, each of which is the reason this file exists rather than a `create_subprocess_exec`
call inside the host:

**The environment is built, never inherited.** `app_environment` returns a fresh dictionary. Nothing
from `os.environ` reaches the child — not `SPATIAL_DO_TOKEN_SECRET`, not an API key, not a `.env`
that a developer sourced into their shell. The obvious implementation copies the environment and
deletes the names it knows about, which is a blocklist that has to be extended every time a setting
is added; this is the other way round, so a new secret is excluded by having never been added.

**Pipes only, and a working directory of its own.** The child gets stdin, stdout and stderr and no
other descriptor, and `cwd` is the app's own data directory. It has no path field in the protocol to
name anything else with, and a relative path it opens itself lands inside its own directory.

**It is asked to stop, and then it is stopped.** SIGTERM, a grace period, SIGKILL. An app that traps
SIGTERM and keeps drawing is exactly the case the second signal exists for, so `stop` is not
finished until `returncode` is set.

The memory ceiling is `RLIMIT_AS` in a `preexec_fn`, which is POSIX-only and best-effort: an address
space limit is not an RSS limit. It is here as a backstop against a runaway allocation, not as a
guarantee, and the docstring says so rather than the name implying otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import resource
import subprocess
from collections.abc import Sequence
from pathlib import Path

from core.sdk.host import AppTimeout
from core.sdk.limits import AppLimits
from core.sdk.protocol import MAX_MESSAGE_BYTES

#: How much is read from the child per tick. One chunk a frame is deliberate back-pressure: a
#: flooding app fills a pipe and waits, rather than being drained as fast as it can write.
READ_CHUNK = 64 * 1024

#: The child's `PATH`. Explicit, and not the desk's: an app resolves the interpreter it was launched
#: with, and has no business finding anything else by name.
DEFAULT_PATH = "/usr/bin:/bin"


def app_environment(data_dir: Path, *, path: str = DEFAULT_PATH) -> dict[str, str]:
    """Everything the child gets, built from nothing. `os.environ` is not read here at all."""
    return {
        "PATH": path,
        "HOME": str(data_dir),
        "TMPDIR": str(data_dir / "tmp"),
        # A deterministic, unbuffered, byte-code-free interpreter: the transport is line-oriented,
        # so a buffered child looks exactly like a hung one.
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


class SubprocessApp:
    """An app in a child process, speaking newline-delimited JSON over its own pipes."""

    def __init__(
        self,
        argv: Sequence[str],
        data_dir: Path,
        *,
        limits: AppLimits | None = None,
        path: str = DEFAULT_PATH,
    ) -> None:
        if not argv:
            raise ValueError("an app needs an argv to launch")
        self._argv = tuple(argv)
        self._data_dir = data_dir
        self._limits = limits or AppLimits()
        self._path = path
        self._process: asyncio.subprocess.Process | None = None
        self._buffer = bytearray()

    @property
    def environment(self) -> dict[str, str]:
        """What the child would be given. A property so a test can assert it without launching."""
        return app_environment(self._data_dir, path=self._path)

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def _limit_memory(self) -> None:
        """In the child, between fork and exec. Best-effort address space cap; see the module doc."""
        cap = self._limits.max_rss_mb * 1024 * 1024
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    async def start(self, *, timeout_s: float) -> None:
        (self._data_dir / "tmp").mkdir(parents=True, exist_ok=True)
        self._process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                *self._argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self._data_dir,
                env=self.environment,
                # Not inherited, and not `os.setsid`: the app is in this process group so a
                # supervisor killing the desk cannot leave an app behind.
                close_fds=True,
                preexec_fn=self._limit_memory if os.name == "posix" else None,
            ),
            timeout_s,
        )

    def _require(self) -> asyncio.subprocess.Process:
        if self._process is None:
            raise OSError("this app has not been started")
        return self._process

    async def send(self, line: bytes) -> None:
        stdin = self._require().stdin
        if stdin is None or not self.running:
            raise OSError("this app's input pipe is closed")
        stdin.write(line)
        await stdin.drain()

    async def lines(self, *, timeout_s: float) -> tuple[bytes, ...]:
        """Complete lines that have arrived. `AppTimeout` only for a sentence left unfinished."""
        stdout = self._require().stdout
        if stdout is None:
            raise OSError("this app has no output pipe")
        complete: list[bytes] = []
        expired = False
        while True:
            while (newline := self._buffer.find(b"\n")) >= 0:
                complete.append(bytes(self._buffer[:newline]))
                del self._buffer[: newline + 1]
            if complete or expired:
                break
            try:
                chunk = await asyncio.wait_for(stdout.read(READ_CHUNK), timeout_s)
            except TimeoutError:
                expired = True
                continue
            if not chunk:
                break
            self._buffer.extend(chunk)
        if len(self._buffer) > MAX_MESSAGE_BYTES:
            # A very long line with no newline in it is not a slow app, it is an app writing
            # something that is not a message. Dropped rather than accumulated, so the host's
            # failure ceiling ends it instead of this buffer growing until the desk does.
            self._buffer.clear()
            raise AppTimeout(f"this app wrote more than {MAX_MESSAGE_BYTES} bytes with no newline")
        if expired and self._buffer:
            raise AppTimeout(f"this app was mid-message after {timeout_s:.2f} seconds")
        return tuple(complete)

    async def stop(self, *, grace_s: float) -> None:
        """SIGTERM, wait, SIGKILL. Returns only once the child has actually gone."""
        process = self._process
        if process is None or process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), grace_s)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


__all__ = ["DEFAULT_PATH", "READ_CHUNK", "SubprocessApp", "app_environment"]
