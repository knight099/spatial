"""Which display is the projector, and why.

A desk with no monitor still has to put its surface somewhere, and the machine cannot
be asked: nobody is standing at a keyboard when the appliance boots. So the choice is
made from what the platform reports, and it is made *with a reason* — a projector that
silently landed on the operator's laptop panel is the failure this module exists to
prevent, and "no projector" is an answer a one-display development machine must be able
to give.

Enumeration is platform work and is kept behind `DisplayEnumerator` so the suite runs
headless. The parsing is separate from the process call for the same reason: the parsers
are pure and are tested against recorded output from both platforms, so the untested
surface is one `subprocess.run` per platform rather than the whole path.

No new dependency: `system_profiler` ships with macOS and `xrandr` with any X session.
A Wayland desk reports nothing through `xrandr`, which is a `None` with a stated reason
rather than a crash.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from dataclasses import dataclass
from typing import Protocol

from apps.spatial_server import LOGGER_NAME

logger = logging.getLogger(LOGGER_NAME)

# A display enumeration is not worth blocking a boot on.
ENUMERATION_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class DiscoveredDisplay:
    index: int
    resolution: tuple[int, int]
    is_primary: bool
    name: str | None = None


@dataclass(frozen=True)
class ProjectorChoice:
    """The chosen display, or `None` — and in both cases why.

    The reason is returned rather than logged inside the choice: `choose_projector` is
    pure, and an operator asking "why is the desk not projecting?" is asking a question
    the answer to which has to survive as far as the diagnostics.
    """

    display: DiscoveredDisplay | None
    reason: str


class DisplayEnumerator(Protocol):
    def displays(self) -> tuple[DiscoveredDisplay, ...]: ...


def choose_projector(
    displays: tuple[DiscoveredDisplay, ...], configured: int | None
) -> ProjectorChoice:
    """Pure. A configured index wins; otherwise the first non-primary display.

    The primary display is never chosen by default, because a monitor is not a
    projector: choosing it fills the operator's screen with the desk surface and leaves
    the projector dark.
    """
    if configured is not None:
        match = next((item for item in displays if item.index == configured), None)
        if match is None:
            return ProjectorChoice(
                None,
                f"configured display index {configured} is not among the "
                f"{len(displays)} display(s) this machine reports",
            )
        return ProjectorChoice(match, f"display {configured} was configured explicitly")
    if not displays:
        return ProjectorChoice(None, "this machine reports no displays at all")
    secondary = next((item for item in displays if not item.is_primary), None)
    if secondary is None:
        return ProjectorChoice(
            None,
            f"the only display(s) this machine reports are primary "
            f"({len(displays)}), and a monitor is not a projector",
        )
    return ProjectorChoice(secondary, f"display {secondary.index} is the first non-primary display")


def enumerate_displays(enumerator: DisplayEnumerator | None = None) -> tuple[DiscoveredDisplay, ...]:
    source = enumerator if enumerator is not None else platform_enumerator()
    try:
        return source.displays()
    except OSError as error:
        # A missing `xrandr`, a locked-down `system_profiler`, or no display server at
        # all: none of them may stop a server that is otherwise healthy.
        logger.warning("Display enumeration failed, continuing with no displays: %s", error)
        return ()


def platform_enumerator() -> DisplayEnumerator:
    if platform.system() == "Darwin":
        return SystemProfilerDisplays()
    return XrandrDisplays()


class SystemProfilerDisplays:
    """macOS, via `system_profiler SPDisplaysDataType -json`."""

    def displays(self) -> tuple[DiscoveredDisplay, ...]:
        completed = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=ENUMERATION_TIMEOUT_S,
            check=False,
        )
        if completed.returncode != 0:
            raise OSError(f"system_profiler exited {completed.returncode}")
        return parse_system_profiler(completed.stdout)


class XrandrDisplays:
    """X11, via `xrandr --listmonitors`. A Wayland session reports nothing."""

    def displays(self) -> tuple[DiscoveredDisplay, ...]:
        completed = subprocess.run(
            ["xrandr", "--listmonitors"],
            capture_output=True,
            text=True,
            timeout=ENUMERATION_TIMEOUT_S,
            check=False,
        )
        if completed.returncode != 0:
            raise OSError(f"xrandr exited {completed.returncode}")
        return parse_xrandr_monitors(completed.stdout)


def parse_system_profiler(payload: str) -> tuple[DiscoveredDisplay, ...]:
    """Pure. `spdisplays_main` marks the primary; `_spdisplays_resolution` carries pixels.

    `_spdisplays_resolution`, not `_spdisplays_pixels`: the logical resolution is the CSS
    pixel space the browser lays the surface out in, and the warp
    (`core.surface.warp.matrix3d_from_homography`) is expressed in CSS pixels. A Retina
    panel's native count would scale the whole desk by two.

    Anything unparseable is dropped rather than guessed: a display whose resolution we
    cannot read is a display we cannot warp to.
    """
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return ()
    displays: list[DiscoveredDisplay] = []
    for card in _as_dicts(parsed.get("SPDisplaysDataType") if isinstance(parsed, dict) else None):
        for entry in _as_dicts(card.get("spdisplays_ndrvs")):
            resolution = _resolution_from(entry.get("_spdisplays_resolution"))
            if resolution is None:
                continue
            name = entry.get("_name")
            displays.append(
                DiscoveredDisplay(
                    index=len(displays),
                    resolution=resolution,
                    is_primary=entry.get("spdisplays_main") == "spdisplays_yes",
                    name=name if isinstance(name, str) else None,
                )
            )
    return tuple(displays)


def parse_xrandr_monitors(payload: str) -> tuple[DiscoveredDisplay, ...]:
    """Pure. `xrandr --listmonitors` marks the primary with a `*` before the name.

    A line reads, with the index already in it:
        ` 0: +*HDMI-1 1920/598x1080/336+0+0  HDMI-1`
    """
    displays: list[DiscoveredDisplay] = []
    for line in payload.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].endswith(":"):
            continue
        try:
            index = int(fields[0].rstrip(":"))
        except ValueError:
            continue
        # `1920/598x1080/336+0+0` — pixels, then the physical millimetres of that axis,
        # then the origin. Only the pixels matter here.
        geometry = fields[2].split("+")[0].split("x")
        if len(geometry) != 2:
            continue
        resolution = _resolution_from(
            " x ".join(axis.split("/")[0] for axis in geometry)
        )
        if resolution is None:
            continue
        displays.append(
            DiscoveredDisplay(
                index=index,
                resolution=resolution,
                is_primary="*" in fields[1],
                name=fields[1].lstrip("+*"),
            )
        )
    return tuple(displays)


def _resolution_from(value: object) -> tuple[int, int] | None:
    """`"1920 x 1080 @ 60Hz"` → `(1920, 1080)`. The first two integers, and no others.

    A refresh rate follows on macOS and is dropped. Anything that does not yield two
    leading integers yields `None`: a resolution we half-read is a resolution we would
    warp to wrongly.
    """
    if not isinstance(value, str):
        return None
    numbers: list[int] = []
    for part in value.replace("x", " ").split():
        if not part.isdigit():
            break
        numbers.append(int(part))
    if len(numbers) < 2 or numbers[0] <= 0 or numbers[1] <= 0:
        return None
    return (numbers[0], numbers[1])


def _as_dicts(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
