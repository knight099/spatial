"""Adapters for the host's own windows — the platform end of `core.computer.apps.WindowHost`.

`providers.desktop`, not `providers.windows`: the port is about the windows on somebody's desk,
and a package called `windows` reads as an operating system rather than as a thing on a screen.

Nothing is imported here. Both modules are absent from the industrial artefact
(`core.editions.manifest.INDUSTRIAL`), and `base.build_window_host` is the fail-closed seam that
raises rather than returning a stand-in.
"""

from __future__ import annotations

__all__: list[str] = []
