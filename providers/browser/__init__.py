"""Adapters behind `core.computer.browser.Browser` — a browser this desk *attaches to*.

Nothing is imported at package level, for the reason `providers/desktop/__init__.py` says nothing
at package level either: `providers.browser` is excluded from the industrial artefact, and a module
that imports its platform half on the way past turns a fail-closed seam into an import error.

**The desk attaches; it never launches.** `providers/browser/cdp.py` speaks the Chrome DevTools
Protocol to a browser somebody already started with a debugging port open. It holds no browser
binary, no profile and no launcher, so there is nothing here that could start one — which is the
same sentence `computer.launch_app` being the sole `Capability.process_launch` declarer makes about
the rest of the tree, said this time by absence rather than by a gate. That is also why the
alternative was declined: a driver that manages its own browser process would put "start a browser"
inside a package with no gateway in front of it.
"""

from __future__ import annotations

__all__: list[str] = []
