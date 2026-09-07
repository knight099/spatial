"""The port a real browser arrives through, and the one exception it raises.

`build_browser` is the fail-closed seam `providers/pointer/base.py` and
`providers/desktop/base.py` are: it raises rather than returning a stand-in, because a
`FakeBrowser` behind this function would be a desk that reports it navigated somewhere. The
`websockets` import happens inside the branch that needs it, so this module imports on a machine
with nothing installed, and constructing the adapter opens no socket: the endpoint is asked on
first use, so the refusal a station really gets is "nothing answered", raised at the call.

**Why the reason is a `TreeUnknown`.** The same three absences, named once:
`no_adapter` is no debugging endpoint configured or no `browser` extra installed,
`permission_not_granted` is an endpoint that answered and refused, and `window_gone` is a tab or a
page that is no longer there. A fourth enum spelling the same three would be a fourth answer to
"which half is missing".

**Why it is an `OSError`.** `core.do.gateway._HANDLER_FAILURES` turns an `OSError` raised inside a
handler into an audited refusal and takes the process down for anything else. A browser is quit,
crashed and restarted by the person using it, many times a shift, so the *usual* case is a call
already in flight when the thing on the other end goes away. A refusal is the honest answer;
returning an empty tab tuple would be a confident claim that nobody has a browser open.

**Why the host is not configurable.** The endpoint is `127.0.0.1` and there is no setting that
points it elsewhere. A debugging port carries no authentication at all — anything that can reach it
can read every page and type into every field — so a station that could be configured to attach to
another machine's browser is a station that could be configured to read somebody else's session.
The port is a setting because a person chooses it when they start their own browser; the host is
not, because there is no answer to it but this machine.
"""

from __future__ import annotations

from core.computer.browser import Browser
from core.computer.tree import TreeUnknown

#: Loopback, and not a setting. See the module docstring.
DEBUG_HOST = "127.0.0.1"

EXTRA_HINT = "install the `browser` extra"
PORT_HINT = "set `SPATIAL_COMPUTER_BROWSER_DEBUG_PORT` to the port that browser is listening on"
ENDPOINT_HINT = (
    "start the browser with `--remote-debugging-port=<port>`; this desk attaches to a browser a "
    "person opened and never starts one of its own"
)


class BrowserUnavailable(OSError):
    """No browser, with the reason carried rather than described."""

    def __init__(self, reason: TreeUnknown, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


def build_browser(*, port: int, timeout_s: float) -> Browser:
    """A browser this desk may attach to, or a refusal that says which half is missing.

    Two refusals, and they are different absences: no port was configured — the default, and the
    state of every desk in this repository — or the `browser` extra is not installed. Neither is a
    reachable browser, and neither is an empty tab list.

    Nothing is attached here. The endpoint is asked on first use, so a browser started after the
    server is reachable without a restart, and a browser quit during a shift is a refusal on the
    next call rather than a stale tab list.
    """
    if port <= 0:
        raise BrowserUnavailable(
            TreeUnknown.no_adapter,
            f"no browser debugging port is configured for this station; {PORT_HINT}, and {ENDPOINT_HINT}",
        )
    try:
        from providers.browser.cdp import DevToolsBrowser
    except ImportError as error:
        # `websockets` is what is missing. The import is the check: a version test would be a
        # second answer to a question the import already answers.
        raise BrowserUnavailable(
            TreeUnknown.no_adapter,
            f"this desk cannot speak the DevTools Protocol: {EXTRA_HINT}",
        ) from error
    return DevToolsBrowser(port=port, timeout_s=timeout_s)


__all__ = [
    "DEBUG_HOST",
    "ENDPOINT_HINT",
    "EXTRA_HINT",
    "PORT_HINT",
    "BrowserUnavailable",
    "build_browser",
]
