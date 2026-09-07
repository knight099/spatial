"""`core.computer.browser.Browser` over the Chrome DevTools Protocol.

The desk attaches to a browser a person started with `--remote-debugging-port`. It holds no browser
binary and no launcher, so `computer.launch_app` stays the only thing in this tree that can start a
process — said here by absence rather than by a gate.

Everything that decides anything is a pure function of what came back over the wire —
`tab_infos`, `element_nodes`, `click_point` — on the
`providers.vision.hands_tasks.hand_states_from_result` precedent. `_call` and `_targets`
are the transport, and they are `# pragma: no cover` for the reason
`MacOSAccessibilityTree._read` is: there is no way to exercise them without a real browser
listening on a real port, and pretending otherwise with a loopback stand-in would be a suite that
asserts a socket rather than a decision.

Five things this adapter deliberately does not do:

**It never reads a form field's value.** The DOM walk takes a role, an accessible name, an enabled
flag and a rectangle, and no `value` — so an `ElementNode` from this adapter always carries
`value=None`. A page's field may hold somebody's password, and a desk that put one in an
`ElementNode` would have put it wherever that node is published next. `fill` proves it worked by
comparing a *length*, which is the same rule `BrowserBroker.pending` follows.

**It reports no screen-space geometry.** `bounds_px` here is the page's own viewport rectangle in
CSS pixels, because that is the only frame a browser reports. It is not where the element is on the
operator's display: nothing in the protocol says where the window is, so a screen coordinate would
be a number nobody measured. The consequence is that a browser element never reaches
`core.fusion.correlate.by_proximity` — the same refusal `QuartzWindowHost` makes about
`WindowInfo.origin_px`, for the same reason. The rectangle's one use is the click point the page
itself reported.

**It never acts on an element it cannot uniquely identify.** An element handle is a fingerprint of
what the page said about that element — role, accessible name and rectangle — computed by the same
JavaScript on the read and on the action, so the two agree by construction. Zero matches or two
matches is `False`, never a guess: clicking the wrong "Delete" because two of them share a name is
the failure this refuses to risk. A page that changed between the read and the click therefore
fails to match, which is the answer wanted.

**It never clicks a point something else is on top of.** The walk asks
`document.elementFromPoint` whether the element it matched is really the thing at that point, so a
modal, a cookie banner or a sticky header that arrived after the read makes the click refuse rather
than land on the overlay.

**No value is ever interpolated into a script.** The only string this module ever places in
JavaScript is a 16-character hexadecimal fingerprint it computed itself, checked against
`_FINGERPRINT` before use. Text reaches the page through `Input.insertText`, as a protocol
parameter.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Mapping, Sequence

from core.computer.browser import TabInfo, origin_of
from core.computer.models import screen_text
from core.computer.tree import MAX_TREE_NODES, ElementNode, TreeUnknown
from providers.browser.base import DEBUG_HOST, BrowserUnavailable

#: What a page may be asked for. `type == "page"` only: a service worker and an iframe target are
#: not tabs an operator means, and a `devtools://` target is the debugger looking at itself.
PAGE_TYPE = "page"
DEVTOOLS_SCHEME = "devtools://"

#: An element handle, as this module mints one. Checked before it is placed in a script.
_FINGERPRINT = re.compile(r"^[0-9a-f]{16}$")

#: The bound on one page's controls. `MAX_TREE_NODES` rather than a second number: a page is an
#: application's own hierarchy, and it is bounded for the reason a window's is.
MAX_ELEMENTS = MAX_TREE_NODES

NO_MATCH = "no element on that page matched that handle"
AMBIGUOUS = "two elements on that page matched that handle"
COVERED = "something else is on top of that element"

#: The walk, and the fingerprint, in one constant used by every path. Both sides compute the same
#: hash over the same string, so a handle minted by a read is recognised by an action without this
#: process ever having to say which element it meant.
_HELPERS = r"""
const __spatialFingerprint = (text) => {
  let a = 0x811c9dc5, b = 0x01000193;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    a = ((a ^ c) * 0x01000193) >>> 0;
    b = ((b + c) * 0x85ebca6b) >>> 0;
  }
  return a.toString(16).padStart(8, '0') + b.toString(16).padStart(8, '0');
};
const __spatialWalk = () => {
  const selector = 'a[href],button,input,select,textarea,summary,[role],[tabindex]';
  const found = [];
  for (const el of document.querySelectorAll(selector)) {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    const role = (el.getAttribute('role') || el.tagName || '').toLowerCase();
    if (!role) continue;
    /* Never `el.value`: that is the person's own content, and it may be a password. */
    const named = el.getAttribute('aria-label') || el.getAttribute('placeholder')
      || el.getAttribute('title') || el.innerText || el.getAttribute('name') || '';
    const label = named.replace(/\s+/g, ' ').trim().slice(0, 120);
    const box = [Math.round(rect.left), Math.round(rect.top),
                 Math.round(rect.width), Math.round(rect.height)];
    const enabled = !el.disabled && el.getAttribute('aria-disabled') !== 'true';
    found.push({
      element: el,
      handle: __spatialFingerprint(role + '' + label + '' + box.join(',')),
      role: role, label: label, bounds: box, enabled: enabled,
    });
  }
  return found;
};
"""

#: One round trip: every control the page describes, with the handle an action will be given back.
_READ_JS = (
    _HELPERS
    + """
__spatialWalk().map((item) => ({
  handle: item.handle, role: item.role, label: item.label,
  bounds: item.bounds, enabled: item.enabled,
}));
"""
)


def _match_js(handle: str, body: str) -> str:
    """A script that finds one element by handle and then does `body`, or answers why it did not."""
    if not _FINGERPRINT.match(handle):
        # Not reachable through the broker, which only ever passes a handle a read minted. Here
        # because "the only string that reaches a script is a fingerprint" has to be true of the
        # function that builds the script, not only of its callers.
        raise ValueError(f"not an element handle: {handle!r}")
    return (
        _HELPERS
        + f"""
(() => {{
  const hits = __spatialWalk().filter((item) => item.handle === {json.dumps(handle)});
  /* Zero and two are different facts, and neither is an action. */
  if (hits.length === 0) return {{ok: false, why: {json.dumps(NO_MATCH)}}};
  if (hits.length > 1) return {{ok: false, why: {json.dumps(AMBIGUOUS)}}};
  const found = hits[0];
  {body}
}})();
"""
    )


#: Where a click would land, asked of the page rather than computed here — and whether the page
#: agrees that the matched element is really what is at that point.
_CLICK_BODY = f"""
  const rect = found.element.getBoundingClientRect();
  const x = rect.left + rect.width / 2;
  const y = rect.top + rect.height / 2;
  const at = document.elementFromPoint(x, y);
  if (at === null || !(at === found.element || found.element.contains(at)))
    return {{ok: false, why: {json.dumps(COVERED)}}};
  return {{ok: true, x: Math.round(x), y: Math.round(y)}};
"""

#: Focus the field and select whatever is in it, so the text that follows replaces rather than
#: appends. Nothing is read out of it: a selection is not a value.
_FOCUS_BODY = """
  found.element.focus();
  if (typeof found.element.select === 'function') found.element.select();
  return {ok: document.activeElement === found.element};
"""

#: How many characters the field holds now. A length, never the characters.
_LENGTH_BODY = """
  const held = found.element.value;
  return {ok: true, length: typeof held === 'string' ? held.length : -1};
"""


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def tab_infos(entries: Sequence[Mapping[str, object]]) -> tuple[TabInfo, ...]:
    """The `/json/list` payload as tabs, in the order the browser gave them.

    Pages only, and never the debugger's own target. `active` is `False` on every tab, because the
    protocol does not say which one an operator is looking at — an absence stated rather than
    guessed, the way `WindowInfo.origin_px` is `None` rather than `(0, 0)`.
    """
    found: list[TabInfo] = []
    for entry in entries:
        if _text(entry.get("type")) != PAGE_TYPE:
            continue
        target_id = _text(entry.get("id"))
        url = _text(entry.get("url"))
        if not target_id or url.startswith(DEVTOOLS_SCHEME):
            continue
        title = _text(entry.get("title"))
        found.append(
            TabInfo(
                handle=target_id,
                # A page sets its own title. An empty one is `None`: a tab with no title and a
                # tab whose title we did not get are different facts.
                title=screen_text(title) if title else None,
                origin=origin_of(url),
            )
        )
    return tuple(found)


def element_nodes(descriptors: Sequence[Mapping[str, object]]) -> tuple[ElementNode, ...]:
    """The walk's own output as `ElementNode`s, bounded and with nothing added.

    A descriptor missing a handle, a role or a well-formed rectangle is dropped rather than
    defaulted: an element at `(0, 0)` with no name is a click waiting to happen somewhere nobody
    asked for. `value` is never set — see the module docstring.
    """
    found: list[ElementNode] = []
    for descriptor in descriptors[:MAX_ELEMENTS]:
        handle = _text(descriptor.get("handle"))
        role = _text(descriptor.get("role"))
        bounds = descriptor.get("bounds")
        if not _FINGERPRINT.match(handle) or not role:
            continue
        if not isinstance(bounds, list) or len(bounds) != 4:
            continue
        if not all(isinstance(number, int) and not isinstance(number, bool) for number in bounds):
            continue
        left, top, width, height = (int(number) for number in bounds)
        if width <= 0 or height <= 0:
            continue
        found.append(
            ElementNode(
                handle=handle,
                role=role,
                label=screen_text(_text(descriptor.get("label"))),
                bounds_px=(left, top, width, height),
                enabled=descriptor.get("enabled") is not False,
            )
        )
    return tuple(found)


def click_point(result: Mapping[str, object]) -> tuple[int, int] | None:
    """The viewport point a click should be sent to, or `None` when the page said not to.

    `None` covers all three refusals the script can answer with — nothing matched, two things
    matched, something else is on top — and one more this side: a coordinate that is not two
    plain integers. A `(0, 0)` fallback here would click the top-left corner of somebody's page.
    """
    if result.get("ok") is not True:
        return None
    x, y = result.get("x"), result.get("y")
    if not isinstance(x, int) or not isinstance(y, int) or isinstance(x, bool) or isinstance(y, bool):
        return None
    if x < 0 or y < 0:
        return None
    return x, y


class DevToolsBrowser:
    """A browser attached to over its debugging port, asked afresh on every call.

    It holds no tab list and no element tree: `BrowserBroker` resolves a handle by asking again, so
    a tab that has closed resolves to nothing rather than to whichever tab is there now, and this
    class keeps that true by holding nothing to go stale.
    """

    def __init__(self, *, port: int, timeout_s: float) -> None:
        self._port = port
        self._timeout_s = timeout_s

    # --- the port -----------------------------------------------------------------------------

    def tabs(self) -> tuple[TabInfo, ...]:
        return tab_infos(self._targets())

    def read(self, tab_id: str) -> tuple[ElementNode, ...]:
        found = self._evaluate(tab_id, _READ_JS)
        return element_nodes(found) if isinstance(found, list) else ()

    def navigate(self, tab_id: str, origin: str) -> bool:
        """Whether the browser went there. An `errorText` is a refusal, not a navigation."""
        answer = self._call(tab_id, "Page.navigate", {"url": origin})
        return bool(answer.get("frameId")) and not answer.get("errorText")

    def click(self, tab_id: str, element_id: str) -> bool:
        answer = self._evaluate(tab_id, _match_js(element_id, _CLICK_BODY))
        point = click_point(answer) if isinstance(answer, dict) else None
        if point is None:
            return False
        return self._mouse(tab_id, point)

    def fill(self, tab_id: str, element_id: str, value: str) -> bool:
        """Focus, replace, and then check the *length* the field ended up holding.

        The check is what makes `False` mean something: `Input.insertText` reports nothing, so
        without it a read-only field would be a silent success. A field whose length cannot be
        read at all answers `-1` and refuses — that is a control this desk does not know it typed
        into, not one it knows it did.
        """
        focused = self._evaluate(tab_id, _match_js(element_id, _FOCUS_BODY))
        if not isinstance(focused, dict) or focused.get("ok") is not True:
            return False
        self._call(tab_id, "Input.insertText", {"text": value})
        held = self._evaluate(tab_id, _match_js(element_id, _LENGTH_BODY))
        if not isinstance(held, dict):
            return False
        length = held.get("length")
        return isinstance(length, int) and length == len(value)

    # --- the transport ------------------------------------------------------------------------

    def _mouse(self, tab_id: str, point: tuple[int, int]) -> bool:
        """Press and release at the point the page reported, as a real input event.

        `Input.dispatchMouseEvent` rather than `el.click()`: a synthesised DOM click is not a user
        gesture, and a page is entitled to treat the two differently. The coordinate is the
        element's own, so this is the element rung of the action ladder and not the coordinate one.
        """
        x, y = point
        for kind in ("mousePressed", "mouseReleased"):
            self._call(
                tab_id,
                "Input.dispatchMouseEvent",
                {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1},
            )
        return True

    def _evaluate(self, tab_id: str, script: str) -> object:
        """Run one script and return the value it produced, or `None` if it threw."""
        answer = self._call(
            tab_id, "Runtime.evaluate", {"expression": script, "returnByValue": True}
        )
        if answer.get("exceptionDetails") is not None:
            return None
        result = answer.get("result")
        return result.get("value") if isinstance(result, dict) else None

    def _targets(self) -> tuple[Mapping[str, object], ...]:  # pragma: no cover - needs a browser
        """`/json/list` over loopback HTTP. The one place a URL is built here."""
        url = f"http://{DEBUG_HOST}:{self._port}/json/list"
        try:
            with urllib.request.urlopen(url, timeout=self._timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError) as error:
            raise BrowserUnavailable(
                TreeUnknown.no_adapter,
                f"nothing answered the debugging port on {DEBUG_HOST}:{self._port}",
            ) from error
        return tuple(entry for entry in payload if isinstance(entry, dict))

    def _call(  # pragma: no cover - needs a browser listening on a real port
        self, tab_id: str, method: str, params: Mapping[str, object]
    ) -> Mapping[str, object]:
        """One request and its reply over the tab's own socket, opened and closed per call.

        A per-call socket rather than a pooled one, deliberately: a pooled connection is state
        that outlives the tab it points at, and this adapter's whole shape is that it holds
        nothing that can go stale. The cost is a connect per skill call, which is a browser action
        a person asked for and not a loop.
        """
        from websockets.sync.client import connect

        endpoint = next(
            (
                _text(entry.get("webSocketDebuggerUrl"))
                for entry in self._targets()
                if _text(entry.get("id")) == tab_id
            ),
            "",
        )
        if not endpoint:
            raise BrowserUnavailable(TreeUnknown.window_gone, "that tab is no longer open")
        request = json.dumps({"id": 1, "method": method, "params": dict(params)})
        try:
            with connect(endpoint, open_timeout=self._timeout_s) as socket:
                socket.send(request)
                while True:
                    reply = json.loads(socket.recv(timeout=self._timeout_s))
                    if reply.get("id") == 1:
                        break
        except (OSError, ValueError) as error:
            raise BrowserUnavailable(
                TreeUnknown.window_gone, f"the browser stopped answering during {method}"
            ) from error
        if "error" in reply:
            raise BrowserUnavailable(
                TreeUnknown.permission_not_granted,
                f"the browser refused {method}: {_text(reply['error'].get('message'))}",
            )
        result = reply.get("result")
        return result if isinstance(result, dict) else {}


__all__ = [
    "AMBIGUOUS",
    "COVERED",
    "MAX_ELEMENTS",
    "NO_MATCH",
    "PAGE_TYPE",
    "DevToolsBrowser",
    "click_point",
    "element_nodes",
    "tab_infos",
]
