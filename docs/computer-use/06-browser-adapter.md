# Plan 06 — Browser adapter

Written 2026-09-06, the seventh item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md),
directly after [`05-window-host-adapter.md`](05-window-host-adapter.md) and built on its shape: a
fail-closed seam in `providers/`, a per-family group in `apps/spatial_server/skill_groups.py`, and a
`core/computer/` Protocol implemented rather than a parallel one invented.

The review's line was **"unblocks the browser broker"**. It does. `core/computer/browser.py` has
existed since Stage 10 with no implementation behind it, so `BrowserBroker` was never constructed on
any desk and all four `browser.*` skills were refused by name. They are still refused on every desk
in this repository — but now by a configuration nobody has set, not by an absent adapter.

## 1. What was built

| File | What it holds |
|---|---|
| `providers/browser/__init__.py` | docstring only, and the sentence the package is organised around: **the desk attaches; it never launches** |
| `providers/browser/base.py` | `BrowserUnavailable(OSError)` carrying a `TreeUnknown`, `build_browser(port=…, timeout_s=…)`, and `DEBUG_HOST` — loopback, and deliberately not a setting |
| `providers/browser/cdp.py` | the four scripts, the three pure mappings (`tab_infos`, `element_nodes`, `click_point`), and `DevToolsBrowser` |
| `apps/spatial_server/browser_runtime.py` | `BrowserGroup`, `browser_group(context)` |
| `tests/test_stage10_browser_host.py` | 27 tests, none of which needs a browser |
| `apps/spatial-web/tests/browser-walk.spec.ts` | 7 tests, all of which need one — see §5 |

Amended: `core/computer/browser.py` (`_origin_of` → public `origin_of`; `BrowserBroker` moved from
`PolicyEngine` to `BrokerPolicy`, making it that Protocol's third caller and the second confirmation
of Plan 05's extraction), `apps/spatial_server/skill_groups.py` (six families now), `core/config.py`
(three `computer_browser_*` settings), `pyproject.toml` (the `browser` extra),
`core/editions/manifest.py` (comment only — `providers.browser` was already excluded, written ahead
of the code), `scripts/build_edition.py` and two tests (§6).

## 2. The identity problem, and how an element is named

CDP will hand out a `Runtime.RemoteObject` `objectId` per element, but resolving one costs a round
trip *per element* and it is scoped to a `Runtime` execution context that a navigation discards. An
index into the read is worse: a page that added a row between the read and the click silently
retargets the action.

So an element handle is a **content fingerprint** — a 16-character hash of what the page said about
that element: its role, its accessible name, and its rectangle. `_HELPERS` is one string constant
holding both the hash and the DOM walk, and *the same constant* is sent on the read and on the
action, so the two agree by construction rather than by two implementations matching.

The consequence is the behaviour worth having: a page that changed no longer matches, and refuses.
Zero matches and two matches are **different refusals** (`NO_MATCH`, `AMBIGUOUS`), which is the rule
`QuartzWindowHost._element` already established for windows. Clicking the first of two "Delete"
buttons is exactly the failure this declines to risk.

## 3. What this adapter deliberately does not do

Five, each recorded in the module docstring:

* **It never reads a form field's value.** The walk takes a role, an accessible name, an enabled
  flag and a rectangle, and no `value` — so an `ElementNode` from this adapter always carries
  `value=None`. A field may hold somebody's password, and a desk that put one in an `ElementNode`
  would have put it wherever that node is published next. `fill` proves it worked by comparing a
  *length*, which is the rule `BrowserBroker.pending` already follows for the value going in.
* **It reports no screen-space geometry.** `bounds_px` is the page's own viewport rectangle in CSS
  pixels, because that is the only frame the protocol offers. Nothing says where the window is on
  the operator's display, so a screen coordinate would be a number nobody measured. The consequence
  is that a browser element never reaches `core.fusion.correlate.by_proximity` — the same refusal
  `QuartzWindowHost` makes about `WindowInfo.origin_px`, for the same reason.
* **It never acts on an element it cannot uniquely identify.** §2.
* **It never clicks a point something else is on top of.** The click body asks
  `document.elementFromPoint` whether the matched element is really what is at that point, so a
  modal or a cookie banner that arrived after the read makes the click refuse rather than land on
  the overlay.
* **No value is ever interpolated into a script.** The only string this module ever places in
  JavaScript is a fingerprint it computed itself, checked against `_FINGERPRINT` first — and
  `_match_js` raises `ValueError` on anything else, which is asserted rather than assumed. Text
  reaches the page through `Input.insertText`, as a protocol parameter.

One more, at the package level: there is no launcher. The adapter attaches to a browser a person
started with `--remote-debugging-port`, so `computer.launch_app` stays the only thing in this tree
that can start a process — said by absence, as in Plan 05.

## 4. Two decisions that could have gone the other way

**Raw CDP over `websockets`, not Playwright or Puppeteer.** A browser-automation framework ships and
launches browser binaries. Putting one behind a package with no gateway in front of it would have
put "start a browser" one import away from a desk, and the DevTools Protocol is JSON over a
WebSocket — a client is the whole requirement. The `browser` extra is one library. `websockets` also
appears in `dev` for the commissioning smoke suite; it is repeated rather than shared, because a
production feature must not rest on a development extra being installed.

**`Input.dispatchMouseEvent` at the element's own centre, not `el.click()`.** A synthesised DOM
click is not a user gesture, and a page is entitled to treat the two differently — which means a
desk that used `el.click()` would report success on pages that ignored it. The coordinate comes from
the element's own reported rectangle, so this is the *element* rung of the action ladder in
[`04-action-selection.md`](04-action-selection.md), not the coordinate rung: nothing here reads a
pixel to decide where the target is.

**The debugging host is not configurable.** A DevTools port carries no authentication whatsoever, so
a configurable host is a station that could be pointed at somebody else's browser session.
`DEBUG_HOST` is `127.0.0.1`, and `tests/test_stage10_browser_host.py` asserts that no
`computer_browser_*` setting is a host.

## 5. Where the JavaScript is tested, and why it had to be there

Every Python-side mutation probe was caught by `tests/test_stage10_browser_host.py`. The JavaScript
was a different matter: nothing in the Python suite can execute it, and `node --check` proves only
that it parses. So the walk, the fingerprint, the overlay check and the length body had **no
coverage at all** — the shape this repository has been bitten by twenty-three times.

`apps/spatial-web/tests/browser-walk.spec.ts` closes it, on the `keyboard.spec.ts` precedent: three
latency budgets are only measurable in a real browser, and so is a DOM walk. The scripts are not
reimplemented in TypeScript — the spec shells out to `python3 -c` and asks the production module to
compose them, `_match_js`'s wrapper included, so a change to the adapter changes what the spec
evaluates and a drifting copy cannot pass.

It paid for itself immediately. Two assertions written from Python-side reasoning were wrong, and
the browser said so:

* A `<button style="width:0;height:0">` is **not** zero-sized — its border still measures — so the
  fixture had to zero the padding and border to exercise the extent filter at all.
* A `<button>`'s `.value` is `""`, not `undefined`, so `_LENGTH_BODY` answers `0` for one and `-1`
  only for an element with no such property. The `-1` branch is reachable; a button is not how.
  Both are now asserted, and the second is the one `fill` refuses on.

All nine JavaScript mutations — the two filters removed, a constant fingerprint, the overlay check
bypassed, ambiguity resolved to `hits[0]`, the field not selected, `-1` softened to `0`, and
`value: item.element.value` added to the read's map — each failed the spec and only the spec.

**The artefact ships this spec and cannot run it.** `node_modules` is in `SKIP_NAMES`, so no built
edition can run any Playwright test; `shell.spec.ts` is already in that position for a package the
industrial edition excludes. Nothing new is broken here, and the pruning rule that governs Python
tests has no counterpart for `.ts` because there is no suite for it to make red.

## 6. What Plan 06 found in the build

Two existing tests failed for reasons that were not about the browser, and both were real.

**`scripts/build_edition.py::mentioned` was one word away from over-pruning.** Its fallback matches a
bare file name qualified by its package, and `providers.browser.base` gave it the tail `base.py` and
the package `browser`. "browser" is an English word this repository writes constantly — and
`browser_update` is one of the seven Stage 0 latency budget names. So the industrial build deleted
`tests/test_stage5_5_architecture.py`, `tests/test_stage5_7_architecture.py` and
`tests/test_stage9_router.py`: two of them suites the artefact is *required* to run, which is how
this surfaced. The docstring already recorded the same lesson about `models.py`. The fix is the
second half of it: the tail and the package must appear on the **same line**. Every case the loose
form was written for is a path written as one expression — `DO / "brokers" / "process.py"` included —
so a line is the right window, and "browser" in prose no longer qualifies a `base.py` twelve lines
away.

**`tests/test_stage10_pointer.py::test_a_handle_is_the_only_way_to_name_a_target` bit.** Making
`origin_of` public put a `url` parameter into a public signature in `core/computer/`, which §8.4
forbids. The parameter was not renamed to dodge the check: the test now carries a named exemption of
one, `("browser.py", "origin_of")`, with the reason — that function takes a URL in order to *refuse*
one, returns an origin, holds no broker and reaches nothing, and it is public precisely so a `Browser`
adapter decomposes a tab's URL the *same* way the allow-list is written, rather than listing an origin
the desk would have refused to open. The exemption asserts `exempted == 1` and re-checks what the
function does, so a second URL-taking function cannot arrive under its shelter.

## 7. `core/computer/selection.py`

Plan 04 deferred the question of a `selection.py` module to this plan, on the grounds that a second
action rung would make the ladder real. It is real now — window (Plan 05) and element (this plan) —
and the answer is still **no module**, for the reason the ladder specification gives: each rung is a
different *skill* with a different broker and a different handle kind, and a caller does not choose
between them at runtime. `computer.click` takes a coordinate and a screen version;
`browser.click` takes an element handle. A selector that picked one would have to hold both, which
is a third notion of authority over a host. The rung is chosen by which skill a principal is allowed
to name, and that is the gateway's answer already.

Recorded here rather than left open: this is a decision, not a deferral.

## 8. Gates

```
python3 -m pytest -q          2340 passed, 11 deselected
python3 -m ruff check .       All checks passed
python3 -m mypy .             clean over 650 source files
npm run build                 ok
npx playwright test           74 passed
```

The 400-line check prints nothing; `providers/browser/cdp.py` is outside that gate's scope and is
the longest new file at 405 lines.

## 9. What is still not reachable

No station in this repository has `computer_browser_debug_port` set, and none is commissioned
(blocker B3), so `browser.read` is the only one of the four a configured desk could reach today.
`browser.navigate` needs an origin somebody wrote into `computer_browser_origins`, which is empty by
default — a page can say "open this address to continue", and the only way that text could act is by
becoming an argument, so an origin handle is mintable only from this station's own configuration.
