# Plan 07 — Cast / shell extension

Written 2026-09-06, the eighth item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md),
directly after [`06-browser-adapter.md`](06-browser-adapter.md).

The review's line was **"their Plan 12, as an extension not a new surface"**. That is the whole of
this plan. `core/cast/` has put pixels on the desk since Stage 7 and Plan 05 gave the desk a real
`WindowHost`; what did not exist was the *join* — a pane that names the window a `computer.*` skill
can focus, close or click. So nothing here is a second way to show a window, and nothing here is a
new surface: it is one pure module, one capture source, and four reasons a window cannot be cast.

## 1. What reconnaissance found

Six things, each of which shaped the code:

1. **`core/cast/` only ever showed a whole display.** `providers/capture/window.py` was named for
   windows and grabbed a display rectangle; `cast_runtime._display_region` minted exactly one source
   per station, titled `f"Display {index}"` — the desk's own words behind a field that means the
   host's.
2. **The missing half was already built.** `core.computer.apps.WindowHost` names windows and takes a
   handle. But `WindowInfo.origin_px` is `None` from `providers/desktop/macos.py`, deliberately,
   because `WindowGeometry` (the accessibility tree) is that field's one writer — so *where* a window
   is comes from a second adapter under a second permission.
3. **`CaptureSource.title` was a plain `str`.** An application's own words, typed as though the desk
   had written them, which is the `TabInfo.title` bug `CLAUDE.md` records. Tightened to
   `UntrustedText | None` in this plan; `FakeCaptureSource` wraps a `str` and its docstring says it is
   the one place this package mints one.
4. **`PanelKind.cast` is already answered.** It sits in `core.shell.providers.PENDING_KINDS` with the
   reason: `core.cast` draws its own panes in its own `cast-` namespace on its own grab schedule, so a
   shell panel would be a *second owner of the same rectangle*. What is missing is a decision about
   which of the two holds a cast window — not a provider. §5.
5. **The manifest needed no new entry.** `INDUSTRIAL.forbidden_modules` excludes the packages
   `core.cast`, `providers.capture` and `core.computer` wholesale, so `core/cast/window.py` is outside
   the artefact by having been put in one of them, and a `core.cast → core.computer` import is
   coherent in every edition. `tests/test_stage6a_import_graph.py::PRUNED` does need the new test
   file, and has it.
6. **Two places would have built a `WindowHost`.** `desktop_runtime.window_group` called
   `build_window_host()` itself, and `ComputerRuntime` had no accessor at all. Left alone, this plan
   would have made a third caller: three adapters, three permission prompts, and three window lists
   of one machine somebody is using. §4.

## 2. What was built

| File | What it holds |
|---|---|
| `core/cast/window.py` | `WindowTarget`, `UncastableReason` (four values), `WindowLocator` and `WindowBackedSource` Protocols, pure `window_targets`, `HostLocator` |
| `apps/spatial_server/host_adapters.py` | `NO_TREE`, `NO_HOST`, `build_accessibility_tree()`, `build_host()` — each `(adapter \| None, reason \| None)`, neither raising into a loop |
| `tests/test_stage7_window_panes.py` | 19 tests, none of which needs `mss`, a permission or a display |

Amended: `providers/capture/window.py` (rewritten — `WindowRegionSource` beside
`WindowCaptureSource`, `display_regions()`, one shared `_grab_region`), `core/cast/source.py` (the
`UntrustedText` title, and the paragraph saying a source is a display *or* a window and this port
cannot tell), `apps/spatial_server/cast_runtime.py` (window sources, and four different reasons there
are none), `apps/spatial_server/computer_runtime.py` (two memoised accessors; display sources
preferred for the screen read), `apps/spatial_server/desktop_runtime.py` (asks the accessor),
`providers/capture/__init__.py`, and four existing test files whose pinned module lists or `title`
types moved.

## 3. Four reasons, and the two that refuse most of the time

`window_targets` returns what it dropped and why, because a desk with the extra installed, the
permission granted and no castable window has to be able to say which of the four it was; a silent
`()` reads as "this machine has no windows".

* **`no_origin`** — the platform would not say where the window is. The geometry is asked, by handle,
  before this is recorded, so the refusal is "nobody would say" rather than "nobody was asked". This
  is the state of every station in this repository. A rectangle guessed at `(0, 0)` is what
  `WindowInfo.origin_px` was written to refuse, and it is worse here than in Stage 11: a pane maps a
  *touch* back through that rectangle onto somebody's machine.
* **`ambiguous_display`** — more than one display. `origin_px` is documented as "its display's own
  pixels" and says nothing about which display; a capture backend wants the one space that spans them
  all. With one display the two coincide and the arithmetic is exact. With two there is no honest
  arithmetic, so every window is refused rather than a pane that is right on the primary screen and
  silently wrong on the second — and that is a station-configuration problem an operator can act on,
  which a wrong pane is not.
* **`offscreen`** — the window is not wholly inside its display. Refused, not clipped: half a window
  is not the window, and the pane's scale would be the whole window's while its pixels were part of
  one, so every touch inside it would land a proportion of the way off.
* **`no_display`** — no display rectangle was offered at all. Kept apart from `no_origin` for the
  reason `TreeUnknown` keeps its values apart: the desk knowing where to look and the host refusing to
  say are two different things to fix.

Nothing is cached. `HostLocator.locate` asks the host again on every call — that is what lets a source
notice its window moved, was resized or closed, and a locator remembering where a window used to be is
the still-picture-read-as-live failure `CastController._vanished` exists to prevent, one layer down.
`resolve()` is public so the targets and the counts come from **one** `WindowHost.windows()` call: two
looks at a machine somebody is using can disagree, and "3 castable, 2 offscreen" from two calls quotes
two moments as one.

**A window that moved keeps its pane; a resized one loses it.** The rectangle is re-read every grab,
so dragging a window changes nothing visible. A resize is different — `CastPane.source_size_px` is
frozen and the scale was computed from it — so the source returns `None`, the port's one way to say
gone, and the controller closes the pane and names the window. Reopening is one `cast.open_pane` away,
at the new size.

## 4. One adapter, one prompt

`ComputerRuntime` grew two accessors, `accessibility_tree()` and `window_host()`, which are **pure
memoisation and independent of `ensure`**. That matters for an ordering reason: `ComputerRuntime.ensure`
reaches `_capture_source(context)`, which reaches `context.cast.ensure(context)`, which now wants a
tree and a host. Accessors that ran only inside `ensure` would have made the seam recursive, or made
which half worked depend on which loop woke first. `desktop_runtime.window_group` was moved onto the
same accessor, so the window a skill can focus is the same window, by the same handle, that a pane can
show.

`_capture_source` now **prefers a display source** over a window source, with the reason stated at the
call: `ScreenModel` reads that source as *the screen*, so a window source would make `screen_version`
move only when one application's pixels moved, and `computer.*`'s freshness gate would then pass on a
screen the desk had not looked at. A station whose only sources are windows still falls back to one,
because reading something is better than `ScreenUnknown.no_source`.

`cast_runtime` records four distinct reasons there are no window sources: computer use is off; the
host adapter is absent (the sentence the adapter itself gave); the host would not list its windows;
or every window was dropped, with the counts.

## 5. Two decisions recorded rather than left open

**Touch-through is not built.** A finger landing on a cast pane does not become a click on the host,
and this is a decision with three reasons, any one of which is sufficient. A touch is not a request
from a principal holding a token, so there is nothing for `PolicyEngine` to evaluate and nothing to
write an audit line about. The pane's mapping yields a *source* pixel, while `GatedPointer` needs a
device coordinate through a `PointerMapping` — whose basis is `unknown` on every desk here, so
`mapping_permits` refuses anyway. And every station is `not_commissioned` (blocker B3). Building it
would mean either bypassing the gateway or minting a principal from a fingertip; the first is the one
hole this repository closed by deleting `SpatialToolRegistry.project()`, and the second is worse.

**`PanelKind.cast` stays pending.** Reconnaissance finding 4 is the answer: the question is which of
two owners holds a cast window, not which provider draws it, and `core/cast/controller.py`'s docstring
already records that the controller does. A `ShellPanelProvider` for the kind would be a second owner
of one rectangle on the same desk. So the shell half of "cast/shell extension" is a recorded decision,
and the cast half is the code above — which is what "an extension, not a new surface" asked for.

## 6. What the tests bite on

Ten numbered properties, each bounded from both sides so a build with the join deleted fails rather
than reading as coverage. Six mutations were run and each failed only the test that names it:

| Mutation | Caught by |
|---|---|
| a missing origin defaults to `(0, 0)` | `…no_origin_and_the_geometry_is_asked`, `…no_geometry_at_all…`, `…reads_the_host_once_per_resolve…` |
| `len(displays) > 1` let through | `…two_displays_refuse_every_window_and_one_display_refuses_none` |
| an offscreen window clipped instead of refused | `…partly_off_its_display_is_refused_rather_than_clipped` |
| `locate` caches the first look | `…a_resized_window_loses_its_pane…`, `…a_closed_window_loses_its_pane` |
| `WindowRegionSource` drops its `size_px` check | `…says_gone_before_it_ever_touches_the_backend` |
| a display source invents a title from its id | `…reports_no_title_and_refuses_an_impossible_region` |

Two of those probe the **production** class rather than a stand-in. `mss` is not installed on this
machine, so `WindowRegionSource`'s vanish paths return `None` before they reach the backend — which
is what makes those assertions about the vanish rules rather than about a mocked capture. The paired
positive is `pytest.raises(CaptureUnavailable)` naming `CAST_EXTRA`, proving the source could
otherwise have got as far as the backend it never reached.

`RegionRecorder` stands in where a real frame is needed, and its frame encodes the left edge of the
region it was asked for, so "the pixels followed the window" is a measurement. `2 <= host.reads <= 4`
is how "nothing is cached" is bounded from both sides.

## 7. Gates

```
python3 -m pytest -q          2359 passed, 11 deselected
python3 -m ruff check .       All checks passed
python3 -m mypy .             clean over 653 source files
npm run build                 ok
npx playwright test           74 passed
scripts/build_edition.py      --edition industrial, exit 0
```

The four audit greps print nothing. The 400-line check prints nothing: `computer_runtime.py` reached
425 lines and `host_adapters.py` was extracted, which is a real responsibility — building this
platform's host adapters, once — rather than a file split to satisfy a number.

## 8. What is still not reachable

Every station in this repository has no accessibility permission granted, so `window_origin_px`
answers `None` and **every** window is `no_origin`. A desk that granted it, with one display, casts
windows today. Nothing about the join needs commissioning (B3) — that blocks driving a host, not
showing one — but nothing about it makes a pane actionable either: focusing or closing the window a
pane shows is `computer.focus_window` / `computer.close_window` through the gateway, on the handle the
pane now carries, and that was already true before this plan. What the join buys is that the handle in
the pane and the handle in the skill are the same string, from one adapter, at one moment.
