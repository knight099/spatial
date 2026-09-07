# Plan 05 — WindowHost adapter

Written 2026-09-06, the sixth item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md).
Plan 01 (commissioning-for-real) stays hardware-blocked; this one needs no hardware to *build* and
no commissioning to be *reached*, which turned out to be the design question at its centre.

The review's line was: **"their Plan 09, per-OS, amending the gate test"**. One of those three
clauses was wrong, and it is the third.

## 1. The gate test needs no amendment, and here is why

`tests/test_stage4_architecture.py::test_the_stage_3_process_gate_is_still_held` was the concern:
`Capability.process_launch` is declared by exactly one skill in this repository, and the fear was
that a window adapter would be the second. It is not, for a reason that is structural rather than
careful:

* That test's docstring already records the Stage 10 amendment, and it delegates the *count* to
  `tests/test_stage10_apps.py::test_the_process_gate_is_opened_by_exactly_one_named_skill`.
* An adapter declares no capability at all. `computer.launch_app` was declared in Stage 10, when
  `core/computer/apps.py` was written. This plan added a platform implementation of a Protocol; it
  added no `SkillSpec`.

So the finding to record is that the review over-scoped this item. What *did* need care is the
opposite of an amendment: making sure the adapter does not quietly bring the launcher along with
it. See §4.

## 2. What was built

| File | What it holds |
|---|---|
| `providers/desktop/__init__.py` | docstring only, and the reason the package is not called `providers.windows` |
| `providers/desktop/base.py` | `WindowHostUnavailable(OSError)` carrying a `TreeUnknown`, and `build_window_host()` — the fail-closed seam |
| `providers/desktop/macos.py` | `WindowCensus`, `platform_window_id`, the pure `window_infos`, and `QuartzWindowHost` |
| `core/computer/policy.py` | `BrokerPolicy` — the Protocol that was `PointerPolicy`, now that it has two callers |
| `apps/spatial_server/desktop_runtime.py` | `WindowGroup`, `window_group(context)` |
| `apps/spatial_server/skill_groups.py` | the one list of optional families `build_gateway` takes |
| `tests/test_stage10_window_host.py` | 18 tests, none of which needs `pyobjc` |

Amended: `core/computer/apps.py` (specs built once, `register_windows` beside `register`),
`core/computer/pointer.py` (`PointerPolicy` is now an alias), `core/editions/manifest.py`
(`providers.desktop` excluded), `tests/test_stage6a_import_graph.py` (`PRUNED`),
`tests/test_stage9_architecture.py` (19 → 20 excluded modules),
`apps/spatial_server/do_runtime.py` (five imports became one; 398 → 393 lines).

## 3. Three things the adapter deliberately does not do

**It does not fill `WindowInfo.origin_px`, although `kCGWindowBounds` carries an origin.** That
field's docstring says every value in it is `Basis.tree` by construction, because a
`WindowGeometry` — the accessibility tree — is its only writer. Stage 11's
`core.fusion.correlate.by_proximity` turns it into a spatial claim at the **0.6** confidence band. A
window-server rectangle is not the application's own statement about itself, so putting one there
would move a claim up a trust band silently, and `BASIS_CEILING`'s whole point is that the ranking
is a property of *why* the desk believes something.

**It does not report an empty desktop when it was refused.** Without the Screen Recording grant,
macOS still lists every window and omits every name. A station that can see candidates and name
none of them raises `WindowHostUnavailable(permission_not_granted)`; `()` would tell an operator
their desktop was bare. This is the `Occupancy.unknown` rule and the `ScreenUnknown` rule applied
to a window list, and it is what `WindowCensus` exists to make falsifiable: `candidates`, `named`,
`withheld` and `over_limit`, so the interesting number is the one that does not appear in the
result. A desktop with genuinely no normal windows is **not** a refusal.

**It does not act on a window it cannot uniquely identify.** No documented API relates a CG window
number to an AX window element, so the join is the window's own title, and both zero matches and
two matches answer `None` → `False` → `NOTHING_HAPPENED`. Closing the wrong document because two
windows share a name is the failure this refuses to risk. `close` additionally re-enumerates and
answers whether the window really went, so an unsaved-changes sheet is `False`: pressing the button
happened, closing did not.

Everything that decides anything lives in the pure `window_infos`, on the
`providers.vision.hands_tasks.hand_states_from_result` precedent. `_entries`, `_element`, `_raise`
and `_press_close` are `# pragma: no cover` for the reason `MacOSAccessibilityTree._read` is: there
is no way to exercise them without a real desktop and a granted permission, and blocker B3 says so
rather than a stand-in asserting that windows come back.

**Why the exception is an `OSError`.** `core.do.gateway._HANDLER_FAILURES` is
`(LookupError, ValueError, OSError, PermissionError)`, so an `OSError` from inside a handler becomes
an audited refusal and anything else takes the process down. Both grants this adapter needs can be
withdrawn in System Settings *while a desk is running*, and the first thing to notice is a
`computer.list_windows` call already in flight. A `RuntimeError` there would crash, the way
`RecordSealed` does.

**Why the reason is a `TreeUnknown`.** The three ways a window host comes up short are the three
ways an accessibility tree does, and that enum already names all three. `TreeUnavailable` itself is
*not* reused: that exception belongs to the tree port.

## 4. Three skills, not four — and the seam that is actually reachable

`register_windows` registers `computer.list_windows`, `computer.focus_window` and
`computer.close_window`. `computer.launch_app` is excluded by **not being registered**, exactly as
`computer.key_combination` is excluded from `PHASE_ONE_SKILLS`. It stays defined and tested.
`processes=None` is the second half: even registered, the broker it reached could launch nothing.

The harder question was commissioning. Gating the whole group on
`CommissioningState.commissioned` is what `pointer_group` does — and it was rejected here, because
**no station in this repository can be commissioned** (B3: nothing headless earns
`MappingBasis.identity_verified`). A group gated that way would always be `None`, and the adapter
behind it would be a complete, tested package no running desk could reach. That is the `core/sdk/`
mistake, and Plan 00's eighth drift item is a note not to repeat it.

So the commissioning record goes to the **broker**, where `AppBroker.reauthorise` refuses `focus`
and `close` by *skill name*, and `computer.list_windows` — `info` / `screen_read`, asked by no
`reauthorise` — is offered. That is the asymmetry `providers/accessibility/base.py` already states
and Plan 04 restated: **reading degrades and driving does not.** A desk with the `computer` extra
installed and `computer_use_enabled` on can list windows today; it cannot touch one until a person
commissions the station.

`window_group` still returns `None` on every desk in this repository, and for the honest reason:
`pyobjc-framework-Quartz` is not installed, so `build_window_host()` raises `no_adapter`. The suite
exercises that branch rather than describing it.

## 5. Why `PointerPolicy` became `BrokerPolicy`

`AppBroker.__init__` took a concrete `PolicyEngine`, and it cannot: every group is evaluated as an
*argument* to `build_gateway`, so `context.do.gateway` is still `None` when a broker is built, and a
second `PolicyEngine` would authorise against a different capability set and never validate a
confirmation the gateway minted. `pointer_runtime.LazyGatewayPolicy` is the answer that already
exists, and `PointerPolicy` was the type-only narrowing that let it in.

Three brokers ask a policy for the same two things in the same two lines — pointer, apps, and
browser next. `CLAUDE.md`'s rule is "a new abstraction only when two real callers need it; write the
second caller first, then extract", and the second caller is now written. `core/computer/policy.py`
holds `BrokerPolicy`; `PointerPolicy` remains as an alias, because a pointer's policy is what that
file talks about.

## 6. What is still not reachable

`computer.launch_app` (deliberately unregistered), the `browser.*` family (Plan 06 — `Browser` has
no adapter), `mcp.call` (Plan 03 is a design), and every driving verb on an uncommissioned station
(B3). Against Plan 04's ladder, this plan turned the **window** rung from "no adapter" into "read
today, drive when commissioned" — the first rung above `coordinate` with an implementation, which is
also the trigger Plan 04 named for `core/computer/selection.py`. That module is Plan 06's decision:
one reachable rung above coordinate is not yet a *selection*, and the second one is a browser away.

## 7. Gates

```
python3 -m pytest -q            2313 passed, 11 deselected
python3 -m ruff check .         clean
python3 -m mypy .               clean over 645 source files
apps/spatial-web                unchanged by this plan
```

Every new test was mutation-probed: nine deliberate breaks (the refusal removed, the origin filled,
`focused` pinned false, non-window layers counted as candidates, the over-limit count dropped, all
four skills registered, the commissioning record dropped, the setting ignored, and the group not
handed to `skill_groups`) each reproduced a failure, and each was undone by copying the file back.
