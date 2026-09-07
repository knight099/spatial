# Plan 00 — Reconnaissance

Written 2026-09-06 against the tree at that date, as the first item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md).

Scope, per that review: **what Stages 10 and 13 already own**, and **reconcile the guidance docs
against the tree**. Nothing here designs anything. Every number below was measured, not recalled.

## 1. What exists

`core/computer/` — 3,345 lines across 13 modules, and the one package the whole program is about:

| Module | Lines | Owns |
|---|---|---|
| `pointer.py` | 894 | `PointerSink`, `GatedPointer`, `PointerBroker`, `TargetHost`, `path_within`, the five skill specs, `PHASE_ONE_SKILLS` |
| `browser.py` | 532 | the `Browser` Protocol, `BrowserBroker`, four `browser.*` skills |
| `apps.py` | 423 | the `WindowHost` Protocol, four `computer.*` window skills |
| `tree.py` | 308 | `AccessibilityTree`, `bound_tree` (depth 12 / 500 nodes), `read_window_text`, `TreeUnknown` |
| `outcome.py` | 235 | `ActionOutcome`, `UnobservedReason`, `Postcondition`, `ActionResult`, `OutcomeSink` |
| `models.py` | 222 | `Basis`, `ScreenSnapshot`, `ScreenUnknown`, `WindowInfo`, `WindowGeometry`, `screen_text` |
| `screen.py` | 199 | `ScreenModel` over `core.cast.source.CaptureSource` |
| `commissioning.py` | 95 | the seven `CommissioningCheck`s, two `CommissioningState`s, `CommissioningRecord.permits`, `ALWAYS_PERMITTED` |
| `observation.py` | 94 | `ScreenVersioner`, `ObservationSource`, `observation_fresh`, `StaleObservation` |
| `mapping.py` | 93 | `PointerMapping`, `MappingBasis`, `mapping_permits`, `device_path` |
| `displays.py` | 81 | `DisplaySource`, `ConfiguredDisplays`, `DisplayTargetHost` |
| `revoke.py` | 78 | `EmergencyStop`, `StopSource`, `REVOKED_MESSAGE` |
| `serialize.py` | 63 | `ActionLock` |

Adjacent subsystems the program will touch, with their sizes, because three of them are larger than
`core/computer/` was expected to be:

| Package | Lines | Importers outside itself |
|---|---|---|
| `core/shell/` — panels, layout, named setups, 11 `shell.*` skills | 2,953 | 19 |
| `core/sdk/` — third-party app bundles, manifest, signing, supervision | 1,782 | 6 |
| `core/input/` — projected keyboard, layout, correction, `HostInputSink` | 1,472 | 11 |
| `core/cast/` — cast panes, `CaptureSource`, 4 `cast.*` skills | 1,181 | 12 |
| `core/calibration/` — ChArUco, planar, persistence, versioning | 737 | 62 |

Server seams: `computer_runtime.py` (354 lines) holds `commissioning`, `display_host`, `mapping`,
`lock`, `stop` and the screen model; `pointer_runtime.py` (172) is the **single** `PointerBroker`
composition site.

Adapters that exist: `providers/pointer/macos.py` (Quartz), `providers/accessibility/{macos,atspi}.py`,
`providers/capture/window.py` (mss), `providers/apps/subprocess.py`.

## 2. The skill inventory, and why each is or is not registered

| Family | Skills | State |
|---|---|---|
| pointer | `computer.move`, `computer.click`, `computer.drag`, `computer.revoke` | **registered** when `pointer_group` returns a group |
| keyboard-on-host | `computer.key_combination` (audited as `computer.chord`) | defined, **not** in `PHASE_ONE_SKILLS` |
| windows | `computer.list_windows`, `computer.focus_window`, `computer.close_window`, `computer.launch_app` | no `WindowHost` adapter → broker never built |
| browser | `browser.read`, `browser.navigate`, `browser.fill`, `browser.click` | no `Browser` adapter → broker never built |
| projected input | `input.type`, `input.click`, `input.revoke` | no `HostInputSink` adapter |
| shell | 11 `shell.*` | registered only when `shell_group` is not `None` |
| cast | 4 `cast.*` | registered only when `cast_group` is not `None` |
| fusion | `fusion.list_links`, `fusion.confirm_link` | registered only when `fusion_group` is not `None` |

`do_runtime.build_gateway` takes exactly four optional groups — `shell`, `cast`, `fusion`, `pointer` —
and a `None` group registers nothing, so every skill in that family is refused **by name**. That is
the extension point the program's later plans must use; there is no other.

## 3. The gate map

What already pins the behaviour a new plan could break:

| Gate | Pins |
|---|---|
| `tests/test_stage13_broker_defaults.py` | the broker keyword set, `len(keywords) == 7`, `len(call.args) == 3`, no `**kwargs`, no literal `None`, and the doc-content check over `CLAUDE.md` / `docs/STATUS.md` / `pointer_runtime.py` |
| `tests/test_stage13_gateway_path.py` | gate order, and that a click quoting a superseded observation never reaches the sink |
| `tests/test_stage13_architecture.py` | eight `ast` properties, incl. exactly two files invoking a sink method, and the artefact containing neither `core/computer` nor `providers/pointer` |
| `tests/test_stage10_architecture.py` | eight more, incl. no synthesised-input skill below `consequential` |
| `tests/test_stage11_architecture.py` | the transitive import closure of every `Verdict`-constructing module excludes `core.computer` and `core.fusion` |
| `tests/test_stage4_architecture.py` | `computer.launch_app` is the only skill declaring `Capability.process_launch` |
| `tests/test_stage13_adapter.py` | that `register_pointer` registers exactly four |
| `core/editions/manifest.py` + `scripts/build_edition.py` | `core.computer`, `core.fusion`, `core.shell`, `core.cast`, `core.sdk`, `core.input.host`, `providers.{pointer,capture,accessibility,apps,browser}`, `providers.ocr.typed` are absent from the industrial artefact |

`providers.browser` is **already** in `forbidden_modules` although the module does not exist — the
boundary for the program's browser-adapter plan is in place before the adapter is.

## 4. Where this machine actually stands

Measured, not assumed:

```text
mss             ABSENT        computer_use_enabled       False
Quartz          ABSENT        computer_pointer_enabled   False
pyatspi         ABSENT        computer_display_width_px  None
build_pointer() PointerUnavailable: "pyobjc-framework-Quartz is not
                installed. Install the `computer` extra."
```

So on this machine `pointer_group` returns `None` at its **second** gate, every `computer.*` skill is
refused by name, and no end-to-end milestone in the original program can run. This is the review's
"omission that matters most", now verified rather than inferred.

## 5. Doc-and-code drift found

Six items. Each is a statement in a document or a comment that the tree contradicts.

1. **The pointer broker takes seven keywords, not six.** `outcomes=` was added and
   `tests/test_stage13_broker_defaults.py` pins `len(keywords) == 7`, while `CLAUDE.md` (twice),
   `docs/STATUS.md` §6 and `pointer_runtime.py`'s own comment all say six. `outcomes=` behaves like
   four of the others — an `if … is not None:` guard — so omitting it silently means the desk drives
   and records no `ActionResult`, which belongs in the same paragraph as the rest.
2. **`computer.press` is not a skill.** The fifth defined-but-unregistered pointer skill is
   `computer.key_combination`. The non-existent name appears in `CLAUDE.md`, `docs/commissioning.md`,
   `core/computer/pointer.py`'s own docstring, and **two tests**.
3. **One of those tests cannot fail.** `tests/test_stage13_adapter.py::test_no_keyboard_application_or_browser_skill_is_registered`
   asserts `"computer.press"`, `"computer.focus_app"` and `"computer.close_app"` are unregistered.
   No skill has any of those three names, so those three assertions hold however the code changes —
   the real names are `computer.key_combination`, `computer.focus_window`, `computer.close_window`.
   The keyboard case is the one that matters: it is the skill defined in the same module and excluded
   only by `PHASE_ONE_SKILLS`.
4. **Five live subsystems have no row in `CLAUDE.md`'s reuse map**: `core/shell/` (2,953 lines, 0
   mentions), `core/sdk/` (1,782, 0), `core/calibration/` (737, 0 — and 62 importers, the most-used
   package in the tree with no map entry), `core/input/` (1,472, 1) and `core/cast/` (1,181, 1
   incidental). "Search for it first" cannot work for a package the map does not name, and shell,
   cast and input are exactly what this program's later plans extend.
5. **Two manifest comments describe packages as empty that are not.** `core.computer` is annotated
   "Named here while the package is still empty" (3,345 lines) and `core.proactive` "while the
   package holds only a docstring" (1,418 lines). The exclusions are right; the justifications read
   as forward-looking when they are now retrospective.
6. **`docs/api.md` has no `core/shell` or `core/cast` reference at all**, and `CLAUDE.md` has one
   incidental `core.cast.source` mention — consistent with item 4 rather than a separate problem.
7. **`computer_runtime.py`'s docstring says the repository has none of the three adapters.** Stage 13
   added `providers/pointer/macos.py` behind `build_pointer`, so it now has one of the three. The
   sentence is Stage-10-era and reads as a stronger absence than the tree has.
8. **`core/sdk/` and `core.input.host` have no server seam.** There is no `sdk_runtime.py` and no
   `keyboard_runtime.py`, nothing under `apps/` imports either, and neither appears in
   `build_gateway`'s four-group tuple. 1,782 + 436 lines of complete, tested boundary that no
   running desk can reach. Recorded rather than fixed: wiring either is a plan, not a correction.

Items 1–3, 5 and 7 are corrected in the same change as this document; item 4 is a `CLAUDE.md`
structural addition (a new section for shell, cast, input and sdk, plus two `core/calibration/` rows),
also made; items 6 and 8 need nothing beyond that section, which now states 8 as the honest state.

## 6. What the reconnaissance answers for the later plans

- **"Is there an observation abstraction?"** Yes, and it is a *version*, not an id:
  `ScreenVersioner` hashes content and `observation_fresh` compares. A plan proposing an observation
  id is proposing a second answer.
- **"Where does a new host capability attach?"** A `SkillSpec` in `core/computer/`, a broker in the
  four-group tuple in `do_runtime.build_gateway`, an entry in `forbidden_modules`, and an adapter
  under `providers/`. Four places, all existing.
- **"What can a new module not import?"** Anything that would put `core.computer` or `core.fusion`
  into the transitive closure of a `Verdict`-constructing module. That is the hardest constraint in
  the program and it is enforced by closure, not by direct import.
- **"Is `providers/apps/` the `WindowHost` adapter?"** No — it implements `core.sdk.host.AppProcess`,
  which supervises a third-party child process. Nothing implements `WindowHost` or `Browser`.

## 7. What Plan 00 does not answer

The one question the review left open and this reconnaissance did not close: **how an MCP operation is
capability-bounded.** `mcp.<provider>.<operation>` cannot be a `Capability` —
`core.editions.licence.CAPABILITY_MODULES` maps each one to a module so a build can exclude it, and
`SAFE_MODE_SKILLS` refuses by name — so an MCP operation has to be a named skill under an existing
coarse capability. Which capability, and whether the allow-list is per-server or per-operation, is
Plan 03's first decision and not this document's.

Also unanswered, and blocking Plan 01: **how a virtual display earns `coordinate_mapping_verified`.**
It is recordable only from `MappingBasis.identity_verified`, and nothing headless can currently earn
that.
