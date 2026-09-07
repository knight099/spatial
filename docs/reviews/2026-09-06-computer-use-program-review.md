# Review: the proposed 16-plan computer-use implementation program

Written 2026-09-06, against the tree at that date. The subject is an externally proposed
"coding-agent master plan" for computer use — Phase 0 reconnaissance, sixteen numbered
implementation plans, then a staged build order.

**Verdict: the program is structurally sound as a method, and roughly 60% obsolete as a plan.**
Stages 10, 11 and 13 already built most of Plans 01–03, 08, 11, 13 and 14. Following the plan as
written would produce exactly the rival abstractions `CLAUDE.md` forbids.

## What already exists (do not re-plan)

| Proposed plan | Already in tree |
|---|---|
| 01 Computer observation | `core/computer/observation.py` — `ScreenVersioner` (a **content hash → version int**, not an id), `ObservationSource`, `observation_fresh`, `StaleObservation` with `never_observed` ≠ `superseded`; plus `models.ScreenSnapshot`, `Basis`, `ScreenUnknown` |
| 02 Display/capture | `core/cast/source.py` `CaptureSource` + `providers/capture/window.py` (mss, `cast` extra), `core/computer/displays.py`, `core/fusion/display.py` (`DisplayPose`, `PoseBasis`) |
| 03 Computer state | `core/computer/screen.py`, `tree.py` (`AccessibilityTree`, depth 12 / 500 nodes, macOS + AT-SPI adapters), `apps.py` (`WindowHost` Protocol) |
| 04 Capability registry | `core/do/tokens.Capability` + `SkillRegistry` — deliberately coarse |
| 08 Pointer control | `core/computer/pointer.py`, `mapping.py`, `apps/spatial_server/pointer_runtime.py`, `PHASE_ONE_SKILLS` = move/click/drag/revoke |
| 11 Agent loop | `core/agent/loop.py` observe→plan→act→observe, `core/agent/postconditions.py` |
| 12 Projector surface | `core/cast/` (panes, `cast.panes`) + `core/shell/` |
| 13 Action lane | `core/computer/serialize.ActionLock`, `core/computer/revoke.EmergencyStop` |
| 14 / 15 Failure + audit | `core/computer/outcome.py`, `core/do/audit.py`, `core/telemetry/pilot.py` |

The program's own "extremely important" first negative test also already exists:
`tests/test_stage13_gateway_path.py::test_a_click_quoting_a_superseded_observation_never_reaches_the_sink`.

## Genuinely absent

1. **MCP — entirely.** Zero references in `core/`, `apps/`, `providers/` (the only hits in the
   repository are Playwright's `node_modules`). This is the one plan that is wholly new work.
2. **A `WindowHost` adapter and a `Browser` adapter.** Both Protocols exist; no implementation, so
   those brokers are never registered on any desk.
3. **Headless / virtual-display capture.** `CaptureSource` is per-*window*; `ConfiguredDisplays`
   takes two measured ints or nothing.
4. **A generic `ObservationProvider` / `ActionProvider` lifecycle** (proposed Plan 05).
   `ResourceBroker` is the nearest thing and has no `health` / `discover` / `shutdown`.

## Six places the plan would break an invariant

1. **Plan 04 breaks the edition and licence boundary.** `mcp.<provider>.<operation>` as a capability
   cannot work: `core.editions.licence.CAPABILITY_MODULES` maps each `Capability` to a module so a
   build can *exclude* it, and `SAFE_MODE_SKILLS` refuses by **name**. A dynamically minted
   capability is unlicensable, unexcludable, and unrefusable in safe mode. MCP operations must be
   **skills** under an existing coarse capability, allow-listed by name.

2. **Plan 11's `WORKED / FAILED / UNCERTAIN / REFUSED` collapses three deliberately separate
   vocabularies.** `ActionOutcome` is `worked` / `failed` / `unobserved`; a refusal is a
   `SkillResult` from the gateway and never reaches the broker; and `PASS` / `FAIL` / `UNCERTAIN`
   belongs to `core/verify`, where `tests/test_stage11_architecture.py` asserts the **transitive
   import closure** of every `Verdict`-constructing module contains nothing from `core.computer` or
   `core.fusion`. A unified enum spanning both fails that gate. And `unobserved` → `UNCERTAIN` loses
   "we could not see", which is the reason the third value exists.

3. **Plan 07's ladder puts MCP above accessibility.** For *observation* that inverts trust: an
   accessibility tree is the application's own statement (`Basis.tree`); an MCP server is a third
   party whose output is `UntrustedText`. The ladder must carry a **basis downgrade** a caller can
   refuse on, rather than being a silent preference. MCP above pixels for *action* is fine.

4. **Plan 13 would reintroduce the `arm()` Stage 13 refuses.** `EmergencyStop` has `engage` and no
   way back except a restart, deliberately — a restart is an act a person performs and a reset is one
   a model can request. An action lane owning "cancellation / revoke / resume" reopens that.

5. **Plan 09 must explicitly amend a gate test.** `computer.launch_app` is the *only* skill declaring
   `Capability.process_launch`, and `tests/test_stage4_architecture.py` pins that. A second one
   requires amending it and saying why.

6. **Plan 10 re-solves solved problems.** Stage 7's `core/input/host.py` plus `computer.chord`
   already cover typing, chords, redaction (the audit line holds a key *count*, never names) and
   out-of-band values (`BrowserBroker.offer` is the precedent).

## The omission that matters most

**Nothing in the program acknowledges that none of this can be commissioned on this machine.** The
`computer` extra is uninstalled, no display is configured, and neither `coordinate_mapping_verified`
nor `revocation_verified` can be recorded without a bench — so every desk here is
`not_commissioned`, `pointer_group` returns `None`, and every `computer.*` skill is refused by name.
The program's Phase 3 end-to-end milestone **cannot run**, and its Phase 5 rule "never require a
physical monitor" collides directly with this: `coordinate_mapping_verified` is only recordable from
`MappingBasis.identity_verified`, which nothing on a headless box can currently earn.

This repository already carries a long list of open items whose sole blocker is hardware. A
sixteen-plan program on top compounds that rather than resolving it.

## What to run instead

```text
00  Reconnaissance          → keep, scoped to "what Stages 10/13 already own",
                              and reconcile the guidance docs against the tree
01  Commissioning-for-real  → NEW, and first. Install the `computer` extra,
                              configure a display, record the seven checks,
                              answer: how does a virtual display earn
                              identity_verified? Until this lands, everything
                              below is simulator-only.
02  Provider lifecycle      → the one real abstraction gap (their Plan 05)
03  MCP integration         → the only wholly new subsystem (their Plan 06);
                              needs a current-version research step first
04  Action selection        → their Plan 07, rewritten as a basis ladder
05  WindowHost adapter      → their Plan 09, per-OS, amending the gate test
06  Browser adapter         → unblocks the browser broker
07  Cast/shell extension    → their Plan 12, as an extension not a new surface
08  Adversarial tests       → their Plan 16, minus the ~6 already covered
```

Their Plans 01, 02 (partial), 03, 04, 08, 10, 11, 13, 14 and 15 should become short reconciliation
notes pointing at the existing modules, not fresh designs.

Two structural fixes to the method itself: number documents to match the convention the stage plans
already use, and add to the operating rules "every new module is added to
`INDUSTRIAL.forbidden_modules` and `python3 scripts/build_edition.py` still passes" plus "files in
`apps/` stay under 400 lines" — both are enforced gates the program never mentions.

## Still undecided

How an MCP operation is capability-bounded. Everything else above has a settled answer in the tree;
this one does not.
