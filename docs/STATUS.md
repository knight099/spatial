# STATUS — what is built, what is open, what is blocked

Written 2026-09-06. This file replaces the twenty per-stage carry-forward documents and the
twenty-one stage plans that used to live under `docs/superpowers/`. Those originals are archived at
`docs/archive/superpowers-2026-09-06.tar.gz` — **this tree has no git**, so the tarball is the only
copy. Read them when you need a stage's reasoning or its revision blocks; read this file to know
where the platform stands.

**One sentence: every stage through 13 is built, and almost nothing has met hardware.** The shape of
every open item in this repository is *this has only ever run in simulation*.

---

## 1. The five root blockers

Almost every open item reduces to one of these. Fixing them closes items across a dozen stages;
nothing below them is worth doing first.

### B1 — No calibration has a measured accuracy, and no verifier has judged a real camera frame

The largest open item in the repository (Stage 5.7 Task 2). `CalibrationAccuracy.is_sufficient_for`
is consulted by every Stage 5.5 verifier, so every tolerance decision in the tree currently consults
a *simulated* p95. **It needs a bench and nothing else.**

Deliverables when it runs: blob decode rate, inlier count, held-out reprojection p50/p95 in
millimetres, wall-clock to converge, the spread over three runs, and one presence verdict with its
evidence hash and its measured reliable fraction.

Waiting on it: Stage 5 (marker localisation has never run), Stage 5.5 (no verifier has judged a real
frame), Stage 5.8 (no vision model has been pointed at a real desk, so nobody knows whether any model
is accurate enough in desk millimetres to act on), Stage 5.9 items 4–6 (nobody knows whether a hand
is even large enough in frame — roughly 60–90 px of apparent hand is the threshold), Stage 5.95,
6A and 7.

### B2 — The gateway is a `503`: no principal and no token secret exist

`DoGateway` answers `503` until `SPATIAL_DO_TOKEN_SECRET` is set **and** a credentials file exists.
There is no default secret and no seeded account, deliberately. Consequently **no skill in this
repository has ever executed through the gateway**: `guidance.load`, all eight `verify.*`, all eight
`shell.*`, both `fusion.*`, every `computer.*`, every `sop.*`.

Second-order effects: `BrokeredRecords` needs a `FileBroker`, so a sealed production record and its
evidence survive only until restart; a durable `ContentStore` needs the same, so a reference
photograph lives only as long as the process; no `Offer` has ever been made, because an offer reads a
tier off the registry.

The fix exists and is unexercised: Stage 5.7 Task 5 built projected first-run provisioning
(`POST /api/provision/claim`, `410 Gone` once the credentials file holds a principal). **Nobody has
stood at a desk and provisioned one.**

### B3 — No host adapter has ever driven a real machine

- No `.task` bundle has ever been fetched (`scripts/fetch_models.py` refuses one whose SHA-256 is
  still the `UNRECORDED` placeholder), so neither the MediaPipe Tasks hand path nor holistic has run
  against a real frame.
- The `computer`, `voice`, `cad` and `scan` extras are all uninstalled. No accessibility adapter has
  enumerated a single real window; the macOS permission path — the one that decides whether the
  feature works at all — has never been exercised, so `TreeUnknown.permission_not_granted` is a value
  the suite constructs and never a state a machine reported.
- **No pointer adapter has ever moved a real mouse.** No display is configured, and neither
  `coordinate_mapping_verified` nor `revocation_verified` can be recorded without a bench, so every
  desk here is `not_commissioned`, `pointer_group` returns `None`, and every `computer.*` skill is
  refused by name. `MappingBasis.identity_verified` is unreachable without hardware, so
  `PointerMapping` on this tree is always `unknown` — do not mistake the type's existence for a
  measurement.
- No `WindowHost` and no `Browser` adapter exists, so the application and browser brokers are not
  registered on any desk. Stage 7's `core.input.host` is unwired for the identical reason: whoever
  writes a `HostInputSink` adapter should write the `PointerSink` in the same commit — they are the
  same platform binding seen from two sides.
- No display pose has been measured, so every spatial link's geometry is simulator-accurate. On a
  running desk only `temporal_coincidence` fires: `by_proximity` is wired and exercised, but no
  adapter here reports a window origin, and no object carries a serial.

### B4 — This desk has no microphone

`ListenRuntime.frames` is `None` on every desk, so `drain_microphone` is a truthful no-op. The three
voice adapters and the Gemini language adapter have never been run, so **spoken end-to-end latency is
a budget, not a measurement**. Stage 5.95 Task 1 built the adapter behind the seam; nothing has
produced a frame through it.

### B5 — No pilot has run in a real factory

Stage 6A Tasks 1 and 7 were scoped out because each one *is* a factory. No signed licence has reached
a running gateway, not one smoke assertion has met hardware, and no station has telemetry on. The
paperwork half exists (`docs/pilot/`), and there is deliberately no `report.md`.

The number the pilot exists to produce is `suggestion_accepted` over `suggestion_made`; Stage 12's
two interruption-budget numbers are conservative instruments until it does.

---

## 2. Gate states

Hard gates, mostly asserted structurally with `ast` over the source rather than written down — each
negative assertion paired with a positive over the same walk, and each mutation-probed.

| Gate | State |
|---|---|
| **0 → 1** latency rows asserted in CI | **Passed**, with the qualification that `ws_transport`, `browser_update` and `projector_update` are only measurable in the Playwright suite |
| **3 → 4** brokers and tokens before any host-actuating skill | **Passed.** Stage 4 did *not* open it (its five SOP skills are `sop.advance` only). Stage 10's `computer.launch_app` opened it deliberately, and is still the **only** skill declaring `Capability.process_launch` — a second one must amend `tests/test_stage4_architecture.py` and say why |
| **5.5 → 6A** no code path produces `PASS` from a language-model output | **Held**, `tests/test_stage5_5_architecture.py` |
| **5.7 → 5.8** a vision model is never fed a raw camera frame | **Held** by signature: the provider takes a `NormalizedFrame` and nothing else |
| **5.8 → 6A** the AI has exactly one route to the desk | **Closed 2026-09-03.** `SpatialToolRegistry.project()` is deleted, not deprecated |
| **6A → 6B** the pilot has run in a real factory | **Unmet.** Starting 6B was an explicit override, not a step (see B5) |
| **5.95 → 9** the loop has closed on real hardware | **Unmet.** None of its five exit-gate clauses is met; there is no `docs/hardware-alpha.md` |
| **9 → 10** the agent cannot act on its own authority | **Held**, `tests/test_stage9_architecture.py` |
| **10 → 11** `core.computer` absent from the industrial *artefact*; no synthesised-input skill below `consequential` | **Held**, `tests/test_stage10_architecture.py` (eight paired assertions) |
| **11 → 12** no screen-derived link may reach a verdict | **Held**, `tests/test_stage11_architecture.py` — the *transitive import closure* of every `Verdict`-constructing module contains nothing under `core.fusion` or `core.computer` |
| **12** ships nothing that acts unasked | **Held.** The release blocker was written as Task 1, before the feature |
| **13 → 14** | **Held**, `tests/test_stage13_architecture.py` (eight paired assertions, including that exactly two files in the tree invoke a sink method) |

`STAGE0_BUDGETS` holds **exactly seven rows with its seven values**, pinned by value by at least five
architecture tests. Cadences, timeouts and tolerances are deliberately not budgets: a slow model, a
slow accessibility API, a slow network camera or a slow mouse does not make a slower desk acceptable.

---

## 3. Stage provenance

A stage number is an identifier, not a position in a queue. All twenty-one plans and their revision
blocks are in the archive tarball.

| Stage | Subject | State |
|---|---|---|
| 0 | Instrumented low-latency render substrate | Complete |
| 1 | Real desk→projector warp, dwell activation, smoothing, drag | Complete |
| 2 | Self-calibrating clutter-aware surface, world timeline | Complete **in simulation** |
| 3 | Auth, capability tokens, brokers, skills | Complete; unreachable until commissioned (B2) |
| 4 | Wake word, local STT, fast paths, bounded agent, repair | Complete on fakes and typed text (B4) |
| 5 | CAD pipeline, exploded view, part linking, content, theme | Complete; marker detection never run on a desk |
| 5.5 | PASS/FAIL/UNCERTAIN, temporal checks, scanning, defects, sealed records | Complete; no verifier has judged a real frame (B1) |
| 5.7 | Raster seam, real calibration accuracy, displays, appliance boot, provisioning, network cameras | Tasks 1, 3–7 done; **Task 2 open — it needs a bench** (B1) |
| 5.8 | Any vision model behind a typed advisory port; deleted the AI's projection bypass | Complete; no model pointed at a real desk (B1) |
| 5.9 | Hand tracking on the MediaPipe Tasks API, metric geometry, one body | Complete except item 6 (B3). Measured: the two backends agree to **0.0 px** — the Tasks API buys metric hand-local landmarks and canned gestures, not precision |
| 5.95 | Hardware Alpha: one closed spoken loop on real hardware | Tasks 1–4 done; **Task 5 open — it *is* the bench** |
| 6A | Editions, licence, safe mode, feature catalogue, pilot telemetry, smoke suite | Tasks 2–6 done; Tasks 1 and 7 scoped out (B5) |
| 6B | Shell, panels, named setups | Complete; no panel drawn on a real desk, no `shell.*` skill executed (B2) |
| 7 | Projected keyboard, cast panes | Complete; nothing has typed on a host or pressed a projected key |
| 8 | SDK boundary — manifest, bundle, protocol, host | Tasks 1–4 done; 5–7 deliberately deferred. **No third party has asked for an SDK and no app has ever run.** Built out of the stated order (it is thirteenth), and the deferral is what limits that cost |
| 9 | Spatial context, memory horizons, the bounded agent loop, triggers, model router | Complete; **no turn has ever run** — one needs both a commissioned gateway and a routed model |
| 10 | Computer use: screen, accessibility tree, pointer, keys, apps, browser | Complete (B3) |
| 11 | Physical/digital fusion: links as claims, display pose, correlators, "that one", action graph | Complete (B3) |
| 12 | Proactive assistance: notice → say → offer → act *if asked* | Complete; **no offer has ever been made** (B2). Two of six observers reachable; four of six bases said-and-not-offered |
| 13 | Host computer control: commissioning, observation freshness, one display, mapping, action lock, emergency stop, three outcomes | Complete (B3) |

Test counts grew 341 → 2291 across the track; mypy 293 → 638 source files; Playwright 44 → 67.

---

## 4. Remaining work, in the order that unblocks the most

Items 1, 3, 4, 5 are done; item 6 is done except its bench half; items 8–13 are **built**. What is
not done is **item 2, and item 7 which depends on it** — and every stage from item 8 onward was built
on top of the two items this list says unblock the most. Each of those stages says which of its
numbers is therefore an instrument rather than a measurement.

1. ~~Close the projector raster seam~~ — done (`ServerContext.desk_projector_image`).
2. **Run auto-calibration for real and publish the measured accuracy.** → B1. Still first.
3. ~~Display enumeration, kiosk launcher, service unit~~ — done.
4. ~~Projected first-run provisioning that can only provision~~ — done, never used at a desk.
5. ~~Network-camera adapter behind the existing port~~ — done. Bluetooth is deliberately absent.
6. Hand pipeline: Tasks 0–3 done; 4–6 need item 2.
7. **Close one loop on real hardware — Stage 5.95 Task 5.** The most important item after item 2, and
   for the same reason. Computer use is deliberately absent from it: a second actuation surface on an
   unproven loop makes a failure ambiguous.
8.–13. Built: Stage 9, 10, 11, 12, 6B, 7, and Stage 8's boundary.

---

## 5. Open items that are *not* just hardware

These are decisions the tree records rather than resolves.

1. **The Phase-4 `/api/agent/*` mutating surface.** Six verbs that predate the gateway. Gated
   2026-09-05 behind `SessionDep` with one `AuditLog` line each carrying `decided_by: route` — that is
   a *settlement*, not an endorsement. They still draw through `context.planar_surface` rather than a
   `surface.*` skill, so nothing about them is undoable or capability-narrowed. Retiring them in favour
   of skills is still the destination; do not add a seventh verb.
2. **A licence renewal cannot widen `policy.licensed` without a restart**, because
   `PolicyEngine.narrow_licence` only narrows — deliberately — and nothing calls it yet.
3. **Whether the rest of the `verify.*` family should reach the open unit in safe mode.**
   `SAFE_MODE_SKILLS` is an allow-list of exactly one (`verify.seal`), so a station in safe mode may
   seal a unit it may not `verify.check`. Fail-closed and unsettled; do not widen the allow-list to
   settle it.
4. **`core/shell/persistence.py` takes a `Path` and writes from inside `core/`**, contradicting Stage
   5.5's `RecordBackend` / `BrokeredRecords` settlement. Recorded rather than changed.
5. **`PointerMapping.accuracy_px` is not tied to `basis`**, so a configured mapping could carry a
   measured mapping's number. Deliberately not fixed until the send-and-observe loop exists.
6. **`Basis.pixels` and `Basis.operator` have no producer.** `read_window_text` takes text a caller
   recognised; `providers.ocr` has no adapter, and it deliberately grabs nothing on its own authority.
7. **No `PilotEvent` exists for anything in Stage 10.** A pilot cannot count how often the desk looked
   at a screen, how often a tree was unavailable and for which reason, or how often a synthesised input
   was confirmed.
8. **No screenshot has ever been retained.** `ScreenSnapshot.evidence_hash` is `None` on every
   snapshot the suite produces; the retention path needs a `ContentBackend`, which needs B2.
9. **The audit log has no rotation and no signature**, and sessions and confirmations are in-process.
10. **`apps/spatial_server/context.py` is near its 400-line limit** (353 after Stage 5.9 moved vision
    out). The next subsystem gets **one field** and its own runtime module — that is why
    `do_runtime`, `listen_runtime`, `guidance_runtime`, `verify_runtime`, `advisor_runtime`,
    `agent_runtime`, `computer_runtime`, `fusion_runtime`, `proactive_runtime`, `pilot_runtime`,
    `content_runtime` and `provision_runtime` all exist.
11. **Only QR decodes.** `datamatrix` / `code128` / `ean13` need the `scan` extra and raise
    `ScannerUnavailable` until it is installed — "nothing was there" and "we cannot read that" are
    different answers.
12. **No station has a `verify_serial_pattern` or a `verify_defect_codes`**, so a serial can only be
    `entered` and `verify.raise_defect` refuses by name.
13. **Absolute frame age is not observable over a network stream** — an RTSP timestamp is a stream
    position, not a clock — so arrival latency is published instead, and `disqualified_features` names
    what a slow stream may not be used for.
14. **Expired sessions are not swept.** `SessionStore` reads no clock by design, so a session that
    expires and is never offered again sits in the dict until someone presents its id. Bounded by
    logins rather than by requests. Its *handles* are released — that is what `SessionEnded` /
    `SessionTeardown` fixed on 2026-09-06 — but the `Session` object itself lingers.
15. **`WindowCaptureSource` re-opens `mss` on every grab.** Almost certainly irrelevant behind
    `computer_screen_interval_s`, but it has never been measured, because `mss` is not installed on
    any machine this repository has run on.

The computer-use program's own paperwork is in [`computer-use/`](computer-use/): Plan 00
(reconnaissance), Plan 02 (provider lifecycle), Plan 05 (the `WindowHost` adapter), Plan 06 (the
`Browser` adapter), Plan 07 (the cast/shell extension) and Plan 08 (adversarial tests) are done, and
Plan 03 (MCP integration) is a settled design awaiting
implementation — stdio transport only, two capabilities mapped to `core.mcp.skills`, three fixed
skills, and the tool named by a broker handle rather than by a string. Plan 04 (action selection) is
done as a specification and deliberately not as a module: the action ladder had **one** rung with an
implementation — the weakest, `computer.click` at a coordinate — Plan 05 made the **window** rung the
second and Plan 06 the **element** rung the third, and with the ladder real the answer to
`core/computer/selection.py` is **no module**: each rung is a different skill with a different broker
and a different handle kind, so the rung is chosen by which skill a principal may name, which is the
gateway's answer already. Plan 01 (commissioning-for-real) is blocked by B3, and specifically by the
fact that nothing headless can earn `MappingBasis.identity_verified`.

Plan 05 shipped `providers/desktop/` (`build_window_host`, `QuartzWindowHost`, the pure
`window_infos` and a `WindowCensus`), `core/computer/policy.py`'s `BrokerPolicy` — the Protocol
`PointerPolicy` became once `AppBroker` was its second caller — and
`apps/spatial_server/desktop_runtime.py`'s `window_group`, listed with the other four families in the
new `apps/spatial_server/skill_groups.py`. **Three skills, not four:** `computer.launch_app` is
excluded by not being registered and by `processes=None`, so the review's requested amendment to the
`process_launch` gate test was unnecessary — an adapter declares no capability. The group is gated on
the setting and the adapter but **not** on commissioning, because no station here can be commissioned
and a group gated that way would be unreachable code; the commissioning record goes to the broker
instead, where `focus` and `close` refuse by name while `computer.list_windows` is offered. Reading
degrades and driving does not. It still returns `None` on every desk in this repository, because
`pyobjc-framework-Quartz` is not installed anywhere it has run.

Plan 06 shipped `providers/browser/` (`build_browser` over a loopback debugging port, and
`DevToolsBrowser` with three pure mappings and four scripts) and
`apps/spatial_server/browser_runtime.py`'s `browser_group`, the sixth family in `skill_groups.py` —
so `BrowserBroker` is `BrokerPolicy`'s third caller, as Plan 05 predicted. An element is named by a
**content fingerprint** computed by the same JavaScript on the read and on the action, with zero
matches and two matches as different refusals; the adapter never reads a field's value, reports no
screen-space geometry (so a browser element cannot reach `by_proximity`), and never clicks through an
overlay. It returns `None` on every desk here: `computer_browser_debug_port` defaults to `0` and
`computer_browser_origins` is empty, so a configured station could read a page and go nowhere. Two
findings came out of the build rather than the plan — `scripts/build_edition.py::mentioned` was
pruning three suites because "browser" is an English word this repository writes constantly (the tail
and the package now have to appear on the same line), and making `origin_of` public tripped the §8.4
handle test, which now carries a named exemption of one rather than a renamed parameter. The
JavaScript is covered by `apps/spatial-web/tests/browser-walk.spec.ts`, which asks the production
module to compose the scripts rather than restating them; it found two wrong assumptions on its first
run.

Plan 07 shipped `core/cast/window.py` — the *join* between `core/cast/`, which has put pixels on the
desk since Stage 7, and Plan 05's `WindowHost`: `WindowTarget`, the four `UncastableReason`s, the pure
`window_targets` and `HostLocator`, plus `providers.capture.WindowRegionSource` and
`apps/spatial_server/host_adapters.py`. Before it, a cast pane showed a whole **display** titled with
the desk's own words; now a pane can carry the platform's own window handle, so the handle in the pane
and the handle a `computer.focus_window` takes are the same string from one adapter at one moment.
`CaptureSource.title` was a plain `str` and is now `UntrustedText | None`. **Every window on every
station here is `no_origin`**, because `WindowGeometry` is `origin_px`'s one writer and no station has
the accessibility permission granted; two displays refuse every window as `ambiguous_display`, and an
offscreen one is refused rather than clipped. A window that moved keeps its pane, a resized one loses
it. Two decisions are recorded rather than left open: **touch-through is not built** (a fingertip is
not a principal holding a token, the pane's mapping yields a source pixel rather than a device
coordinate, and every station is `not_commissioned`), and `PanelKind.cast` stays in
`core.shell.providers.PENDING_KINDS` because a shell panel would be a second owner of the rectangle
`CastController` already owns. `ComputerRuntime` grew two memoised host-adapter accessors so one
adapter and one permission prompt serve `cast_runtime`, `desktop_runtime` and the screen read; the
screen read prefers a *display* source, or `screen_version` would move only when one application's
pixels did.

Plan 08 shipped `tests/test_computer_use_adversarial.py` — ten tests, five properties, and a
subtraction table in [`computer-use/08-adversarial-tests.md`](computer-use/08-adversarial-tests.md)
naming the eleven candidate attacks the suite already covered and the test that covers each. The five
that were uncovered: **a desk in safe mode refuses to drive a fully commissioned station** (every
Stage 13 test runs on a development desk, where `context.do.licence` is `None`, so this refusal had
never been exercised); safe mode holds `computer.revoke` **as well**, because `ALWAYS_PERMITTED` exempts
it from the *commissioning* gate and not from the licence's — which is coherent, since nothing can
drive in safe mode either and a person at the bench still reaches `EmergencyStop` through
`computer_runtime.stop_host_control`; a **hostile window title** carrying a forged `</untrusted>` fence
travels host → `WindowTarget` → `CastPane` → `SceneElement` as `UntrustedText` at every hop and cannot
be a skill argument at all; **no `Verdict` construction site reaches `core.cast`**, which is a new way
into `core.computer` since Plan 07's edge; and a **capture source that lies about its frame size moves
no coordinate**, because `CastPane.source_size_px` is fixed at `open` and frozen. Two residual hazards
are recorded rather than closed: a recycled window handle naming a window of *exactly* the same size at
the same place is indistinguishable from the original, and `PaneImageStore.put` scales a mis-sized
frame rather than refusing it. Both are harmless while a pane only shows pixels, and both are the first
question to answer if touch-through is ever built. The one production-side change is a test-only seam:
`Bench` in `tests/test_stage13_gateway_path.py` took an additive `gate=` keyword, so a safe-mode station
is driven through a real gateway rather than by reaching into `PolicyEngine`'s privates.

That completes the rewritten computer-use program except for Plan 01 (blocked by B3) and Plan 03's
implementation.

### `apps/spatial_mcp/` — the desk as an MCP *server* (2026-12-13)

This is the opposite direction from Plan 03, which is still unbuilt. A stdio MCP server lets Claude
Desktop, or ChatGPT through a relay, read the desk and act on it. It holds no authority of its own:

- **Reads** are open `GET`s.
- **Acting** is `run_skill`, which mints a token and calls `POST /api/do/execute` under the bridge's
  own principal.
- **`consequential` skills** are refused before execute, and the confirm route is never called, so a
  model cannot approve itself.

It has eight tools, no new dependency, and is covered by `tests/test_mcp_bridge.py`, which drives the
real app end to end: a panel is opened, drawn into the scene, audited once, then undone. See
[`mcp.md`](mcp.md). It is blocked by B2 like everything else that acts: until a desk is commissioned,
the bridge reads and refuses to act.

### `spikes/hand_mouse/` — webcam hand control of the host, outside the platform

Added 2026-09-06, at the operator's request, to answer questions no amount of reading settles: how far
a fingertip can be trusted as a cursor, how a pinch feels as a click, and what one frame costs end to
end on this machine. `python3 -m spikes.hand_mouse.run --show` reads the webcam through the real
`MediaPipeHandDetector` and the real `Observation`, decides an intent, and by default touches nothing;
`--arm` drives the cursor through the real `QuartzPointer`. Palm-hold engages, index moves, pinch
clicks and drags, two fingers scroll, three sweep to change desktop.

It is **not** part of the platform and must not become one by accretion. Nothing on that path asks
anybody's permission: a fingertip is not a principal holding a token, so there is no `SkillRequest`,
no `PolicyEngine.evaluate` and no audit line, and giving one to a gesture would mean a `PointerSink`
reachable without `DoGateway` — the same decision `docs/computer-use/07-cast-shell-extension.md` §5
already records against touch-through on a cast pane. So `spikes/` has **no `__init__.py`** (which also
keeps `tests/test_stage6a_import_graph.py::test_the_top_level_package_set_is_the_tree` true), is in no
`EXTRA_PATHS` so `scripts/build_edition.py` copies it into no artefact, and is imported by nothing
under `core/`, `apps/`, `providers/` or `devices/`. The arrow points one way.

`spikes/hand_mouse/handmouse.py` is the part worth keeping if any of it is ever promoted: pure,
clock-free, camera-free, every threshold a ratio against the hand's own wrist-to-knuckle span so it is
stable under distance, and every state machine given two thresholds or a cooldown. Its 31 tests run
explicitly (`python3 -m pytest -q spikes/hand_mouse`, since `testpaths` is `["tests"]`) and six
mutations were used to prove they bite: dropping the pinch latch, dropping the swipe cooldown,
dropping the release-on-lost-hand, making `ModeFilter.update` adopt every frame, ungating the press,
and dropping the scroll inversion each failed only the tests that name them.

Three bench reports were fixed at their causes rather than tuned around, and each is worth recording
because each was one question answered in two places:

* **The cursor ran backwards and the preview read backwards too.** Mirroring was both a `mirror` field
  on `ActiveRegion` and the FaceTime camera's own behaviour, and the two cancelled. The flip now happens
  once, to the *frame*, before the detector and the preview see it; the field was **deleted**, and a
  test asserts it is gone. That the two symptoms always agree is now the diagnostic.
* **Scrolling stuck, and sometimes selected text.** One cause: a middle finger a few degrees from the
  extension threshold bounced `scroll` ↔ `move` every frame, and each bounce reset the scroller *and*
  opened a `move` frame in which a pinch could fire. `ModeFilter` (`--mode-frames`, 3) requires
  consecutive agreement before a mode changes; `Mode.none` is still adopted at once, or a vanished hand
  would keep driving. Its `rejected` counter counts *abandoned* candidates, not every disagreeing
  frame — the run-up to a real change is not flicker — and is shown in the preview.
* **A resting fist was a held button.** A fist is `move` with the thumb on the index tip, which is a
  hard pinch by aperture alone. A *press* now also needs an extended index finger; a *release* never
  does, or a pinch that curls as it closes would stick down.

Separately, installing the `computer` extra on this machine turned
`tests/test_stage10_window_host.py::test_the_seam_refuses_on_this_machine_and_says_which_half_is_missing`
red — it asserted the machine's inventory rather than the seam's behaviour. It now asserts both halves
(no binding is a refusal naming the extra, a binding is a real `QuartzWindowHost`), exercising the
absent branch with a `None` in `sys.modules`, so neither an install nor an uninstall is a failure.

Two things it deliberately cannot do. **Pointing at a monitor and having the cursor go there** needs a
world-frame ray, so two calibrated cameras — one webcam can never earn `has_3d` (`docs/hands.md`), and
what the spike gives instead is an air trackpad. And **typing**: `QuartzPointer.type_text` raises, and
Stage 7's `input.type` is content-free by design. The one repository-wide change it required is
`explicit_package_bases = true` plus `mypy_path = "."` in `pyproject.toml`, because without them mypy
finds each `__init__.py`-less spike module twice and refuses the duplicate name.

The measurements it exists to collect — cursor jitter at rest, whether all four screen corners are
reachable, clicks-per-twenty-deliberate-pinches, and false engagements per session — need a hand in
front of a camera and are not in this document yet.

---

## 6. The pointer broker's seven keywords

Kept here because it is the one place where prose once promised a safety property the types do not
have. An earlier draft of `CLAUDE.md`, of the Stage 13 carry-forward and of the comment in
`pointer_runtime.py` all said every keyword refuses when omitted; that was wrong in six of seven
cases, and wrong in the dangerous direction.

`pointer_group` passes all seven, and `tests/test_stage13_broker_defaults.py` pins what each omission
really does:

| Keyword | Omitted |
|---|---|
| `mapping=` | **Refuses** — `MAPPING_UNKNOWN` |
| `commissioning=` | Skips its gate — an `if … is not None:` guard. Drives an uncommissioned station |
| `observations=` | Skips its gate. Accepts a coordinate read from no observation |
| `lock=` | Skips its gate. Lets a click interleave with a drag |
| `stop=` | Skips its gate. No emergency stop can halt the pointer, and `computer.revoke` engages nothing |
| `outcomes=` | Skips its gate. The desk drives the host and records no `ActionResult` at all |
| `tolerance_px` | A plain `2.0`, which cannot refuse anything |

And `MAPPING_UNKNOWN` ≠ `MAPPING_INACCURATE`: an unmeasured accuracy cannot satisfy a tolerance,
however loose.

**The gate order is not what a reader would guess.** `DoGateway._execute` runs
`PolicyEngine.evaluate` and returns on a refusal *before* it calls the handler, so the gateway's
token, capability, `SkillGate` and confirmation checks precede **every** broker gate. Only then does
`GatedPointer._may_act` ask: stop → commissioning → capability → confirmation; and then `drive` asks:
observation freshness → geometry → mapping known → mapping accurate enough → action lock → actuate.
The stop is first among the gates the *broker* owns, not first absolutely — deliberately, so a
principal with no authority over the pointer cannot learn whether this station's stop is engaged.

---

## 7. Method lessons worth keeping

The discipline that cost the most to learn, in the order it was learned.

- **Tests must be able to fail.** Twenty-three separate times a test or health metric read as success
  because nothing exercised it. The shape is always the same: *the value you would see if nothing
  were measured lies inside the passing range.* Bound every numeric assertion from both sides, make
  any initial value impossible, and prove a new test bites by breaking the code on purpose and
  reverting.
- **No test may skip.** A test that passes by not running reads as coverage. The 11 smoke tests are
  *deselected*, not skipped, so a station without hardware fails and says what is missing.
- **`toBeVisible()` returns true for overflow-clipped elements.** Eleven panels were off-screen
  through 27 green tests. Assert a computed style or a bounding box.
- **The CSSOM drops unknown properties in silence.** Every shell style was one, so the desk would have
  drawn six transparent divs; eighty-odd green server-side assertions could not see it. That is why
  the Playwright suite is not optional.
- **A three-state vocabulary must never collapse.** `PASS`/`FAIL`/`UNCERTAIN`,
  `free`/`occupied`/`unknown`, `worked`/`failed`/`unobserved`, `no_adapter` ≠
  `permission_not_granted`, `never_observed` ≠ `superseded`. The third value is always "we could not
  see", and it is always the one somebody wants to fold away.
- **Undo a mutation probe by copying the file aside and copying it back in a `finally`** — never with
  `git checkout`, which once discarded a whole task's work. Clear `__pycache__` afterwards.
- **Do not run git in this tree.** There is no `.git`; the operator commits it.
- Measured, and worth quoting: at 6 mm of aim error, projected keys at the 19 mm pitch floor score a
  0.263 error rate against **0.122** at the accuracy-derived 24 mm — 2.2× worse. That is the case for
  deriving pitch from calibration rather than from a layout.

---

## 8. Where the specs went

`docs/archive/superpowers-2026-09-06.tar.gz` holds:

- `specs/2026-09-01-spatial-desk-os-design.md` — the original spec, §1–§17.
- `specs/2026-09-04-spatial-agent-runtime-addendum.md` — **the target the platform is aimed at**: not
  a projected desk with a language model attached, but one agent whose environment is the desk, the
  person and the computer at once. §18 adds the assembled Spatial Context, three memory horizons,
  the bounded loop with deterministic post-conditions, computer use over brokers, screen↔desk links
  as hypotheses, event-driven reasoning and a model router. It adds **no authority**. §20 is Hardware
  Alpha, and nothing in §18 begins before it.
- `plans/` — twenty-one stage plans with their revision blocks, which are authoritative over any task
  text they contradict.
- Twenty per-stage carry-forward documents.
- Three documents recording what was read from OpenClaw; the adoption itself is recorded in
  `THIRD_PARTY_NOTICES.md`, which is the file to read first.

`docs/archive/root-docs-2026-09-06.tar.gz` holds the six root documents this file and `ARCHITECTURE.md`
replaced, retired the same day: `IMPLEMENTATION_STATUS.md` (a 2,024-line phase log), the two copies of
`IMPLEMENTATION_PLAN.md`, `AGENTIC_AUDIT.md`, `docs/CODEX_BEDROCK_HANDOFF.md`, and the stale
42-line `docs/architecture.md` duplicate. No test read any of them.

**This tree has no git**, so both tarballs are the only copies. They live under `docs/`, which
`scripts/build_edition.py` copies whole through `EXTRA_PATHS` — so an edition artefact carries them
too. That is deliberate: an artefact that carries its own reasoning is worth more than 640 K.
