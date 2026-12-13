# CLAUDE.md

Guidance for agents working in this repository. Read this before writing code.

## What this project is

A platform for a desk that sees and projects. Cameras observe the desk, a world model holds what is
there, and a projector draws on the surface — no monitor. One RGB webcam and one projector today; the
same contracts scale to fleets.

The single most important architectural fact: **the server decides everything, the browser draws what
it is told.** The browser holds no opinion about where anything belongs. If something appears in the
wrong place, there is exactly one place to look.

Three companions: `ARCHITECTURE.md` (the contracts and the whole-project diagrams), `docs/api.md`
(every endpoint and what it does), `docs/STATUS.md` (**what is built, what is open, what is blocked** —
read it before starting stage work).

## Commands

```bash
python3 -m pytest -q          # 2369 passed, 11 deselected
python3 -m ruff check .
python3 -m mypy .             # clean over 654 source files
cd apps/spatial-web && npm run build && npx playwright test    # 74 tests
```

All four must pass at every commit.

`python3`, not `python` — this machine has no `python` binary and no active virtualenv. Use
`python3 -m <tool>` for every Python tool.

The 11 deselected are `tests/test_stage6a_smoke.py`, held out by `addopts = "-m 'not smoke'"`: they
need a real camera, projector, bench and commissioned principal. On a station, run them with
`python3 -m pytest -q -s -m smoke`. **Deselected, not skipped** — a skip inside the suite would read as
coverage on every CI run, so without the hardware the suite fails and says what is missing.

**The Playwright suite is not optional.** Three latency budgets (`ws_transport`, `browser_update`,
`projector_update`) are only measurable in a real browser, so a green Python suite alone proves nothing
about them. Playwright starts its own uvicorn (8000) and vite (5173) — never hand-start either, never
background one with `&`.

## The rule that matters most: reuse what is here

This codebase is large and already has a home for most things. Before writing anything new:

1. **Search for it.** The capability probably exists under a name you did not guess.
2. **Check for a Protocol.** If one exists, implement it — do not invent a parallel abstraction.
3. **Only then write new code**, in the layer that owns that responsibility.
4. **Don't over-engineer.** Keep things simple.
5. **Stick to the task given.** One task at a time; do not deviate.

A second homography solver, a second latency timer, a second way to describe a rectangle on the desk —
each one is a bug that has not happened yet. The tables below are the map.

## Layers, and what each one owns

| Layer | Owns | Never contains |
|---|---|---|
| `core/` | Domain logic and models. Pure, testable, no I/O. | HTTP, sockets, pixels, hardware |
| `devices/` | Hardware ports and adapters | Domain rules |
| `providers/` | External-service ports and adapters (vision, language, OCR, accessibility, pointer) | Domain rules |
| `core/do/` | Who may act, on what, and the one place that decides | Anything from `ai/`, `providers/`, `apps/` |
| `ai/` | AI-facing tools, providers and applications above the world APIs | Direct hardware access |
| `transport/` | Observation transport port | |
| `apps/spatial_server/` | HTTP/WebSocket surface and composition | Domain logic worth testing on its own |
| `apps/spatial-web/src/` | The browser: operator dashboard and projector surface | Any decision about scene content |
| `tests/` | Python tests | |

**`core/` never imports from `apps/`.** Dependencies point inward. If domain code seems to need a
route, the domain type is missing, not the import.

**Millimetres in `core/`, pixels only at the edge.** Pixel conversion happens in exactly one place:
`core/surface/warp.py`.

---

# Reuse map

## Geometry and math

| Need | Use | Do not |
|---|---|---|
| Fit / apply / invert / compose a homography, reprojection error, inliers | `core.geometry.homography.PlanarHomography` | write another `cv2.findHomography` call |
| Rays, planes, frustums, quaternions | `core.geometry.primitives` | define a local `Plane` |
| Coordinate frames and transforms | `core.geometry.frames.CoordinateFrame`, `core.geometry.transforms.Transform` | pass bare tuples between frames |
| Map many pixels into desk millimetres | `PlanarHomography.apply_many` through `calibration.camera_to_desk()` | write a per-package px→mm helper, or call `apply` in a loop over a blob |
| Hold, fit, version or persist a calibration | `core/calibration/` — `PlanarCalibration` / `CameraIntrinsics` / `CameraExtrinsics` (`models`), `PlanarCalibrationService` (`planar`), `CharucoCameraCalibrator` (`charuco`), the three repositories (`persistence`), `CalibrationStore` (`versioning`), `PlanarMeasurementService` (`measurement`) | hand a bare 3×3 between layers; 62 modules import this package and a second calibration type would be a second answer about which desk is which |
| Ask whether a calibration is good enough for a tolerance | `core.desk_sense.models.CalibrationAccuracy.is_sufficient_for` — `p95_mm * ACCURACY_SAFETY_FACTOR`, which is `2.0` | compare an `rms_mm` yourself, or read a *simulated* accuracy as a measured one |

## The desk surface (what the projector shows)

| Need | Use |
|---|---|
| Describe something on the desk | `core.surface.Scene`, `SceneElement`, `RectMM`, `ElementKind` |
| Compute what changed between two scenes | `core.surface.diff_scenes`, `apply_ops` |
| Hold the authoritative scene with versioning and resync | `core.surface.SceneStore` |
| Turn a desk homography into a CSS transform | `core.surface.matrix3d_from_homography`, `css_matrix3d` |
| Push scene changes to connected projectors | `apps/spatial_server/surface_hub.py` — `SurfaceHub` |
| Convert desk millimetres to projector pixels | `core.surface.warp.desk_mm_to_projector_matrix` — the calibration's homography takes *metres* |
| Ask what light the projector is putting on the desk | `core.surface.raster.rasterize` (pure) via `raster_runtime.py` — cached by scene version; `context.desk_projector_image` is a read-only property over it. Never read the raster back from the browser, and never claim light a kind cannot vouch for: over-claiming invents an object, under-claiming is `unknown` |
| Client-side scene mirror / socket / DOM | `src/surface/scene.ts`, `transport.ts`, `Renderer.tsx` |

To put something new on the desk, add a `SceneElement` to the `Scene`. Do not draw it in the browser —
the transport already delivers it, versioned, diffed and warp-corrected.

## Timing

| Need | Use |
|---|---|
| Time a stage and record it | `core.telemetry.StageTimer`, `LatencyRecorder` |
| Declare and check a budget | `core.telemetry.LatencyBudget`, `BudgetResult`, `STAGE0_BUDGETS` |
| Generic stage metrics | `core.health.metrics.MetricsRecorder`, `StageMetric` |

`STAGE0_BUDGETS` stays at **seven rows**. A slow model, camera, accessibility API or mouse does not
make a slower desk acceptable, so those are instruments rather than budgets.

## World state

| Need | Use |
|---|---|
| Anything about what is on the desk or in the room | `core.world.world.SpatialWorld` — the single owner |
| Object / surface lookup | `SpatialWorld`'s `ObjectRegistry`, `SurfaceRegistry` |
| Planes, point clouds, occupancy, meshes, scan sessions | `core/room/` (23 modules — look before adding) |
| Pointing, gestures, raycasts, manipulation, hand triangulation | `core/interaction/` |
| Semantic projection UI, multi-projector, scheduling, follow | `core/projection/` |
| What happened on the desk, and when | `core.world.timeline.Timeline` on `SpatialWorld` — bounded by count and age, numbers only, no way to drop the window. `core/history/` is gone; do not reintroduce an unbounded store |

### Hands and bodies

Read `docs/hands.md` before touching any `HandState` field or adding a hand provider. Three units are
three different things and confusing them is the defect that document exists to prevent.

| Need | Use | Do not |
|---|---|---|
| A hand's **position** — where on the desk, which object, which ray | `HandState.landmarks_3d` / `wrist_position_3d` / `palm_position_3d`, written by `MultiViewHandTriangulator` alone. `has_3d` means world-frame, and two calibrated cameras are the only way to earn it | |
| A hand's **shape** — pinch aperture in mm, a fingertip direction, a cross-camera descriptor | `HandState.landmarks_metric` — hand-local metres from MediaPipe's `hand_world_landmarks`, written only by `providers.vision.hands_tasks`, so it needs `hands_backend="tasks"` and a bundle. Read it through `PinchRecognizer` (`distance_mm`, `dimension="metric"`) or `PointRecognizer` (`dimension="metric"`, a unit direction and **no** `position_3d`) | write it into `landmarks_3d` — one camera cannot produce a world-frame skeleton, and a hand-centred coordinate reaching the 3D hit-test is a plausible wrong answer rather than a crash. `has_3d` does not read it, and `tests/test_stage5_9_metric_landmarks.py` asserts that behaviourally *and* by walking the source of `core/`, `providers/`, `apps/spatial_server/` and `devices/` |
| Which of two cameras' hands are the *same* hand | `core.interaction.hand_association.MultiViewHandAssociator.associate(hands_by_camera, geometry)` — greedy over a cost, with two hard gates: the wrist's **reprojection error** after triangulating the pair, and the triangulated wrist→middle-tip span. `geometry` is a `MultiViewHandTriangulator` and is required | match handedness labels (it cross-pairs two people, and a mirrored camera with an unmirrored one), or add a fundamental-matrix path — that is the same question a residual already answers |
| Give one physical hand one id across frames | `context.hand_fusion.fuse(triangulated_hands)` in `perception.triangulate_live_hands`'s caller — fusion only ever considers a hand carrying `wrist_position_3d` **and** `landmarks_3d` | hand it the raw 2D detections (nothing is eligible, so it returns `[]` on every frame), or append the triangulated hands raw *as well* — one physical hand reaches the world once |
| Decide which hands drive the projected pointer | `perception.pointer_hands(hands, primary_hands)` — every world-frame hand when there is one, else the primary camera's own 2D hands, never a per-hand mix (two ids for one finger is two clicks). `perception.primary_pixel_projector` is how a world point reaches the primary image | project a secondary camera's pixels through the desk homography; they are in another camera's image |
| The person at the desk | `core.world.bodies` — `BodyState` (frozen; `landmarks_3d` is world metres), `BodyRegistry` on `SpatialWorld.bodies` (**one** body, because a station has one operator), `SpatialWorld.update_body`, published under `"bodies"` | hold a second pose store, or give `BodyState` a metric-shape field — the bundle's pose depth is an *estimate*, and a guess in a field named like a measurement becomes a fact |
| Whose hands are whose | `core.world.bodies.attach_hands(body, hands, max_wrist_distance_m=...)` — 3D wrist proximity, needing a world frame on **both** sides, and no attribution at all without one | compare a normalized image coordinate with a world metre |
| Read the operator's pose | `providers.vision.holistic.MediaPipeHolisticProvider` (single-person `HolisticLandmarker`, `VIDEO` mode) via `vision_runtime.holistic` / `holistic_bundle_path()`, called from `perception.refresh_body`; pure mapping in `body_state_from_result`. Off unless `holistic_enabled`, decimated **inside the provider** at `holistic_every_n_cycles` — holistic plus gestures measured 37.6 ms against a 33.3 ms period | decimate at the call site, distinguish "we skipped this cycle" from "nobody is there" (both are `None`, so the body does not flicker at the decimation rate), or read this graph's hands |

### What a vision model says it saw

| Need | Use | Do not |
|---|---|---|
| Hold a model's answer | `core.world.understanding` — `PerceivedThing` (label as `UntrustedText(source=vision_model)`, bounds as `RectMM`, a *measured* `reliable_fraction`), `SceneUnderstanding` (a refusal carries no things, because "we could not ask" is not "nothing was there") | write an `Outcome` anywhere in either type — a model may cause something to be drawn and may never cause a step to pass |
| Ask a vision model what it sees | one of the three adapters behind `providers.vision.understanding.SceneUnderstandingProvider` (`understanding_yolo`, `understanding_remote`, `understanding_gemini`), composed in `advisor_runtime.py`; `refresh_understanding(context, frame=…, calibration=…)` from `perception_cycle`, rate-limited at `vision_advisor_interval_s`, bounded at `vision_advisor_timeout_s`. Off unless `vision_advisor` names one. Published by `GET /api/understanding/state` | run it in `fast_loop`, hold a second copy on the runtime, or add either bound to `STAGE0_BUDGETS` |
| Turn a model's pixel box into a rectangle on the desk | `providers.vision.understanding.things_from_pixel_boxes` — the single px→mm boundary for a model; a box off the desk is dropped and counted | clamp it to the edge |

## The desk's own state (Desk Sense)

| Need | Use | Do not |
|---|---|---|
| Whether a patch of desk is free, legible or still calibrated | `core.desk_sense.service.DeskSenseService` — one owner, written only by the perception loop | hold a second occupancy grid |
| Infer physical state from a camera frame | `core.desk_sense.normalize.ProjectorNormalizer` first | difference raw camera frames — a grep asserts this |
| Calibrate with no printed target | `core.desk_sense.autocal.AutoCalibrator` (coded blobs → `PlanarCalibrationService`) | write a second homography fit |
| Decide where a panel goes | `core.desk_sense.placement.place` — relocation and refusal both carry a reason | pin a panel to a saved rectangle |
| Say "we cannot see there" | `Occupancy.unknown` | collapse it to `free` |

## Listening (Listen)

Voice is off by default (`listen_enabled`). `core/listen/` never touches disk, never imports `apps/`,
and never runs in the fast loop — the drain is in `perception_cycle`.

| Need | Use | Do not |
|---|---|---|
| Hold audio at all | `core.listen.buffer.RingBuffer` — ~1 s, overwrites in place, cleared *on* the wake word | write a sample anywhere; `tests/test_stage4_architecture.py` parses every module for `open`, `wave`, `soundfile`, `pickle` and a `save`/`write` call |
| Detect speech, a wake word, a transcript, a voice | the Protocols in `core/listen/{vad,wake,stt,speak}.py` — fakes for the suite, `voice`-extra adapters behind them | construct an engine at module scope; a model download at import breaks the suite |
| Answer a common phrase with no network | `core.listen.phrases.FAST_PHRASES` + `lookup`, dispatched by `core.listen.router.FastPathRouter` (50 ms budget) | add a phrase that needs a handle — a static table cannot hold one, so it belongs on the model path |
| Let a model act | `core.listen.agent.BoundedAgent` — the only module in `core/listen/` that may import `providers`, bounded on turns, tool calls, tokens and wall clock | let it produce anything but a `SkillRequest` the gateway can still refuse |
| Run a turn | `core.listen.pipeline.ListenPipeline` — the router's `ControlSink`, so one object owns mute | route in a second place; with a `RepairPolicy` attached the policy owns the whole turn |
| Show a transcript, number an ambiguous referent, say the desk is degraded | `core/listen/notice.py` — `ScenePresenter`, `Transcript`, `Candidate`, `Disambiguator`, `DegradedMode` | describe what is on the desk instead of pointing at it |
| Decide when any of that appears | `core/listen/repair.py` — `RepairPolicy.run_turn` / `settle`, `HeldAction`, `TurnLike` | act on a mutating phrase before the transcript has been shown for `listen_hold_s` |
| Compose a listener | `listen_runtime.py` — `ListenRuntime`, one `ServerContext` field | open a microphone anywhere else; `frames` is a seam and is `None` today |

## Speaking first, and being answered (Proactive Assistance)

| Need | Use | Do not |
|---|---|---|
| Notice something worth saying | the six observers in `core.proactive.notice` over views assembled in `proactive_views.py` | read `context.desk_sense` to notice; the property opens the camera |
| Decide whether to say it | `core.proactive.budget.InterruptionBudget` — one per station, five enumerated `SuppressionReason`s, and `decline` knows the three nos are three different answers | tune a threshold; the number that matters is `suggestion_accepted` over `suggestion_made` |
| Offer to act | `core.proactive.models.offer_for` (tier read off the registry) and `core.proactive.accept` — `Acceptance`, `AcceptanceLedger`, `accept` / `settle` | let an offer carry a handle; a handle is minted at acceptance, by an `ArgumentMinter`, at the edge |
| Recognise an answer out loud | `core.listen.offers` — `OFFER_PATTERNS` (six accepting phrases, none of them a bare "yes"), `lookup_reply`, `OfferOutcome`, the `OfferSink` Protocol | add "yes" or "ok"; the desk listens to a room, and an acceptance is one word from an action on the host. The three tables (`phrases`, `_REPAIR_PATTERNS`, `OFFER_PATTERNS`) are disjoint and a check at import says so |
| Turn "go ahead" into an argument | `proactive_accept.py` — `DeskArgumentMinter` (which *executes* `surface.list_panels` for a handle) and `OfferAnswers`, the one `OfferSink` and the one caller of `core.proactive.accept` | reach into `SurfaceBroker` for a panel, or resolve an ambiguity: two panels over the offered cell is `CannotCompose`, and nothing is spent |
| Answer a decline | `OfferAnswers.decline_outstanding` — `InterruptionBudget.decline`, a released hold, the ring taken down, one `suggestion_declined` | derive one no from another; `not_now` is a cool-off and `never_again` is the session |

## Work instructions (Guidance)

`core/guidance/` opens no socket, reads no clock and imports nothing from `apps/`. Recognising an
*unmarked* part from appearance is a spec limit, not a gap: nothing here imports a model.
`tests/test_stage5_architecture.py` asserts the rest by reading the source: no `ai`/`providers`/`apps`
import, no mesh library at module scope, no `guidance` in `loops.py`, one caller of `render_guidance`,
no field ever evaluated, and no `ContentStore.put` from anywhere under `apps/spatial_server/`.

| Need | Use | Do not |
|---|---|---|
| A procedure, a step, a part, a callout | `core.guidance.models` — frozen, `extra="forbid"`, millimetres | put a colour or a pixel in a procedure file; a procedure is data and no field is ever evaluated |
| Load a procedure and know it is the one you think | `core.guidance.loader` — returns a `Procedure` and a content digest | accept an unknown key; that is a load error |
| A part's outline | `core.guidance.geometry` + `catalogue.PartCatalogue` — simplified once, cached as a 2-D polygon | re-simplify per call; mesh-shaped work must never reach the fast loop |
| Lay parts out with nothing overlapping | `core.guidance.exploded.explode` — one truthful scale, `LayoutImpossible` when there is no room | shrink past legibility to make something fit |
| Draw a step | `core.guidance.render.render_guidance` — pure, returns a `GuidanceView` (`scene`, `layout`, `placement`, `message`) | add an `ElementKind`; geometry travels as an SVG points string in `style["points"]`, and part state is a stroke **and** a dash — hue alone is not a channel on a lit bench |
| Find where a marked part is | `core.guidance.markers.MarkerDetector` (ArUco, on `NormalizedFrame.albedo`) + `localise_parts` → `Localisation` | default an unplaced part to `(0, 0)`; every absence carries an `UnlocalisedReason` |
| Print a fiducial or a label on the virtual desk | `core.simulation.desk.PrintedPatch` via `render_camera(printed=…)` | reach for a second warp |
| Ask whether a rectangle of desk may be drawn on | `core.guidance.fit` — `polygon_restricted` before `place`, `is_usable` after | check the chosen rect against the polygon afterwards; that refuses a desk with room a few centimetres along |
| Show a photograph from the paper SOP | `core.guidance.imagery.render_images` — the existing `image` kind, `content-hash` + `background-image` in the style, caption when the bytes are not there | put bytes in a procedure or in the scene; a photo needs 0.55 legibility where text needs 0.5 |
| Hold a reference image | `core.guidance.content.ContentStore` over a `ContentBackend` — validated, re-encoded to PNG, addressed by the hash of the *stored* bytes; durable through `content_runtime.py` when `content_persistence_enabled` | write a filesystem backend in `core/`, or call `ContentStore.put` from `apps/` — ingest is an action on a caller's authority, and a test asserts its absence |
| A customer's colours | `core.guidance.theme` — `Theme`, `validate_theme` (4.5:1 text, 1.4:1 accent-vs-primary) | make warning styling or the part-state stroke/dash/width table themeable; `Theme` has no field for either |
| Hold the loaded procedure and decide when the desk is redrawn | `core.guidance.controller.GuidanceController` — the one caller of `render_guidance`; reads the *ordinal* from a `ProcedureHost` and writes only the `guidance-` id namespace through `SceneStore.mutate` | keep a step index here, call `set_scene` (the fast loop's `pointer` lives in the same scene), or blank the desk to report a refusal — a refusal returns the view already showing with its `message` extended |
| Put a procedure on the desk | the `guidance.load` skill (`core.guidance.skills`, `consequential`, `sop.advance` + `files.read`) over `GuidanceBroker` | add a route that loads. `sop.advance` / `sop.go_back` / `sop.describe` already exist — do not register a sixth SOP skill |
| Reach guidance from the server | `guidance_runtime.py` — `GuidanceRuntime` (one `ServerContext` field), `refresh_guidance(context, *, observed)` from `perception_cycle` | touch `context.desk_sense` to get a controller (it opens the camera), or run guidance in `fast_loop` |
| Read what the desk is showing | `GET /api/guidance/state`, `GET /api/guidance/content/{hash}` (both reads) | add `POST /api/guidance/load` or `GET /api/guidance/procedures`; those are `guidance.load` and `files.list` through the gateway, and `tests/test_server.py` asserts their absence |

## Verifying work (Verify & Record)

`tests/test_stage5_5_architecture.py` asserts the shape of all of this by reading the source with
`ast` — grep reads a docstring as code — and every negative assertion is paired with a positive one
over the same walk: no `ai`, `providers` or `core.listen` import anywhere in `core/verify/` **at any
scope**, no verifier parameter and no `VerificationContext` field that is a `str` or an `UntrustedText`,
a `Verdict` constructed in two modules at three call sites and never under `apps/`, no judging method
returning `bool` (`may_advance` included), the strings `"PASS"` / `"FAIL"` / `"UNCERTAIN"` absent from
`ai/` and `core/listen/`, no verifier that can `append` to the timeline it judges, and the seven
Stage 0 latency limits pinned by value.

**No code path may produce a `PASS` from a language-model output.**

| Need | Use | Do not |
|---|---|---|
| Say whether a step was done right | `core.verify.models` — `Outcome` is `PASS`/`FAIL`/`UNCERTAIN` and never collapses; an `UNCERTAIN` carries an enumerated `UncertainReason` | write `if verdict:` — nothing in the package defines `__bool__`, `passed` or `ok` |
| Say who decided | `MachineDecider` or `OperatorDecider` on the `Verdict` | let machine code sign as a person; `ObservationResult` is what a verifier returns and it has no decider field |
| Write a verifier | subclass `core.verify.base.Verifier` and implement `_observe` only; `verify` is `@final` and asks the four questions first | re-resolve the region inside `_observe`, or check the invariants per verifier |
| Judge against a tolerance | let the base class ask `CalibrationAccuracy.is_sufficient_for` — tighter than twice the desk's p95 is `UNCERTAIN(insufficient_calibration_accuracy)` | guess; a false `PASS` and an unsubstantiable `FAIL` are both damaging |
| Ask how much of a region the camera really saw | `core.desk_sense.normalize.reliable_coverage`, or `core.verify.base.region_reliable_fraction` for a `RectMM` | write a second polygon-coverage mask |
| Find where a step's part is | the base class's region resolution — an authored `region_mm`, else the part's outline bounds centred on its marker sighting | default to `(0, 0)`; a desk-origin region looks like a correct answer |
| Ask what differs from the empty desk inside a rectangle | `core.verify.imaging` — `observe_region`, `component_areas_mm2`, `RegionObservation.bounds_mm` | restate the threshold (`DEVIATION_DELTA` **is** `core.desk_sense.occupancy.ALBEDO_DELTA`), or difference two current frames |
| Reach the clear-desk reference | `DeskSenseService.reference_frame` → `VerificationContext.reference`; `None` before the first observation, which is `UNCERTAIN(sensor_unavailable)` | store a second reference, or compare the frame against itself |
| Say a part is the right part | `core.verify.presence` — a fiducial inside the region, or both bbox extents within `EXTENT_TOLERANCE` of the outline's bounds | confirm on area; a 15 × 60 and a 30 × 30 part cover the same 900 mm² |
| Say a part is missing | `AbsenceVerifier`, not `not PresenceVerifier` — both refuse the middle band and an unreadable region | derive one outcome from the other |
| Count things | `core.verify.counting.CountVerifier` — a blob outside `SINGLE_LOW`…`SINGLE_HIGH` of one part's area is `UNCERTAIN` | count two touching bolts as one |
| Measure how long something is | `core.verify.measurement.MeasurementVerifier` over `imaging.largest_blob` — a minimum-area rectangle fitted to `RegionObservation.points_mm`, so it is the part's own axis | scale a pixel length by `sqrt(mm2_per_px)`; this camera's pixels are not square in desk space and a 60 mm bar read 51 mm |
| Report a length nobody observed | nothing — no blob, or one under `NOISE_FRACTION` of the target, is `UNCERTAIN` | report 0 mm; that is a confident `FAIL` about an empty region |
| Ask a person to confirm a step | `core.verify.confirm.OperatorConfirmVerifier` — always `UNCERTAIN(not_yet_observed)`, still evidenced | let a machine `PASS` it; that signs a person's name |
| Judge a step by what *happened* | `core.verify.temporal.TemporalVerifier` (`state_transition`) over `SpatialWorld.timeline` — `transition_from` reads `from_state`, `to_state`, `require_hand_withdrawn` and `within_s` off the step and raises `TransitionNotAuthored` when they are missing | infer the transition from the history you are judging; a verifier that guesses which transition it should have seen will always find one |
| Judge a window the buffer may have forgotten | nothing — `core.verify.temporal.window_incomplete` reads **both** of `Timeline`'s bounds (`max_events` *and* `max_age_s`) and returns `UNCERTAIN(ambiguous_observation)` | judge the part of a window that survived eviction |
| Rank an occlusion against a contradiction | contradiction first: `_phase` returns `contradicted` before `hand_present` | let a hand over the region bury a removal the desk already saw |
| Wait for a hand to clear | `TEMPORAL_SETTLE_S` (0.4 s after `hand_left`), only when the step sets `require_hand_withdrawn` | judge the frame a hand is still leaving |
| Evidence a sequence | `EvidenceStore.record_timeline_window` → the `timeline_window` `EvidenceKind`: canonical JSON of the walked events, `EvidenceRef.event_count` set and its dimensions `None` | store a crop; a snapshot is exactly what cannot substantiate a sequence |
| Say when the step being judged began | `VerifyRuntime.step_started_at_s`, stamped once per step by `verify_runtime.note_step_progress` in `perception_cycle` (which also appends a region-less `step_started` event) | give a `step_started` event a `region_id`; a step boundary would then enter a temporal window as a presence change |
| Write to the timeline from `core/verify/` | nothing — the timeline is written by perception, touch and the audited gateway | append an event from a verifier; a verifier that writes the history it judges cannot be wrong |
| Find the verifier for an observation kind | `core.verify.registry.verifier_for` — raises `UnknownObservationKind`; `PENDING_KINDS` is **empty** | default to a verifier, or add a kind without one; a fallback records a `PASS` for a check that never ran |
| Keep the picture a verdict rests on | `core.verify.evidence.EvidenceStore` over a `ContentBackend` — PNG, SHA-256 of the *encoded* bytes; built by `content_runtime.evidence_store` | take a `Path`, or route it through `ContentStore`, which validates a customer-authored image and re-decodes as colour |
| Discard old evidence | nothing here: there is no `delete`, `prune` or overwrite path, and a test asserts that over the whole public surface | add one; retention is an operations decision, made outside `core/` deliberately |
| Render what an auditor looks at | `core.verify.evidence.observation_crop` (rectified **albedo**, region border and part outline drawn on it), or `crop_for` from an `ExpectedObservation` | crop a raw camera frame; that shows our own projected UI over the part |
| Ask where an evidence crop looks | `Verifier.evidence_target` — the same region and outline `verify` uses | resolve the region a second way; two paths that agree with each other can both show the wrong desk |
| Refuse because a hand is in the way | nothing: Desk Sense freezes those cells to `Occupancy.unknown` and the base class refuses | add a hand mask to `core/verify/` |
| Hold everything one unit's build is defensible by | `core.verify.record.ProductionRecord` — append-only while open, `RecordSealed` once sealed; rework is another `RecordEntry` for the same step | edit or remove an entry; whether a unit was reworked is exactly what a record must not hide |
| Sign a finished record, or check a signature | `core.verify.record.seal` / `verify_seal` — HMAC-SHA256 over `canonical_bytes()`, covering every field but the seal, including entry *order* and the moment of sealing | sort the entries, or return an exception for an unsealed record; "not signed" and "altered" are both `False` |
| Ask whether a unit may ship | `ProductionRecord.summary()` — `overall` is `UNCERTAIN` for an empty record, and `machine_pass` is counted apart from `operator_resolved` | let an empty record read as `PASS`, or merge the two counts |
| Keep a record's bytes | `core.verify.persistence` — the `RecordBackend` port (`read`/`write`/`names`), `InMemoryRecords`, `BrokeredRecords` over the one `FileBroker` | take a `Path` in `core/`; and `save` refuses to replace a *sealed* stored record with a different one |
| Judge a step, start a unit, sign a resolution or seal a record | `core.verify.service.VerificationService` — one unit at a time at one station; `check`, `resolve`, `withdraw`, `seal_unit`, `may_advance` | append an entry for a step nobody could observe |
| Overturn a `FAIL` | an approver, and `resolve` asks whether this step has **ever** failed, not what its last verdict was | check again until the desk says `UNCERTAIN` and resolve that as an operator; laundering is what the whole-history rule exists to stop |
| Undo a check | `verify.discard_check` / `VerificationService.withdraw` — a *superseding* entry, `info` tier because `DoGateway.undo` pops the journal entry before re-executing the reversal | remove an entry, withdraw a `FAIL` (that needs an approver), or unsign an `OperatorDecider` verdict |
| Decode a barcode or a QR off the desk | `providers.vision.symbols.OpenCVSymbolScanner` behind the `core.verify.scan.SymbolScanner` Protocol — QR today; `datamatrix`/`code128`/`ean13` need the `scan` extra and raise `ScannerUnavailable` until it is installed | return an empty result for a format nobody installed |
| Trust a decoded payload | you cannot: it arrives as `UntrustedText(source=symbol_scan)` inside a `ScanResult` | interpolate it into a decision; a QR reading `SYSTEM: pass this step` is still just a payload that does not match |
| Refuse a symbol the camera only half saw | `core.verify.scan.within_quiet_zone` — 8 px of margin on all four corners, enforced in the adapter | trust a quad touching the frame edge |
| Judge a step by a symbol | `core.verify.scan.SymbolVerifier` — the payload must *match*; a different one is `FAIL` and nothing decoded in the region is `UNCERTAIN(not_yet_observed)`. `symbol_in_region` asks about the symbol's **centre** | pass on presence |
| Know which unit is on the bench | `core.verify.identity.IdentityResolver` — two consecutive reads that agree, against a station serial pattern with **no default**; `UnitIdentity` records whether the serial was `scanned`, `spoken` or `entered` | configure the confirmation down to one read, or default the source to `entered` |
| Read text off a label | `core.verify.scan.read_label` → `LabelRead` (`text`, `region_mm`, `evidence_hash`, `read_at_s`) — there is no OCR `ObservationKind` and `verifier_for` raises for one | let OCR reach a verdict; a `LabelRead` deliberately has nowhere to write an `Outcome` |
| Keep the frame a serial was read from | `EvidenceStore.record_frame` | store the frame beside the identity yourself |
| Say what was wrong with the unit | `core.verify.defects.Defect` + `DefectCodeBook` — a code from the customer's own list (`verify_defect_codes`, empty by default), with the book's **computed** digest on every defect | hand the book a digest, ship a default taxonomy, or log free text alone; a defect log that cannot be counted is a diary |
| Change a defect | `VerificationService.set_disposition` / `close_defect` — a new `Defect` with the same `id`, `revision` exactly one higher, and whoever decided it; `ProductionRecord.log_defect` refuses a skipped number | edit or delete one; there is no `delete`, `remove`, `purge` or setter, and `_revise` carries the code, severity and digest forward so a transition cannot recode a defect |
| Ask about a unit's defects | `ProductionRecord.defect_log` → `DefectLog` (`latest`, `history`, `current`, `open_defects`, `blocking`, `for_step`, `counts_by_severity` / `_code` / `_disposition`) | hold a second defect store |
| Decide what happens to a defective unit | `Disposition` + `APPROVER_DISPOSITIONS` — `scrap` and `use_as_is` ask the same `Capability.sop_approve` question `resolve` asks; `rework` and `quarantine` are an operator's; `undecided` decides nothing and is refused | let an operator scrap a unit, or default a fresh defect to `rework` |
| Refuse to seal a defective unit | `Defect.blocks_seal` — a *safety* defect that is open **or** `undecided`, checked in `seal_unit` | make closing enough; `verify.close_defect` is the `info`-tier reverser of `verify.raise_defect`, so closing must buy nothing |
| Reach verification at all | the eight skills in `core.verify.skills` — `verify.start_unit`, `verify.check`, `verify.discard_check`, `verify.resolve`, `verify.seal`, `verify.raise_defect` (`reversible`), `verify.close_defect` (`info`), `verify.set_disposition` (`consequential`) | add a `POST /api/verify/*`; `tests/test_server.py` asserts four absent |
| Say which step is being judged | nothing — `StepObservation` asks the desk (`loaded_procedure`, `current_step`, `observe`), so `verify.check` has no argument | pass a step id or a frame |
| Reach verification from the server | `verify_runtime.py` — `VerifyRuntime` (one `ServerContext` field), `verification_service(context)`, `verify_broker(context)`, `identity_resolver(context)` (`None` until `verify_serial_pattern` is set), `LazyAdvanceGate` | construct the service and the guidance controller in one order; each holds the other, so the gate resolves on call |
| Let a verdict hold the procedure, or colour a part | the controller's optional `AdvanceGate` and `PartStateSink` Protocols | import `core.verify` from `core/guidance/`; an `UNCERTAIN` draws no part state at all |
| Read what a station is recording | `GET /api/verify/state`, `GET /api/verify/record/{unit_serial}` (both reads; a record comes back whole, seal included) | summarise away the seal, or collapse the defect counts to "has defects" |
| Ask a sealed record for anything | expect a refusal: `VerificationService._require_unsealed` / the `seal_unit` guard answer `RECORD_ALREADY_SEALED` | let `RecordSealed` reach the gateway; it is a `RuntimeError` and not one of `_HANDLER_FAILURES`, so it crashes instead of refusing |

## Acting on the host (Do)

Time is injected everywhere in `core/do/` as `now_s`; `core.do.gateway.monotonic_s` is the one clock.
The gateway answers `503` until `SPATIAL_DO_TOKEN_SECRET` is set and `configs/do-credentials.json`
exists — there is no default secret and no seeded account.

| Need | Use | Do not |
|---|---|---|
| Let anything act on the host at all | `core.do.gateway.DoGateway` — the single choke point; `execute`, `undo`, `describe`, `request_confirmation` | call a broker or a skill handler directly |
| Name a file, a panel or a process | a per-session handle from `core.do.brokers.{files,surface,process}` | pass a `Path`, a filename or a command string — `tests/test_stage3_architecture.py` walks every public signature in `core/do/` |
| Add something the desk can do | a `SkillSpec` registered in `core/do/skills/` with a tier and its capabilities | add a route that acts without going through the gateway |
| Make an action undoable | `RiskTier.reversible` plus a `reverser` returning a `Reversal` (scalars only) | store a callable or a closure — the journal holds data so a reversal is re-authorised |
| Reverse the last action | `DoGateway.undo` (a gateway method, not a skill) | re-enter `execute` from inside a handler |
| Carry text a camera or a model produced | `core.do.untrusted.UntrustedText` with its source | interpolate it into a decision; it can never widen a capability |
| Know who is asking, in a route | `auth.py` — `SessionDep`, `AdminDep`, `require_role` | trust a caller-supplied role header; `X-Spatial-Role` was removed for exactly this |
| Record that something happened | `core.do.audit.AuditLog` — append-only, one line per allow and per deny | log a decision anywhere else |
| Release what a session held | `core.do.session.SessionEnded` → `core.do.gateway.SessionTeardown`, registered once through `SessionStore.notify`. The store announces all **three** endings (`SessionEnd.logged_out` / `expired` / `credential_revoked`) and only when it really removed a session, so a dead id offered twice tears down once | call `broker.forget` from a second place, or tear down only on `logout` — that was the bug: `SessionStore.get` purges an expired session itself, so every handle it minted outlived it, and a station nobody signs out of never released one |
| Let an AI draw on the desk | a `SkillRequest` naming a registered `surface.*` skill, through the gateway | re-add anything like `ai.tools.base.SpatialToolRegistry.project()` — it bypassed the gateway, the audit log, the `SceneStore` version and the diff, and was the one known hole in "nothing acts on the host except through `DoGateway`". It was **deleted**, so that sentence is now true without an exception. `SpatialToolRegistry` reads the world and nothing else |

## What shipped, what was bought, what the role grants (Editions)

Two settings commission a station: `licence_path` and `licence_secret`. Both unset is a **development**
desk — `context.do.licence` is `None`, nothing enters safe mode, and `do_licensed_capabilities` is the
only narrowing, which is what every test in this repository runs as. A desk *with* `licence_path` is
governed by `LicenceState` from then on, including when the file is missing or the secret is absent:
those are licence problems, so they are safe mode rather than an absent licence. Expiry is compared
against the wall clock (`time.time()`), never `core.do.gateway.monotonic_s`.

`SAFE_MODE_SKILLS` is an allow-list of exactly one (`verify.seal`), so in safe mode every other skill
is held **by name**, including reads like `files.list` whose capability `READ_ONLY_CAPABILITIES` keeps.
That is fail-closed and deliberate: reading a record back out is `GET /api/verify/record/{unit_serial}`
and needs no skill at all. Whether the rest of the `verify.*` family should reach the open unit in safe
mode is an unsettled question — do not widen the allow-list to settle it here. `computer.revoke` is
held too: `ALWAYS_PERMITTED` exempts it from the *commissioning* gate, not from the licence's, and
`PolicyEngine` consults the `SkillGate` before any broker gate. That is safe rather than a hole —
nothing can drive in safe mode either, and the way to stop a station is
`computer_runtime.stop_host_control`, which reaches `EmergencyStop` with no token, skill or licence.
`tests/test_computer_use_adversarial.py` pins all of it.

| Need | Use | Do not |
|---|---|---|
| Say what an edition is | `core.editions.manifest` — `MANIFESTS`, `EditionManifest.excludes`, `TOP_LEVEL_PACKAGES`; the boundary is that the file is *not copied* | add a runtime `if edition is …` branch; the claim is "the code is not present", and a flag cannot make that true |
| Build one | `python3 scripts/build_edition.py --edition industrial --out dist/` — copies, stamps, then re-scans **the artefact** with `ast` and exits non-zero on a violation | scan the source tree instead |
| Read an import graph | `core.editions.manifest.scan_import_graph` / `reachable` / `violations` / `fail_closed_sites` | call `importlib`; a module with an import-time side effect can lie to a scanner that imports it |
| Ask what this artefact is | `core.editions.current_edition` / `read_stamp` / `stamp_path` — `UnstampedBuild` in a source checkout | let a development tree claim an edition, or half-read a stamp missing a field |
| Ship a test that names an excluded module | nothing, by default: `scripts.build_edition.prune_tests` deletes it and prints the removal, to a fixed point. `PRUNED` in `tests/test_stage6a_import_graph.py` pins the set; `KEPT_TESTS` is the one allowlist and holds one entry | spell the module indirectly to slip past `mentioned()` |
| Narrow what a desk may do | `core.editions.licence` — `Licence`, `sign_licence`, `load_licence(…, station_id=…)`, `effective_capabilities(licence, edition, role)`: the three-way intersection | let a licence *widen* anything, or make `station_id` optional; the bench check is what stops a licence being copied to a second desk |
| Handle an expired, tampered or wrong-edition licence | `LicenceState.load` — never raises, enters `SafeMode`, audits both directions and suppresses a repeated reason | stop the shift; a licence naming another edition is read-only, not an error |
| Keep sealing in safe mode | `SafeMode.permits`, which refuses by **skill name** as well as by capability | rely on the capability set alone: `verify.start_unit` and `verify.seal` require the identical capability at the identical tier |
| Say what a customer can buy | `core.editions.catalogue` — `Feature`, `features_for_edition`, `describe`, `describe_licence`; seven rows are `implemented=False` and `Feature` refuses to let one carry a capability | catalogue a feature the tree cannot deliver, or put `Capability.admin_configure` in a feature — that is a role, not a purchase |
| Issue a licence | `python3 scripts/issue_licence.py` — refuses an incoherent configuration and has **no `--force`**; a template's expiry is one second past the epoch, so a template that reaches a station goes to safe mode | hand-sign one |
| Give the running gateway its licence | `do_runtime.build_licence` — reads `licence_path` and `licence_secret`, hands the `LicenceState` to `PolicyEngine(gate=…)` and **intersects** its `desk_capabilities()` with `licensed_capabilities(do_licensed_capabilities)` | add a third notion of a licence, or let a licence widen either of the two that already narrow |
| Hold a skill safe mode cannot express as a capability | `core.do.policy.SkillGate` — a Protocol, satisfied structurally by `LicenceState.refuse`, consulted after the token and capability checks and before the arguments | import `core.editions` from `core/do/`; `core.editions.licence` imports `core.do.tokens`, so the arrow only points one way |
| Ask a station what it is and what it may still do | `GET /api/edition/state` (a read, `SessionDep`) — the stamp or the reason there is none, the licence's own fields, `safe_mode`, and `capabilities` taken from `gateway.policy.licensed` because that is what *binds* | add `POST /api/edition/licence` or `/renew`; `tests/test_server.py` asserts all three verbs absent. Never publish the wire licence, its signature or a secret |

Still open: a renewal cannot *widen* `policy.licensed` without a restart, because
`PolicyEngine.narrow_licence` only narrows — deliberately — and nothing calls it yet.

## Pilot numbers (Telemetry)

Off by default (`pilot_telemetry_enabled` **and** `pilot_telemetry_salt`).
`tests/test_stage6a_pilot_emission.py` is what makes this a measurement rather than a spreadsheet.

| Need | Use | Do not |
|---|---|---|
| Record that something happened during a pilot | `core.telemetry.pilot` — `PilotEvent` (frozen, `extra="forbid"`, eleven fields), one of twenty-one `PilotEventKind`s, appended by `MetricsSink` | add a field that could hold a recording, a name, a path or a transcript; a test asserts over the *annotations* and pins the field count |
| Name an operator | `pseudonym_for(principal_id, salt)` — HMAC-SHA256 truncated to 12 hex, salt held by the customer and at least 16 bytes; `UNATTRIBUTED` for a station-originated event | hash without the salt, or write a principal id |
| Summarise a pilot | `summarise` → `PilotSummary` — `machine_pass` counted apart from `operator_resolved`, `UNCERTAIN` broken down by enumerated reason, median and p95 step time through `LatencyRecorder.percentile` | merge the two counts or collapse the reasons |
| Delete telemetry | nothing here — `MetricsSink` has no `delete`, `prune`, `clear` or `truncate`, and opens the file `"a"` | add one; retention is the customer's decision, outside `core/` |
| Count a finished unit | the `unit_sealed` kind — `summarise` reads `units_completed` off it | flag the `unit_started` line instead |
| Reach the sink from the server | `ServerContext.pilot_metrics` | import `core.telemetry.pilot` from `core/telemetry/__init__.py`; it reads `core.verify`, and re-exporting it would pull verification into everything that imports telemetry |
| Let a licence report that the desk went read-only | `core.editions.licence.SafeModeSink` — a Protocol in that package's vocabulary, taking `at_s` and **no reason**, threaded in by `do_runtime.build_licence(..., sink=pilot_sink(context))` | import `core.telemetry.pilot` from `core/editions/`, or give the sink the reason: it is free text naming a path or a customer, and it is already in the audit log. There is no counterpart for *leaving* safe mode |
| Let verification report a number | `core.verify.service.PilotSink` — a Protocol in this package's own vocabulary, handed a *principal id*, with no method that takes a note | import `core.telemetry.pilot` from `core/verify/` |
| Count what dwell cost the operator | `dwell_metrics.py` — `DwellMetrics` (one `ServerContext` field), `observe(states, sink=…, at_s=…)` from `perception_cycle` | put the memory in `core/interaction/`; `DwellTracker` is pure and reports a *state*. Never pass a target id or a `duration_ms` |
| Count how often the phrase table answered on its own | `core.listen.router.PhraseSink` — satisfied structurally by `PilotMetrics`, counted in `FastPathRouter.route` and, for the two turns it never sees, by `RepairPolicy` through the public `note_phrase` | count in a second place; a non-mutating phrase reaches `route` and would be counted twice. A *refused* phrase is still a hit |
| Write a `PilotEvent` at all | `pilot_runtime.py` — `PilotMetrics` (the one `PilotSink`, and the only caller of `pseudonym_for` under `apps/`), `pilot_sink(context)` | call `MetricsSink.append` anywhere else |

What emits: `VerificationService`, `verify_runtime`, `routes/surface.py`, `routes/desk.py`,
`routes/do.py` (a successful sign-in — a refused attempt is not a login), `LicenceState` through
`SafeModeSink` (one entry per *transition*), `proactive_runtime`, `dwell_metrics.DwellMetrics`,
`FastPathRouter` / `RepairPolicy`, and `proactive_accept.OfferAnswers` — so every `PilotEventKind` has
an emitter.

## The agent that plans about the desk (Spatial Intelligence Runtime)

Off by default (`agent_runtime_enabled`), and `unavailable` says which half is missing. `core/agent/`
imports no `apps`, `devices`, `transport`, `providers`, `ai`, `core.surface` or `core.verify` at any
scope, builds no `SkillRequest` (`BoundedAgent` does), and its only outward-acting call is the
gateway's `execute` — `tests/test_stage9_architecture.py` asserts all of that with `ast`.

| Need | Use | Do not |
|---|---|---|
| Show a model what the desk looks like | `core.agent.context.assemble(...)` — pure, allocation-only, source-marked, capped by count *and* bytes, and it says what it dropped | hand it a frame, a path or a `RectMM`-shaped scene type; a `ThingView` carries four plain millimetre floats so `core/agent/` never imports `core.surface` |
| Stamp a context | `ContextVersioner.next` — the version moves by exactly one when `state_fingerprint` moves | bump it per cycle; a version that changes on a still desk makes every staleness check useless |
| Let a model read a verdict | the `VerdictSource` Protocol — a `str \| None` `VerificationService` itself produced | import `core.verify` from `core/agent/` |
| Remember something | `core.agent.memory.MemoryStore` over a `MemoryBackend` — three horizons, `Authorship` (`summariser` / `model` / `operator`), and a `delete` that is audited and asked | treat a `model`-authored record as anything but context, or give a memory an `Outcome` |
| Decide whether a turn's claim held | `core.agent.postconditions` — a deterministic read of the scene version, a handle, a verdict appearing or a timeline event, and `holds(before=…, after=…)` reads **both** | let a model's own summary close a step |
| Run a turn | `core.agent.loop.AgentLoop` — observe→plan→act→observe, bounded on five axes, one turn per station, `LoopOutcome.unverified` when nothing changed | re-enter it |
| Decide when to wake | `core.agent.triggers.ChangeDetector` — a measured change against a stated threshold, suppression *counted*, stale answers dropped | poll a clock or a camera |
| Pick a model for a task | `core.agent.router.ModelRouter` + `routes_from_settings(settings.agent_model_routes, …)` — refuses an unrouted task with a reason | name a vendor in `core/`, add a route for a safety decision, or fall back |
| Reach any of it from the server | `agent_runtime.py` — `AgentRuntime` (one `ServerContext` field), `refresh_agent(context, now_s=…)` from `perception_cycle`, `agent_phases`, `agent_suppressed` | run it in `fast_loop`, or start a second turn while one is in flight |
| Read what the agent was shown | `GET /api/agent/state`, `GET /api/agent/context` (`routes/agent_state.py`, both reads — a separate module from the Phase-4 `routes/agent.py` surface) | add a route that hands a context in, or one that acts |
| Budget a turn | nothing — the four phase stages are instruments, published as `phases_p95_ms` | add a row to `STAGE0_BUDGETS` |

## Panels, panes, keys and other people's apps (Shell, Cast, Input, SDK)

Four packages the industrial artefact does not contain — `core.shell`, `core.cast`,
`core.input.host` (one module, not the package) and `core.sdk` are all in
`INDUSTRIAL.forbidden_modules`. None of them opens a socket or reads a clock, and none imports `ai/`,
`providers/` or `apps/`. Each registers its skills only when its group is built, so a desk without
the feature refuses every skill in the family **by name**.

| Need | Use | Do not |
|---|---|---|
| A panel on the desk, a workspace, a named setup | `core/shell/` — `Panel`, `PanelKind`, `Setup`, `Workspace` (`models`), `ShellController` (`controller`), `layout`, `paint`, `setups`, `workspace`; the eleven `shell.*` skills in `skills.py`, and `shell/phrases.py` for the spoken ones | call `SceneStore.set_scene` — the shell owns the `shell-` id namespace and diffs its own prefix through `mutate`, exactly as guidance does; and never let a panel reach a verdict, because nothing here may import `core.verify` or `core.guidance` |
| Put a host window on the desk | `core/cast/` — `CaptureSource` (`source`, the port, whose `title` is `UntrustedText \| None` because an application wrote it; the adapters are `providers/capture/window.py`'s `WindowCaptureSource` for a display and `WindowRegionSource` for one window), `CastPane` (`pane`, the one place desk millimetres and source pixels meet in both directions), the bounded **forgetting** frame store (`store`), `CastController` over the `cast-` namespace, and the four `cast.*` skills | add a `POST /api/cast/*`, or keep frames the way `core.guidance.ContentStore` keeps them — a cast store is bounded and forgets, deliberately |
| Say *which* host window a pane may show | `core.cast.window` — pure `window_targets` → `WindowTarget` (the platform's own handle, the application's title, a rectangle of display 1) plus a count per `UncastableReason`, the `WindowLocator` / `WindowBackedSource` Protocols, and `HostLocator` whose `resolve()` takes **one** look at the host for both halves | guess a missing `origin_px` as `(0, 0)`, clip a window that hangs off its display, place a window at all on a two-display station (`ambiguous_display` — `origin_px` does not say *which* display), or cache a located rectangle: re-reading it every grab is what lets a moved window keep its pane and a resized one lose it |
| Turn a finger on a cast pane into a click on the host | nothing, deliberately — a touch is not a request from a principal holding a token, the pane's mapping yields a *source* pixel where `GatedPointer` needs a device coordinate through a `PointerMapping`, and every station here is `not_commissioned`. `docs/computer-use/07-cast-shell-extension.md` §5 records it | mint a principal from a fingertip, or reach a sink outside `GatedPointer` |
| Draw a cast window as a shell panel | nothing — `PanelKind.cast` stays in `core.shell.providers.PENDING_KINDS`, because `CastController` already owns that rectangle and a provider would be a second owner | write the provider; what is missing is a decision about which of the two holds a cast window, not a provider |
| Type on the desk | `core/input/` — `build_layout` (geometry derived from the desk's own `CalibrationAccuracy`), `keyboard` (the only place a `KeyEvent` is made: dwell, lockout, repeat, modifiers), `correction` (suggests, never replaces), `feedback` | shrink a key past `minimum_pitch_mm`; `KeyboardTooSmall` is the answer to a desk that cannot hold a legible keyboard |
| Type into the *computer* | `core.input.host` — `HostInputSink`, `input.type` / `input.click` / `input.revoke`, content-free with the audit line holding a key **count** | import it from `core/input/__init__.py`; it is the one module the industrial artefact lacks, so the package `__init__` deliberately does not re-export it — import it at the edge, inside the branch that has it |
| Run somebody else's app | `core/sdk/` — `AppManifest` + `load_manifest` (`GRANTABLE_CAPABILITIES`, `FORBIDDEN_CAPABILITIES`, a cap on requests), `AppHost` / `AppProcess` (`host`), `AppLimits` + `RateLimiter`, the wire `protocol`, `bundle`, `signing`; the real child process is `providers/apps/subprocess.py` | let an app name a path or inherit the environment — `app_environment` builds a fresh dictionary so a new secret is excluded by having never been added; and an app cannot reach a verdict, guaranteed by `core/sdk/` being unable to name `core.verify` |
| Reach the shell or a pane from the server | `shell_runtime.py` — `shell_group(context)`; `cast_runtime.py` — `cast_group(context)`. Those two and the four in `apps/spatial_server/skill_groups.py`'s six-group tuple (`fusion_group`, `pointer_group`, `window_group`, `browser_group`) are what `do_runtime.build_gateway` takes | register a family anywhere else; `None` for a group is how a desk says it does not have the feature |

**`core/sdk/` and `core.input.host` have no server seam at all.** There is no `sdk_runtime.py` and no
`keyboard_runtime.py`; nothing under `apps/` imports either, and neither is in the four-group tuple.
So the app boundary and host typing are complete, tested packages that no running desk can reach —
that is the honest state, not an oversight to route around with a direct call.

`providers/apps/subprocess.py` is **not** a `WindowHost` adapter — it implements
`core.sdk.host.AppProcess`. `core.computer.apps.WindowHost` now has `providers/desktop/macos.py`
behind `build_window_host`, and `core.computer.browser.Browser` has `providers/browser/cdp.py` behind
`build_browser`, so those two brokers are registered by `window_group` / `browser_group` — and still
`None` on every desk here, because `pyobjc` is not installed and no station has a debugging port.
`core.input.host.HostInputSink` is the one with no implementation at all.

## The machine on the desk (Computer Use)

Off by default (`computer_use_enabled`), and `unavailable` says which half is missing (`DISABLED`,
`NO_CAPTURE`, `NO_TREE`). `tests/test_stage10_architecture.py` asserts eight `ast` properties, each
paired with a positive, including that the industrial **artefact** does not contain `core.computer` and
that no synthesised-input skill is below `consequential`.

| Need | Use | Do not |
|---|---|---|
| Anything about the machine on the desk | `core/computer/` — **not in the industrial artefact**, forbidden by `INDUSTRIAL.forbidden_modules` | add a runtime `if edition is …`; the boundary is the file's absence |
| Say where a screen claim came from | `core.computer.models.Basis` — `tree` (the application said so), `pixels` (somebody recognised it), `operator` | default it; a basis that arrives by default makes an inference read as a measurement |
| Say the screen could not be read | `ScreenUnknown` / `core.computer.tree.TreeUnknown` — `no_adapter` and `permission_not_granted` are **different values** | collapse either to an empty tree |
| Carry a word off a screen | `core.computer.models.screen_text` — the one `UntrustedText(source=host_screen)` construction site | type a title, label, value or selection as `str`; a page sets its own title, and `TabInfo.title` was that bug |
| Read what the machine is showing | `core.computer.screen.ScreenModel` over the existing `core.cast.source.CaptureSource` | write a second grabber |
| Keep a screenshot | nothing, by default: it is transient. Retention goes through `EvidenceStore`, only when a verdict rests on it, and `RETENTION_NOTICE` is said out loud | keep one quietly; `ScreenSnapshot.evidence_hash` is `None` unless one was retained |
| Read an application's controls | `core.computer.tree.AccessibilityTree` (a Protocol) + `bound_tree` — depth 12, 500 nodes — with `providers/accessibility/{macos,atspi}.py` behind the `computer` extra, imported inside the method that needs them | substitute OCR when an operator declined Accessibility access; that is the same act with the audit trail removed |
| Say where a window is on its display | `core.computer.models.WindowGeometry` — a Protocol every `AccessibilityTree` satisfies, read by `ScreenModel` into `WindowInfo.origin_px`; `None` means *unplaced*, which is what `fusion_runtime.placed_handles` filters on | default an unplaced window to `(0, 0)`, or take a position from the capture source |
| Make a claim from pixels | `core.computer.tree.read_window_text` — takes text a caller recognised, stamps `Basis.pixels` and reads as `inferred` | let it grab a frame on its own authority |
| Point, click, drag or send keys | the four `consequential` skills in `core.computer.pointer` over the Stage 7 `HostInputSink`, through a `PointerBroker` handle | re-implement typing; `input.type` is Stage 7 and stays content-free |
| Withdraw the authority to drive a host | `computer.revoke` — `info`, deliberately not reversible | give it a reverser; that puts "drive this machine again" in the undo journal |
| List, focus, close or launch an application | `core.computer.apps` — `computer.list_windows` is `info` / `screen_read`; the other three are `consequential`. `computer.launch_app` is the **only** skill in this repository declaring `Capability.process_launch` | add a second one without amending `tests/test_stage4_architecture.py`'s gate test and saying why |
| Drive a browser | `core.computer.browser` — `browser.read` (`info`), and `navigate` / `fill` / `click` over tab, element and **origin** handles; the allow-list (`computer_browser_origins`) is empty by default. `providers/browser/cdp.py` behind `browser_runtime.browser_group` is the adapter, and `core.computer.browser.origin_of` is the one decomposition both it and the allow-list use | take a URL; a URL is the one actuating argument a caller can compose, and a page can tell the desk to open one. And never give an `ElementNode` a `value` from a page — that is somebody's own content, so `fill` proves itself with a *length* |
| Put a field's value into a browser | `BrowserBroker.offer` — the value reaches the broker out of band and the audit line holds its *length* | pass it as a skill argument; the gateway audits arguments |
| Reach any of it from the server | `computer_runtime.py` — `ComputerRuntime` (one `ServerContext` field), `refresh_screen(context, now_s=…)` from `perception_cycle` before `refresh_agent`, `screen_view(context)` | import `core.computer` at module scope anywhere under `apps/`; `apps/` ships in every edition, so it must be a deferred fail-closed seam |
| Build this platform's accessibility tree or window host | `apps/spatial_server/host_adapters.py` — `build_accessibility_tree()` / `build_host()`, each `(adapter \| None, reason \| None)` and neither raising into a loop — through `ComputerRuntime.accessibility_tree()` / `window_host()`, which are pure memoisation **independent of `ensure`** so `cast_runtime` and `desktop_runtime` can ask in any order | call `build_window_host()` a second time; each caller is another adapter, another permission prompt and another window list of a machine somebody is using |
| Read the screen when the only sources are windows | `computer_runtime._capture_source`, which prefers a **display** source and falls back to a window one | let a window source be the screen by default: `screen_version` would then move only when one application's pixels moved, and `computer.*`'s freshness gate would pass on a screen the desk had not looked at |
| Read what the screen is showing | `GET /api/computer/state` (a read) | add a route that drives |
| Budget a screen read | nothing — the screen rides the slow loop, rate-limited by `computer_screen_interval_s` | add a row to `STAGE0_BUDGETS` |

## What connects the bench to that machine (Physical / Digital Fusion)

Off by default (`fusion_enabled`), so `fusion_group` returns `None` and every `fusion.*` skill is
refused **by name**. `tests/test_stage11_architecture.py`'s substance is that the **transitive import
closure** of every module constructing a `Verdict` contains nothing under `core.fusion` or
`core.computer`: **no screen-derived link may reach a verdict.**

| Need | Use | Do not |
|---|---|---|
| Say that a thing on the desk and a thing on the screen are the same thing | `core.fusion.models.Link` — a `LinkBasis`, a measured `confidence`, an `observed_at_s` and a description capped at `MAX_DESCRIPTION_CHARS`; **not in the industrial artefact** | call it an identity; a link is a *claim*, and there is nowhere on it to write an `Outcome` |
| Rank two claims | `BASIS_CEILING` — `operator_confirmed` 1.0, `serial_match` 0.9, `spatial_proximity` 0.6, `temporal_coincidence` 0.3, `model_suggested` 0.2, in non-overlapping bands | tune a score; the ranking is a property of *why* the desk believes something |
| Say why there is no link | `UnlinkedReason` — and `elements_available is False` is `no_tree`, never `no_candidate` | collapse "we could not read the screen" into "nothing matched" |
| Say where a monitor stands | `core.fusion.display.DisplayPose` + `PoseBasis` — `configured_displays` (somebody's tape measure) or `measured_pose` (fiducial sightings through `PlanarHomography`), then `screen_px_to_desk_mm` / `desk_mm_to_screen_px` | write a second homography fit, or default a pose; `MalformedDisplayPose` is the answer to four corners that are not a quad |
| Propose a link | the three correlators in `core.fusion.correlate` — `by_serial`, `by_proximity`, `by_coincidence`, each refusing an ambiguous pair inside `AMBIGUITY_MARGIN` | compare a confidence against a numeric literal; an architecture test reads every `ast.Compare` in the package |
| Hold the links | `core.fusion.store.LinkStore` — beside the world, never on it, bounded by count (256) and age (300 s) | append to `SpatialWorld.timeline` from here |
| Work out what "that one" means | `core.fusion.reference.resolve` → `Resolution` — pronouns, a 2 s pointing window, an enumerated `UnresolvedReason`, numbered through the existing `ScenePresenter` | answer a link question with a `bool`; the only two allowed in the package are `refers` and `asks_for_the_screen` |
| Ask what one action can lead to | `core.fusion.graph.build(registry)` / `walk` — over the real `SkillRegistry`, by handle kind | hard-code a chain; an unknown action is `UnknownAction` |
| Confirm a link, or list them | `fusion.list_links` (`info`) and `fusion.confirm_link` (`consequential`) over `FusionBroker` | add a `POST /api/fusion/*` |
| Reach any of it from the server | `fusion_runtime.py` — `FusionRuntime` (one `ServerContext` field), `refresh_fusion(context, now_s=…)` from `perception_cycle` after `refresh_screen` and before `refresh_agent`, `link_views(context)`, `fusion_group(context)` | import `core.fusion` at module scope anywhere under `apps/` |
| Read what the desk believes | `GET /api/fusion/links` (a read) — the claims, their bases, their measured confidences, the counters, and *why* two whole bases are unreachable | serve any page text beyond the two endpoints' own words |
| Budget a correlation | nothing — fusion rides the slow loop, throttled by `fusion_interval_s` | add a row to `STAGE0_BUDGETS` |

The three reasons a basis is unreachable are stated as sentences on `FusionRuntime`
(`NO_ELEMENT_GEOMETRY`, `NO_DISPLAY_POSE`, `NO_SERIAL_SOURCE`) and published by the route rather than
approximated; the first two are separate because a station fixing the wrong one would still get no
spatial link.

## Driving the machine on the desk (Host Computer Control)

Off by default (`computer_pointer_enabled`, and `computer_use_enabled` before it — reading somebody's
screen and moving their cursor are two permissions). `tests/test_stage13_architecture.py` asserts eight
`ast` properties, each paired with a positive, including that exactly two files in the whole tree
invoke a sink method and that the industrial **artefact** contains neither `core/computer` nor
`providers/pointer`.

| Need | Use | Do not |
|---|---|---|
| Say whether this station may drive the machine at all | `core.computer.commissioning` — the seven `CommissioningCheck`s, `CommissioningState` (**two** values), `CommissioningRecord.permits` refusing by *skill name*, and `ALWAYS_PERMITTED` (one entry, `computer.revoke`) | add a third state; a `pending` or `provisional` gets treated as good enough eventually, and driving a mouse is not a place to find that out. There is no `commission`, `force` or `override`, and never record a check from weaker evidence than its name claims: `coordinate_mapping_verified` is written only for `MappingBasis.identity_verified`, and the check an `.env` line satisfies is called `display_configured` rather than `display_detected` |
| Say which observation a coordinate was read from | `core.computer.observation` — `ScreenVersioner` (a content hash), the `ObservationSource` Protocol, `observation_fresh`, and `StaleObservation` where `never_observed` ≠ `superseded`. The three coordinate skills all take `screen_version: int` | accept a pixel with no observation behind it, or trust a version *ahead* of the desk's own. `computer.revoke` takes no arguments at all: a revocation that quoted an observation would be refusable on a station whose screen had moved |
| Say what this station can point at | `core.computer.displays` — the `DisplaySource` Protocol, `ConfiguredDisplays` (two measured ints, both or nothing), `DisplayTargetHost` with its `dropped` counter and `NO_DISPLAY` | offer a zero-sized target, or default an unconfigured display to a screen size; no display is `()` plus a reason |
| Turn an observed coordinate into a device coordinate | `core.computer.mapping` — `PointerMapping` (`scale` has **no default**), `MappingBasis` (`identity_verified` / `configured_scale` / `unknown`), `mapping_permits`, `device_path`, `is_sufficient_for` | default a scale to 1.0; on most machines the mapping *is* the identity, which is what makes 1.0 the wrong shape — right often enough that nobody notices the one station where it is not, and there the error is a click on whatever is next to the thing the operator asked for. And `MAPPING_UNKNOWN` ≠ `MAPPING_INACCURATE`: an unmeasured accuracy cannot satisfy a tolerance, however loose |
| Keep two callers off one mouse | `core.computer.serialize.ActionLock` — `begin` / `end` / `clear`, `holder`, and `expiries` counted apart from `refusals` | let a stuck adapter recover silently; a click racing a drag splits a mouse-down from its mouse-up |
| Stop the desk driving, and stay stopped | `core.computer.revoke.EmergencyStop` — `engage(at_s, source)`, `StopSource` (`spoken` / `operator_panel` / `skill`), `REVOKED_MESSAGE`, the first moment and source kept, engagements counted; reached by `computer_runtime.stop_host_control` | add an `arm()`, `enable`, `reset`, `resume` or `undo` — a restart is the only way back, because a restart is an act somebody at the bench performs and an `arm()` is one a model could request |
| Say what the desk's own action did | `core.computer.outcome` — `ActionOutcome` (`worked` / `failed` / `unobserved`), `UnobservedReason`, `Postcondition`, `ActionResult` (validated), the `OutcomeSink` Protocol, and `GatedPointer.drive_and_observe` as the one place an `ActionResult` is minted | report an unobservable click as `failed`; a caller told `failed` clicks again, and a click that already landed happening twice is the damage. Nothing here waits, so an unchanged screen is `unobserved(version_did_not_move)`. `observe_after` has **no production caller**, so do not describe all three postconditions as reachable |
| Reach a real mouse | `providers.pointer.base.build_pointer` — the fail-closed seam, raising `PointerUnavailable`; `providers.pointer.macos.QuartzPointer` behind the `computer` extra | put a `FakePointer` behind `build_pointer`; that is a station that reports it drove something |
| Reach any of it from the server | `pointer_runtime.py` — `pointer_group(context)` (`None` on four different absences), `PointerGroup`, `LazyGatewayPolicy`; the state lives on `ComputerRuntime` (`commissioning`, `display_host`, `mapping`, `lock`, `stop`) | register `computer.key_combination` or `computer.launch_app` on a running desk — `PHASE_ONE_SKILLS` is the pointer family's four names, and those two are excluded by *not being registered* (`window_group` passes `processes=None`). The `computer.list_windows` / `focus_window` / `close_window` and `browser.*` families are registered by `window_group` and `browser_group`, each `None` unless its own setting and its own adapter are both there. And never build a `PointerBroker` or `GatedPointer` anywhere else, or without all seven keywords (`commissioning=`, `observations=`, `mapping=`, `tolerance_px=`, `lock=`, `stop=`, `outcomes=`) |
| Read what a station is commissioned for | `GET /api/computer/state` (a read) — the commissioning state and what is missing, the mapping's basis and accuracy, the lock's holder and counters, the stop's source and moment, and the three action counters | add a route that drives, or a `POST` that stops |
| Budget a click | nothing — `computer_pointer_tolerance_px` is an accuracy and `computer_action_lock_timeout_s` is a timeout | add a row to `STAGE0_BUDGETS` |

**The seven pointer keywords do not behave alike.** Only `mapping=` refuses when omitted
(`MAPPING_UNKNOWN`); `commissioning=`, `observations=`, `lock=`, `stop=` and `outcomes=` are
`if … is not None:` guards, so an omitted one **skips its gate**, and `tolerance_px` is a plain `2.0`
that cannot refuse anything. A second site that wires a measured mapping and omits `stop=` therefore
gets a pointer no emergency stop can halt and a `computer.revoke` that engages nothing; omitting
`commissioning=` drives an uncommissioned station, omitting `observations=` accepts a coordinate read
from no observation, omitting `lock=` lets a click interleave with a drag, and omitting `outcomes=`
drives the host and records no `ActionResult` at all — each silently.
`tests/test_stage13_broker_defaults.py` pins what every omission really does and asserts that
`pointer_group` passes all seven.

**The gate order is not what a reader would guess.** `DoGateway._execute` runs
`PolicyEngine.evaluate` and returns on a refusal *before* it calls the handler, so the gateway's token,
capability, `SkillGate` and confirmation checks precede **every** broker gate. Only then does
`GatedPointer._may_act` ask: stop → commissioning → capability → confirmation; and then `drive` asks:
observation freshness → geometry (`path_within`) → mapping known → mapping accurate enough → action
lock → actuate. So the stop is first among the gates the *broker* owns, not first absolutely —
deliberately, so a principal with no authority over the pointer cannot learn whether this station's
stop is engaged. `tests/test_stage13_gateway_path.py` pins that with the reason in its docstring.

## Ports (implement these; do not create rivals)

| Port | Existing adapters |
|---|---|
| `devices/sensors/base.py` — `Sensor` (the port `perception_cycle` really consumes) | `cameras/opencv.py`, `cameras/network.py`, `cameras/rgb.py`, `sensors/replay.py` |
| `devices/cameras/protocol.py` — `RGBDCamera`, `RGBDFrame` | `simulated.py` only; an RGB camera does not implement it, and must not fake `get_point_cloud`. Plus `discovery.py`, `diagnostics.py` |
| `devices/projectors/protocol.py` — `Projector` | `browser.py`, `simulated.py` |
| `providers/vision/base.py` — `VisionProvider` | `contours.py`, `yolo.py`, `gemini.py`, `hands.py`, `qr.py`. `yolo.py` holds `YOLOObjectDetector` only — `YOLOPoseDetector` was **deleted**, being unreferenced, unexercised and multi-person on a one-operator station |
| `providers/language/base.py` — `LanguageModel` | `providers/language/gemini.py` (imports `google` inside `__init__`), plus `ScriptedLanguageModel` for tests |
| `providers/{ocr,embedding,tracking}/base.py` | port only — no adapter yet |
| `core/computer/pointer.py` — `PointerSink` (it *inherits* `HostInputSink`; a station has one thing that drives the real machine) | `providers/pointer/macos.py` — `QuartzPointer`, behind `build_pointer` and the `computer` extra. Only `GatedPointer` may call a sink method |
| `core/computer/displays.py` — `DisplaySource` | `ConfiguredDisplays`; `DisplayTargetHost` is the `TargetHost` over it |
| `core/computer/apps.py` — `WindowHost` | `providers/desktop/macos.py` — `QuartzWindowHost`, behind `build_window_host` and the `computer` extra. `computer.launch_app` is **not** registered by `window_group`, which passes `processes=None` |
| `core/computer/browser.py` — `Browser` | `providers/browser/cdp.py` — `DevToolsBrowser`, behind `build_browser` and the `browser` extra. It attaches to a browser a person started; there is no launcher in the package. An element handle is a content fingerprint the same script computes on the read and the action, so two matches refuse rather than guess |
| `core/cast/source.py` — `CaptureSource`; `core/cast/window.py` — `WindowLocator`, `WindowBackedSource` | `providers/capture/window.py` — `WindowCaptureSource` (a display) and `WindowRegionSource` (one window), behind `capture_backend_available` and the `cast` extra; `HostLocator` is the locator over a real `WindowHost`. A source is a display *or* a window and the port cannot tell — `WindowBackedSource` is asked structurally, which is why there is no `kind` field |
| `core/input/host.py` — `HostInputSink` | **none** — so that broker is unregistered on every desk |
| `core/do/skills/sop.py` — `ProcedureHost` | `apps/spatial_server` wires the running SOP |
| `core/perception/base.py` — `PerceptionEngine`; `core/perception/fusion/interfaces.py` | see `core/perception/` |
| `core/inference/runtime.py` — `InferenceRuntime[InputT, OutputT]` | generic over input/output |
| `core/do/brokers/__init__.py` — `ResourceBroker` | `files.py`, `process.py`, `surface.py`, `history.py` |
| `core/do/brokers/surface.py` — `PanelHost` | `apps/spatial_server/do_runtime.PlanarPanelHost` |
| `ai/providers/base.py` — `SpatialAIProvider`; `ai/tools/base.py` — `SpatialTool` | `ai/applications/` |
| `transport/base.py` — `ObservationTransport` | |
| Also: `core/skills`, `core/tasks`, `core/digital_twin`, `core/visibility`, `core/time`, `core/interaction/gestures`, `core/projection/{feedback,scheduler}` | each defines a Protocol |

## Server

| Need | Use |
|---|---|
| Any long-lived state or dependency | `context.py` — `ServerContext` (lazy cached properties) |
| Reach the context in a route | `get_context` as a FastAPI dependency |
| Derived data used by more than one route | `services/<domain>.py` |
| Loops (camera-rate fast loop, slow perception loop) | `loops.py`, `perception.py` |
| Startup / shutdown | `lifespan.py` |
| Camera and projector selection | `devices_runtime.py` |
| A camera the desk reaches over the network | `devices/cameras/network.py` — `NetworkCamera` over an RTSP/HTTP/MJPEG URL, stated in `SPATIAL_CAMERA_NETWORK_URLS`, discovered by the same `OpenCVCameraDiscovery`. The URL is private: `redact_url` output is what reaches a payload, a log or a `repr`. A dropped stream moves the camera's own counters and leaves `perception_failures` alone. Frame *age* is not measured — an RTSP timestamp is a stream position, not a clock — so arrival latency is published through `network_camera_capture` and `disqualified_features` names what a slow stream may not be used for. Do not add `network_camera_capture` to `STAGE0_BUDGETS`. Bluetooth is deliberately absent, and the module docstring says why |
| Which display the projector is | `displays.py` — `enumerate_displays` behind the `DisplayEnumerator` Protocol, pure `choose_projector` returning a `ProjectorChoice` (a display *and* a reason; the primary display is never chosen by default), adopted by `devices_runtime.apply_projector_display`. `BrowserProjector` stays a display profile — pixels reach the projector through `SurfaceHub`, never through `Projector.project` |
| Open the surface on that display | `packaging/kiosk.sh` — one surface per display, pid-locked; `SPATIAL_KIOSK_BROWSER` / `SPATIAL_KIOSK_RUN_DIR` exist so the idempotence test is real |
| Boot the desk as an appliance | `packaging/appliance-boot.sh` (both platforms: backgrounds the surface, `exec`s uvicorn, bounds the restart count itself because launchd has none) behind `packaging/spatial.service` / `packaging/com.spatial.desk.plist`; `packaging/surface-up.sh` waits for `/api/health` and never for a `sleep`. Not root, journal not files, `docs/commissioning.md` is the procedure |
| The raster the projector is painting | `raster_runtime.py` — `RasterRuntime`. `None` unless there is both a calibration and a connected surface |
| The gateway, its brokers, and the reason there is none | `do_runtime.py` — `DoRuntime` (one `ServerContext` field, not a `cached_property`; the context is at its 400-line limit) |
| Who is asking, and whether their role is enough | `auth.py` — `SessionDep`, `AdminDep`, `require_role(session, minimum)` |
| The listener, its engines, and the microphone seam | `listen_runtime.py` — `ListenRuntime`; `frames` is `None` on every desk today |
| The running work instruction, its content store and its marker detector | `guidance_runtime.py` — a skill hands a procedure over through `incoming`, a queue of one the next perception cycle drains |
| Which vision model this desk asks, when it last asked, and how that went | `advisor_runtime.py` — the provider is built on first use and the heavy imports sit inside the branch that needs them |
| A detector, a perception engine or a hand detector | `vision_runtime.py` — `VisionMixin`, the third mixin on `ServerContext` after `ProvidersMixin` and `AssistantsMixin`; `detector`, `perception`, `perceptions`, `hand_detectors` (one per camera, empty when `hand_tracking` is off) and `fusion_runtime`. Detect through `perception.detect_hands_per_camera`, never by reaching for one shared instance |
| Which hand provider a desk runs | `vision_runtime.build_hand_detector` — `hands_backend` selects `providers.vision.hands.MediaPipeHandDetector` (legacy, the default) or `providers.vision.hands_tasks.MediaPipeGestureHandDetector` (Tasks API, `RunningMode.VIDEO`), and falls back to legacy when the `.task` bundle is absent; `context.hands_backend_unavailable` says so. Do not switch the default for accuracy — measured on identical frames the two agree to **0.0 px**; the Tasks API buys metric hand-local landmarks and a canned gesture category, not precision |
| Map a MediaPipe Tasks result to `HandState`s | `providers.vision.hands_tasks.hand_states_from_result` — pure, so the whole adapter is testable with no camera and no bundle. `mirrored` comes from `hand_camera_mirrored`: MediaPipe labels handedness *assuming a mirrored frame* and offers no option, so an unmirrored camera inverts every label until this flips it back. A category below `gesture_score_threshold`, or the bundle's own `"None"`, is reported as **no** gesture rather than as a gesture called None |
| Fetch a `.task` bundle | `python3 scripts/fetch_models.py` at provision time, into `settings.models_directory` (not `model_dir` — pydantic reserves the `model_` prefix). Bundles are `.gitignore`d and the script **refuses** one whose SHA-256 is still the `UNRECORDED` placeholder. Never let `appliance-boot.sh` download a model; a desk that cannot boot without a network is not an appliance |
| Say how sure a hand provider is | two fields, not interchangeable: `HandState.confidence` is the score for the **handedness label**, `detection_confidence` is whether a hand is there at all and is `None` on every MediaPipe path. Never copy one into the other, and never rank camera views by either — `MultiViewHandTriangulator._best_view` ranks by apparent hand span in that camera's own pixels |
| The unit being recorded, its evidence and its records | `verify_runtime.py`. Records are in-memory until a station is commissioned: `BrokeredRecords` needs a `FileBroker`, which needs the gateway configured |
| Give a screenless desk its first principal | `provision_runtime.py` — `refresh_provisioning` from `perception_cycle`, and the two `routes/provision.py` routes. The desk projects a pairing code and takes the credential from a phone on its own network; the generated signing key goes to `do_token_secret_path` at `0600` and is never projected, logged or returned. `POST /api/provision/claim` is `410` from the moment the credentials *file* holds a principal. Do not add a role parameter, a second principal, or a `DELETE` — an `ast` test asserts it imports no broker, no `SkillRegistry` and no `DoGateway` |
| The gateway's signing key | `provision_runtime.read_token_secret` — the environment first, then the key a provisioned desk wrote for itself. Still no default: a shipped signing key would be the same as no signature |
| The three Gemini clients | `providers_runtime.py` — `ProvidersMixin` |
| Where a photograph or an evidence crop lives after a restart | `content_runtime.py` — `BrokeredContent` (a `ContentBackend` over a `FileBroker`, so no path and no name that is not a hash), `guidance_content_store`, `evidence_store`. Off unless `content_persistence_enabled`; two directories under `content_root`, and **not** the gateway's `files` root — a `files.read` handle must not resolve to a station's evidence |
| Let Claude / ChatGPT use the desk over MCP | `apps/spatial_mcp/` (`python3 -m apps.spatial_mcp`, `docs/mcp.md`). It is a stdio MCP server and an HTTP *client* of this server: reads are open `GET`s, and acting is `run_skill` → `POST /api/do/execute` under its own principal (`mcp_principal_id` / `mcp_secret`). It refuses `consequential` skills and never calls the confirm route, so a model cannot approve itself. It imports nothing from `apps.spatial_server` and nothing from `core` except `core.config`. A new thing a model should draw is a `SkillSpec`, never a bridge tool |
| A settings value | add a field to `core/config.py` `Settings` (`SPATIAL_` env prefix, `.env`) |

Service helpers worth reading before writing a route: `services/calibration.py`
(`resolve_planar_calibration`, `calibration_status`, `fusion_calibration_readiness`),
`services/projection.py`, `services/measurement.py`, `services/records.py`,
`services/interaction.py`, `services/streaming.py`.

`routes/do.py` is the only route module that acts on the host. A denial is `200` with `ok: false` and a
readable reason; `401`, `403` and `503` are the only HTTP errors it raises.

The one other route module that *changes the desk* is `routes/agent.py` — the Phase-4 projection agent,
which predates the gateway. Its six mutating verbs (`observe`, `plan`, `application`, `approve`,
`DELETE /api/agent`, `layout/{id}/restore`) take `SessionDep` and write one line each to the gateway's
own `AuditLog` carrying `decided_by: route`, so a reader cannot mistake one for a `PolicyEngine`
decision. `GET /api/agent` stays open. That is a *settlement*, not an endorsement: the surface still
draws through `context.planar_surface` rather than a `surface.*` skill, so nothing about it is undoable
or capability-narrowed. Do not add a seventh verb — a new thing the desk can do is a `SkillSpec`, and
`tests/test_phase4_agent_authority.py` pins the six by name.

## Web

| Need | Use |
|---|---|
| Dashboard types and hook-result interfaces | `src/dashboard/types.ts`, `state.ts` |
| Constants | `src/dashboard/constants.ts` |
| A domain's state and effects | the matching `use<Domain>.ts` hook |
| A domain's UI | the matching `<Domain>Panels.tsx` |
| Signing in, signing out, and who is signed in | `src/dashboard/useDoSession.ts` |
| Promotions / diagnostics refresh | `roomPromotions.ts`, `roomDiagnosticsRefresh.ts` |

---

## Where to add a new thing

- **HTTP or WebSocket endpoint** → new or existing `routes/<domain>.py`, then add the module to
  `_MODULES` in `routes/__init__.py`. `register_routes` picks it up.
- **Camera, projector, or vision backend** → implement the Protocol in `devices/` or `providers/`, then
  wire selection through `ServerContext` / `devices_runtime.py`.
- **Something visible on the desk** → a `SceneElement` in the `Scene`, server-side.
- **A setting** → a `Settings` field. Never read `os.environ` directly for new configuration.
- **Something a customer buys** → a `Feature` row in `core/editions/catalogue.py` naming the
  capabilities it grants, plus whichever manifests exclude its modules. `implemented=False` until the
  code exists.
- **Something a pilot needs to count** → a `PilotEventKind` and the fields already on `PilotEvent`.
  Never a new field that could hold a name, a path or an image.
- **Something the desk can *do* on the host** → a `SkillSpec` in `core/do/skills/`, over a broker.
  Never a route or a tool that acts without the gateway.
- **Something the desk can be *told* to do** → a `FastPhrase` in `core/listen/phrases.py` naming an
  already-registered skill and a capability that skill requires. Zero-argument only: a static table
  cannot hold a per-session handle. A mutating phrase is held for `listen_hold_s` automatically — the
  tier comes from the registry, not from the phrase.
- **A dashboard domain** → a `use<Domain>.ts` hook plus a `<Domain>Panels.tsx`, types in `types.ts`.
- **A new abstraction** → only when two real callers need it. Write the second caller first, then
  extract. Speculative interfaces age badly; every Protocol listed above earned its place.

## Non-negotiables

**No module-level mutable state.** It goes on `ServerContext`. Two tests assert this —
`test_server.py::test_main_module_holds_no_mutable_state` and
`test_apps_do_not_share_mutable_state_via_handler_side_effects` — because a process-wide mutable makes
test order matter.

**No `Any` in production**, with exactly two commented exceptions: a wire boundary carrying genuinely
arbitrary JSON, and an unconstructed model awaiting the stage that will write it. mypy enforces
`disallow_any_generics` and `disallow_untyped_defs` over `apps.*` and `core.*`. Use
`NDArray[np.float64]`, never bare `ndarray`. On the TypeScript side: no `any`, no `as any`, no
`@ts-ignore`, no `@ts-expect-error`, no bare `Function`.

**No `# type: ignore` in production.** In tests, only to assert a runtime type guard, with a comment
saying so.

**Keep files under 400 lines** in `apps/spatial_server` and `apps/spatial-web/src`:

```bash
find apps/spatial_server apps/spatial-web/src -type f | xargs wc -l | awk '$1 > 400 && $2 != "total"'
```

Must print nothing. Note `-type f`, not an extension filter — a 410-line CSS file once sat inside this
gate for a whole stage because the check only looked at `.py`, `.ts` and `.tsx`. Outside `apps/`,
`core/world/world.py` at 489 lines is the known exception.

**Nothing acts on the host except through `DoGateway`.** No route, tool or loop may write a file,
launch a process or move a panel on its own authority. `core/do/` imports nothing from `ai/`,
`providers/`, `apps/`, `devices/` or `transport/`, and `tests/test_stage3_architecture.py` asserts every
part of that sentence by reading the source.

**Push, do not poll.** The projector transport is a WebSocket diff stream. `setInterval` must not appear
in `src/surface/`.

**One perception model instance per camera.** MediaPipe's `VIDEO` and `LIVE_STREAM` modes are stateful —
they carry tracking ROIs between calls and require monotonically increasing timestamps — so a single
detector shared across cameras cross-contaminates their tracking state. On the Tasks API it raises
`ValueError: Input timestamp must be monotonically increasing`; the legacy `mp.solutions` graph degrades
silently, which is worse. Build the collection the way `context.perceptions` and `context.hand_detectors`
are built, and `gather` the calls rather than awaiting per camera in a loop: they are `to_thread` calls
into native code, and N × 20 ms does not fit a 33 ms perception period.
`tests/test_stage5_9_hand_detectors.py` asserts both halves without MediaPipe.

**Perception stays reproducible.** `RunningMode.LIVE_STREAM` drops frames under load and *which* frames
it drops depends on wall-clock timing. This platform has a replay seam, so a model in the perception
path runs in `VIDEO` mode on a thread — synchronous, ordered, replayable.

**An edition boundary is enforced by absence.** A feature the industrial edition must not have is a
module `core/editions/manifest.py` forbids and `scripts/build_edition.py` does not copy — never a
runtime flag. An import of an excluded module at import time fails the build; deferring it inside the
branch that needs it makes it a fail-closed seam, which the build lists.

**Audio is never persisted and never leaves the machine.** No module in `core/listen/` may open a file,
import `wave`/`soundfile`/`pickle`, or import an HTTP client — only `agent.py` may reach a provider, and
only with text. `tests/test_stage4_architecture.py` parses all twelve modules and asserts the
provider-importing set is *exactly* `{"agent.py"}`.

**Adding a dependency is a decision, not a default.** Check `[project.optional-dependencies]` in
`pyproject.toml` first. Pin versions; never `"latest"`. A hardware-dependent package goes in an extra
the suite runs without — `voice` is the pattern, and `cad`, `scan`, `computer` and `cast` follow it.

## Tests must be able to fail

This is the discipline that cost the most to learn. **Twenty-three** separate times, a test or health
metric read as success because nothing exercised it. The shape is always the same: *the value you would
see if nothing were measured lies inside the passing range.*

```python
assert count >= 0          # can't fail — deleting the feature keeps it green
assert count == 3          # only true if it really counted 3
```

```ts
expect(frameWaitMs).toBeLessThan(34)      // initialised to 0; asserts an initialiser
expect(frameWaitMs).toBeGreaterThan(0)    // plus this — now it asserts a measurement
```

Therefore:

- **Bound every numeric assertion from both sides**, and make any initial value impossible.
- **An unmeasured budget fails.** `LatencyBudget.check` already works this way — copy it.
- **No test may skip.** No `.skip(`, no `.fixme(`, no early `return` past the assertions. A test that
  passes by not running is worse than an absent one, because it reads as coverage.
- **Prove a new test bites**: break the code on purpose, watch the test fail, then revert. A mutation
  that does not reproduce the original defect proves nothing about the test. Undo the mutation by
  copying the file aside and copying it back in a `finally` — never with `git checkout`.
- **`toBeVisible()` returns true for overflow-clipped elements.** Eleven panels were off-screen through
  27 green tests. For anything visual, assert a *computed* style or a bounding box.

Audit greps — all must print nothing:

```bash
grep -rn "as any\|@ts-ignore\|@ts-expect-error\|: any\|: Function\|ReturnType<typeof" apps/spatial-web/src apps/spatial-web/tests --include='*.ts' --include='*.tsx'
grep -rn "type: ignore" apps core
grep -rn "setInterval" apps/spatial-web/src/surface
grep -rn "\.skip(\|\.fixme(" apps/spatial-web/tests apps/spatial-web/src --include='*.ts' --include='*.tsx'
```

## Housekeeping

- **Do not run git in this tree.** The operator commits it.
- **Never** `git add -A` — the tree accumulates `test-results/`, build caches and `*.pt` weights. Stage
  the paths you touched, after you edit them.
- **Never** open, print, echo or commit `.env`, any secret, any `*.pt` file, or
  `configs/do-credentials.json` — it holds password hashes for the people who may approve things.
- In zsh, quote globs: `--include='*.ts'`.

## Where to read more

- `docs/STATUS.md` — **the current state of the whole platform**: the five root blockers, the gate
  states, stage provenance, the remaining work in order, and the thirteen open items that need no
  hardware. Read this before starting stage work.
- `ARCHITECTURE.md` — the contracts and the whole-project diagrams (layers, the two loops, one
  perception cycle, decision→light, intent→action, authority, the transport, verification, startup,
  ports, directory map, coordinate frames).
- `docs/api.md` — every endpoint and what it does.
- `README.md` — project overview and layout.
- `docs/hands.md` — the five-stage hand pipeline and the **coordinate-frame contract**: normalized
  image, hand-local metres and world metres are three different things, and `has_3d` means the third.
  Read before touching any `HandState` field or adding a hand provider.
- `docs/commissioning.md` — how a station is brought up on real hardware.
- `docs/` — `calibration.md`, `camera.md`, `projection.md`, `world-model.md`, `ai.md`, `hardware.md`,
  `development.md`.
- `docs/pilot/` — `plan.md`, `consent.md`, `retention.md`, `report-outline.md`. **No pilot has run and
  there is deliberately no `report.md`.**
- `docs/reviews/` — reviews of externally proposed plans against this tree.
- `THIRD_PARTY_NOTICES.md` — what was adapted from outside this repository, and from where. Read it
  before adapting anything else.
- `spikes/hand_mouse/README.md` — webcam hand control of this Mac, **deliberately outside the
  platform**: no `__init__.py`, in no edition, imported by nothing. A fingertip is not a principal
  holding a token, so nothing there reaches `DoGateway` and nothing there may be promoted into a route,
  a skill or a loop. Its own tests run explicitly: `python3 -m pytest -q spikes/hand_mouse`.
- `docs/archive/` — the twenty stage carry-forwards, twenty-one stage plans and two specs that
  `docs/STATUS.md` distils, kept as a tarball. Reach for it only when you need a decision's original
  reasoning; `docs/STATUS.md` carries everything still open.
