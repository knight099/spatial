# Spatial — system architecture

A platform for a desk that sees and projects. Cameras observe the desk, a world model holds what is
there, and a projector draws on the surface — no monitor. One RGB webcam and one projector today; the
same contracts scale to camera and projector fleets.

**The one architectural fact to read first:** *the server decides everything, the browser draws what
it is told.* The browser holds no opinion about where anything belongs. If something appears in the
wrong place, there is exactly one place to look.

This file is the contracts and the diagrams. `CLAUDE.md` is the reuse map and is **authoritative
wherever the two disagree**, because it sits next to the code. `docs/api.md` is the endpoint list.
`docs/STATUS.md` says what is built, what is open and what is blocked.

The diagrams are Mermaid, so they render in GitHub, most IDEs and any Markdown viewer with Mermaid
support; in a plain viewer they read as indented source.

## Contents

- [1. The desk at a glance](#1-the-desk-at-a-glance)
- [2. Layers, and what each owns](#2-layers-and-what-each-owns)
- [3. The two loops](#3-the-two-loops)
- [4. One perception cycle](#4-one-perception-cycle)
- [5. From a decision to light on the desk](#5-from-a-decision-to-light-on-the-desk)
- [6. From an intent to an action on the host](#6-from-an-intent-to-an-action-on-the-host)
- [7. Authority: who may call what](#7-authority-who-may-call-what)
- [8. The projector transport](#8-the-projector-transport)
- [9. What a verdict rests on](#9-what-a-verdict-rests-on)
- [10. Startup](#10-startup)
- [11. Ports](#11-ports)
- [12. Directory map](#12-directory-map)
- [13. Coordinate frames](#13-coordinate-frames)
- [14. Real-time and non-real-time](#14-real-time-and-non-real-time)
- [15. Data ownership](#15-data-ownership)
- [16. Non-negotiable rules](#16-non-negotiable-rules)

---

## 1. The desk at a glance

Every arrow that changes the desk passes through one of exactly two places: the `SceneStore` (what
light lands on the desk) or the `DoGateway` (what happens to the host). Nothing in the browser is on
either path.

```mermaid
flowchart LR
    subgraph HW["Hardware"]
        CAM["Cameras<br/>opencv · network · simulated"]
        MIC["Microphone<br/>(seam: None today)"]
        PROJ["Projector<br/>= a browser on a display"]
    end

    subgraph SRV["apps/spatial_server — decides everything"]
        LOOPS["fast_loop 60 Hz<br/>slow_loop 30 Hz"]
        WORLD["SpatialWorld<br/>objects · hands · body · timeline"]
        STORE["SceneStore<br/>versioned · diffed"]
        HUB["SurfaceHub"]
        GATE["DoGateway<br/>the one choke point"]
        ROUTES["~154 HTTP routes<br/>2 WebSockets"]
    end

    subgraph CORE["core/ — pure domain, no I/O"]
        DOMAIN["surface · desk_sense · guidance<br/>verify · listen · agent · fusion<br/>computer · proactive · editions"]
    end

    subgraph WEB["apps/spatial-web — draws what it is told"]
        DASH["Dashboard<br/>operator"]
        SURF["Surface<br/>projected"]
    end

    CAM --> LOOPS
    MIC --> LOOPS
    LOOPS --> WORLD
    LOOPS <--> DOMAIN
    WORLD --> DOMAIN
    DOMAIN --> STORE
    STORE --> HUB
    HUB -->|"/ws/surface diffs"| SURF
    SURF --> PROJ
    ROUTES -->|reads| WORLD
    ROUTES -->|"POST /api/do/execute"| GATE
    GATE --> DOMAIN
    DASH <-->|"HTTP + /ws/events"| ROUTES
    PROJ -.->|"light the camera sees"| CAM
```

The dashed arrow is the loop that makes this a *desk* rather than a display: the projector's own light
lands in the camera's frame, which is why `ProjectorNormalizer` exists and why nothing may difference
raw camera frames.

The product abstraction, stated once:

```text
sensors → observations → perception → SpatialWorld → reasoning
        → AI (may propose, never acts on its own authority)
        → SkillRequest through DoGateway  /  SceneElement in a Scene
        → projection → the physical world → back to the sensors
```

**AI must never become the spatial engine.** A model may reason about the world and propose; it
reaches the world only through the same gateway and the same scene everything else uses.

---

## 2. Layers, and what each owns

| Layer | Owns | Never contains |
|---|---|---|
| `core/` | Domain logic and models. Pure, testable, no I/O. Millimetres. | HTTP, sockets, pixels, hardware |
| `devices/` | Hardware ports and adapters (cameras, projectors, microphones, sensors) | Domain rules |
| `providers/` | External-service ports and adapters (vision, language, OCR, accessibility, capture, pointer) | Domain rules |
| `core/do/` | Who may act, on what, and the one place that decides | Anything from `ai/`, `providers/`, `apps/` |
| `ai/` | AI-facing tools, providers and applications above the world APIs | Direct hardware access |
| `transport/` | Observation transport port | |
| `apps/spatial_server/` | HTTP/WebSocket surface and composition | Domain logic worth testing on its own |
| `apps/spatial-web/src/` | The browser: operator dashboard and projector surface | Any decision about scene content |
| `tests/` | Python tests | |

**Dependencies point inward.** `core/` never imports from `apps/`. If domain code seems to need a
route, the domain type is missing, not the import.

**Millimetres in `core/`, pixels only at the edge.** The scene is described in desk millimetres.
Pixel conversion happens in exactly one place: `core/surface/warp.py`.

---

## 3. The two loops

| Loop | Rate | Owns |
|---|---|---|
| `fast_loop` | **60 Hz** | The pointer. Reads a fingertip, writes one `SceneElement`, pushes the diff. Nothing expensive may enter it |
| `slow_loop` | **30 Hz** | One `perception_cycle` per tick — everything else |

```mermaid
flowchart LR
    F(["fast_loop tick — 16 ms"]) --> TIP["TipSource.next_tip()"]
    TIP --> EL["pointer_element(tip)<br/>one SceneElement"]
    EL --> M["SceneStore.mutate"]
    M --> P["SurfaceHub push"]
    P --> B["StageTimer records<br/>the work, not the sleep"]
```

`StageTimer` wraps the *work*, not the sleep, so a budget measures the desk and not the scheduler.
`STAGE0_BUDGETS` holds **exactly seven rows**, published live at `GET /api/diagnostics/latency` and
pinned by value by several architecture tests. The count stays at seven: a slow model, a slow camera,
a slow accessibility API or a slow mouse does not make a slower desk acceptable, so those are
instruments instead of budgets.

Guidance, verification, the vision advisor, the screen model, fusion, proactive assistance and the
agent never run in `fast_loop`.

---

## 4. One perception cycle

Ordering is load-bearing: the screen is read before links are correlated, links exist before the
agent's context is assembled, and the agent runs last because it acts on what everything else
established.

```mermaid
flowchart TD
    T(["slow_loop tick — 33 ms"]) --> MIC["drain_microphone"]
    MIC --> PRV["refresh_provisioning"]
    PRV --> CAP["capture observations<br/>one frame per camera"]
    CAP --> PER{"more than<br/>one camera?"}
    PER -->|yes| FUS["fusion_runtime.process"]
    PER -->|no| SNG["perception.process"]
    FUS --> HND
    SNG --> HND["detect_hands_per_camera<br/>gather() · one detector each · VIDEO mode"]
    HND --> ASC["associate<br/>reprojection error + wrist→tip span"]
    ASC --> TRI["triangulate<br/>→ landmarks_3d, has_3d"]
    TRI --> FUSE["hand_fusion.fuse<br/>one physical hand, one id"]
    FUSE --> BODY["refresh_body<br/>holistic, decimated in the provider"]
    BODY --> W[["world.update — SpatialWorld"]]

    W --> GUI["refresh_guidance"]
    W --> SHL["refresh_shell · refresh_cast"]
    W --> UND["refresh_understanding<br/>→ draw_understanding"]
    W --> SCR["refresh_screen"]
    SCR --> FSN["refresh_fusion<br/>screen ↔ desk links"]
    GUI --> PRO
    FSN --> PRO["refresh_proactive<br/>observers → interruption budget"]
    PRO --> AGT["refresh_agent<br/>one bounded turn, at most one in flight"]

    GUI -.->|SceneStore.mutate| SC[["SceneStore"]]
    UND -.-> SC
    SHL -.-> SC
    PRO -.-> SC
    AGT -.->|SkillRequest| GW[["DoGateway"]]

    style W fill:#e7f5e9
    style SC fill:#e7f0fb
    style GW fill:#fdf0e3
```

**One perception model instance per camera.** MediaPipe's `VIDEO` and `LIVE_STREAM` modes are
stateful — they carry tracking ROIs between calls and require monotonically increasing timestamps —
so one detector shared across cameras cross-contaminates their tracking state. The calls are
`gather`ed rather than awaited per camera: they are `to_thread` calls into native code, and N × 20 ms
does not fit a 33 ms period.

**Perception stays reproducible.** `LIVE_STREAM` drops frames under load and *which* frames it drops
depends on wall-clock timing, so a model in the perception path runs in `VIDEO` mode on a thread —
synchronous, ordered, replayable.

---

## 5. From a decision to light on the desk

```mermaid
flowchart LR
    subgraph MM["millimetres — core/"]
        A["a decision<br/>guidance · pointer · understanding"] --> B["SceneElement<br/>RectMM, ElementKind"]
        B --> C["SceneStore.mutate<br/>version += 1"]
        C --> D["diff_scenes"]
    end
    D --> E["SurfaceHub"] --> F(["/ws/surface"])
    subgraph PX["pixels — the edge only"]
        F --> G["scene.ts mirror"] --> H["Renderer.tsx"]
        H --> I["css_matrix3d from<br/>the desk homography"]
        I --> J(["light on the desk"])
    end
    C -.->|"cached by version"| K["raster.rasterize<br/>what light is out there"]
    K -.-> L["desk_projector_image<br/>read-only property"]
    style MM fill:#eef6ee
    style PX fill:#eef2fb
```

To put something new on the desk, add a `SceneElement` to the `Scene` — server-side. Do not draw it
in the browser; the transport already delivers it, versioned, diffed and warp-corrected.

Reading the light back is `core.surface.raster.rasterize` through `raster_runtime`, cached by scene
version. Never read the raster back from the browser, and never claim light a kind cannot vouch for:
over-claiming invents an object, under-claiming is `unknown`.

---

## 6. From an intent to an action on the host

Four different ways to want something, one way to get it.

```mermaid
flowchart TD
    V1["a person speaks"] --> LP["ListenPipeline"]
    LP --> FR{"FastPathRouter<br/>static phrase table, 50 ms"}
    FR -->|hit| SR
    FR -->|miss| BA["BoundedAgent<br/>turns · tools · tokens · wall clock"]
    BA --> SR
    V2["a person clicks the dashboard"] --> HTTP["POST /api/do/execute"] --> SR
    V3["an agent turn wakes<br/>ChangeDetector"] --> AL["AgentLoop<br/>observe→plan→act→observe"] --> BA
    V4["a suggestion is accepted<br/>proactive_accept"] --> MINT["DeskArgumentMinter<br/>mints the handle"] --> SR

    SR["SkillRequest<br/>a registered skill name + handles"] --> GW[["DoGateway.execute"]]
    GW --> AUD["AuditLog — one line, allow or deny"]
    GW -->|allowed| BRK["broker → handle → handler"]
    BRK --> JRN["journal entry<br/>if RiskTier.reversible"]
    BRK --> POST["postconditions<br/>a deterministic read, not a model's summary"]

    style GW fill:#fdf0e3
    style SR fill:#f4f4f4
```

**Nothing acts on the host except through `DoGateway`.** No route, tool or loop may write a file,
launch a process or move a panel on its own authority.

- A resource is named by a **per-session handle**, never a `Path`, a filename or a command string.
- `RiskTier` decides whether a confirmation is asked for. A `reversible` skill supplies a `Reversal`
  of **scalars only**, so `POST /api/do/undo` re-authorises rather than replaying a closure.
- Text a camera or a model produced travels as `UntrustedText` with its source, and can never widen a
  capability.
- A capability token, the licence and the edition narrow the capability set three ways, and narrowing
  only ever goes one direction. Nothing in the chain can widen what a role already grants.
- Time is injected as `now_s` everywhere in `core/do/`; `core.do.gateway.monotonic_s` is the one
  clock. Licence expiry is the one exception and compares against the wall clock, because a process
  uptime cannot be compared with a date a vendor wrote.

**An edition boundary is enforced by absence.** A feature the industrial edition must not have is a
module `core/editions/manifest.py` forbids and `scripts/build_edition.py` does not copy — never a
runtime flag. The build re-scans **the artefact** it produced, because a build that copied the wrong
files would satisfy a source-tree scan perfectly.

---

## 7. Authority: who may call what

```mermaid
flowchart TD
    C(["A caller"]) --> Q{"What is being asked?"}

    Q -->|"read state"| R["~130 open routes<br/>GET /api/world · /api/verify/state · …"]
    R --> R2["No credential, no side effect"]

    Q -->|"change the desk's geometry<br/>or what it shows"| D["calibration · devices · room<br/>scene · workflow"]
    D --> D2["Mostly open — a station's own network.<br/>The 6 Phase-4 verbs need a session<br/>and audit as decided_by: route"]

    Q -->|"act on the host"| G["POST /api/do/execute"]
    G --> G1{"Gateway configured?"}
    G1 -->|no| E503["503 + the reason"]
    G1 -->|yes| G2{"Session valid?"}
    G2 -->|no| E401["401"]
    G2 -->|yes| G3{"Capability held?<br/>token · licence · edition · role"}
    G3 -->|no| DENY["200 ok:false + reason<br/>+ one audit line"]
    G3 -->|yes| G4{"Safe mode holds<br/>this skill by name?"}
    G4 -->|yes| DENY
    G4 -->|no| G5{"Tier needs<br/>confirmation?"}
    G5 -->|yes| CONF["POST /api/do/confirm"] --> G6
    G5 -->|no| G6["Broker resolves a handle<br/>→ handler runs"]
    G6 --> AUD["Audit line + journal entry<br/>if reversible"]
    AUD --> UNDO["POST /api/do/undo<br/>re-authorises a Reversal of scalars"]

    style DENY fill:#fff3cd
    style E401 fill:#f8d7da
    style E503 fill:#f8d7da
```

A denial from `/api/do/*` is `200` with `ok: false` and a readable reason — a refusal an operator can
read is part of the product. `401`, `403` and `503` are the only HTTP errors that module raises.

**Broker gates come after the gateway's.** `DoGateway._execute` runs `PolicyEngine.evaluate` and
returns on a refusal *before* it calls the handler, so the token, capability, `SkillGate` and
confirmation checks precede every broker gate — see `docs/STATUS.md` §6 for the pointer's own gate
order and why the station stop is not first absolutely.

---

## 8. The projector transport

`/ws/surface` is the only path pixels reach the projector by. **Push, not poll**: `setInterval` must
not appear in `src/surface/`.

```mermaid
sequenceDiagram
    participant P as Projector surface
    participant H as SurfaceHub
    participant S as SceneStore
    P->>H: connect /ws/surface
    P->>H: hello {version: 0}
    H->>P: snapshot {scene, version: 41}
    Note over S,H: a perception cycle mutates the scene
    S-->>H: version 42
    H->>P: ops {diff_scenes(41→42), server_ms}
    P->>H: ack {server_ms}
    Note right of H: client_ms − server_ms<br/>IS the ws_transport measurement
    P->>H: resync
    H->>P: snapshot {scene, version: 42}
    P--xH: drop → SurfaceHub.drops += 1
```

- **Server → client:** a snapshot (whole `Scene` + version), then `diff_scenes` operation batches,
  each stamped `server_ms`.
- **Client → server:** exactly three message kinds — `hello`, `resync`, `ack`. Anything else closes
  the socket with **1008**. `ack` is instrumentation only and can never change the scene.
- A drop moves `SurfaceHub.drops`; a reconnect with no live connection beside it is a recovery, and a
  second display beside a live one is not.

`/ws/events` is the dashboard's stream of domain events from `core/events/`.

---

## 9. What a verdict rests on

```mermaid
flowchart TD
    S(["verify.check — no arguments"]) --> ASK["StepObservation asks the desk<br/>loaded_procedure · current_step"]
    ASK --> N["ProjectorNormalizer<br/>never differences raw frames"]
    N --> Q1{"calibration accuracy<br/>sufficient for the tolerance?"}
    Q1 -->|no| U1["UNCERTAIN<br/>insufficient_calibration_accuracy"]
    Q1 -->|yes| Q2{"reliable coverage<br/>over the region?"}
    Q2 -->|no| U2["UNCERTAIN<br/>region_not_reliable"]
    Q2 -->|yes| Q3{"region resolvable?<br/>authored, or marker + outline"}
    Q3 -->|no| U3["UNCERTAIN<br/>not_yet_observed"]
    Q3 -->|yes| Q4{"clear-desk reference<br/>exists?"}
    Q4 -->|no| U4["UNCERTAIN<br/>sensor_unavailable"]
    Q4 -->|yes| OBS["_observe — the only method a<br/>verifier implements"]
    OBS --> VD["Verdict<br/>PASS · FAIL · UNCERTAIN"]
    U1 --> VD
    U2 --> VD
    U3 --> VD
    U4 --> VD
    VD --> EV["EvidenceStore<br/>crop or timeline window"]
    VD --> REC["ProductionRecord entry<br/>append-only"]
    REC --> RES{"a FAIL to overturn?"}
    RES -->|"approver only"| RSV["resolve — both the verdict<br/>and the resolution stay"]
    REC --> SEAL{"seal_unit"}
    SEAL -->|"open safety defect"| BLOCK["refused: blocks_seal"]
    SEAL -->|otherwise| HMAC["HMAC over canonical_bytes<br/>entry order included"]

    style VD fill:#e7f0fb
    style BLOCK fill:#f8d7da
```

`Outcome` never collapses to a boolean; nothing in `core/verify/` defines `__bool__`, `passed` or
`ok`. **No code path may produce a `PASS` from a language-model output**, and **no screen-derived link
may reach a verdict** — both are asserted over the transitive import closure, not written down.

---

## 10. Startup

```mermaid
flowchart TD
    A["uvicorn"] --> B["create_app()"]
    B --> C["register_routes(app)<br/>every module in routes/_MODULES"]
    B --> D["ServerContext()<br/>lazy cached properties"]
    D --> E["lifespan enter"]
    E --> F["restore_device_profiles"]
    F --> G["camera_source.start()<br/>projector.start()"]
    G --> H["start_loops(context)"]
    H --> I["task: spatial-fast-loop<br/>60 Hz"]
    H --> J["task: spatial-perception-loop<br/>30 Hz"]
    E -.->|shutdown| K["stop devices<br/>cancel + gather tasks"]
```

`ServerContext` is the composition root: cameras, projectors, providers, the `SceneStore`, the
`SurfaceHub`, and **one field per runtime** (`do`, `listen`, `guidance`, `verify`, `advisor`,
`raster`, `content`, `pilot_metrics`, `agent`, `computer`, `fusion`, `proactive`, `cast`, `shell`,
`provision`).

**No module-level mutable state anywhere** — two tests assert it, because a process-wide mutable makes
test order matter. Files in `apps/spatial_server` and `apps/spatial-web/src` stay under **400 lines**,
which is why each subsystem gets one context field and its own runtime module.

---

## 11. Ports

Implement these; do not create rivals. A second homography solver, a second latency timer, a second
way to describe a rectangle on the desk — each one is a bug that has not happened yet.

| Port | Existing adapters |
|---|---|
| `devices/sensors/base.py` — `Sensor` (what `perception_cycle` really consumes) | `cameras/opencv.py`, `cameras/network.py`, `cameras/rgb.py`, `sensors/replay.py` |
| `devices/cameras/protocol.py` — `RGBDCamera`, `RGBDFrame` | `simulated.py` only. An RGB camera does not implement it and must not fake `get_point_cloud` |
| `devices/projectors/protocol.py` — `Projector` | `browser.py`, `simulated.py` |
| `providers/vision/base.py` — `VisionProvider` | `contours.py`, `yolo.py`, `gemini.py`, `hands.py`, `hands_tasks.py`, `qr.py`, `holistic.py` |
| `providers/vision/understanding.py` — `SceneUnderstandingProvider` | `understanding_yolo`, `understanding_remote`, `understanding_gemini` |
| `providers/language/base.py` — `LanguageModel` | `gemini.py`, plus `ScriptedLanguageModel` for tests |
| `providers/{ocr,embedding,tracking}/base.py` | port only — no adapter yet |
| `core/computer/tree.py` — `AccessibilityTree` | `providers/accessibility/{macos,atspi}.py` (`computer` extra) |
| `core/computer/pointer.py` — `PointerSink` (inherits `HostInputSink`) | `providers/pointer/macos.py` behind `build_pointer` |
| `core/computer/displays.py` — `DisplaySource` | `ConfiguredDisplays`; `DisplayTargetHost` is the `TargetHost` over it |
| `core/computer/apps.py` — `WindowHost`; `core/computer/browser.py` — `Browser`; `core/input/host.py` — `HostInputSink` | **none** — so those brokers are unregistered on every desk |
| `core/cast/source.py` — `CaptureSource` | `providers/capture/window.py` (`cast` extra) |
| `core/listen/{vad,wake,stt,speak}.py` | fakes for the suite, `voice`-extra adapters behind them |
| `core/do/brokers/__init__.py` — `ResourceBroker` | `files.py`, `process.py`, `surface.py`, `history.py` |
| `core/do/brokers/surface.py` — `PanelHost` | `apps/spatial_server/do_runtime.PlanarPanelHost` |
| `core/do/skills/sop.py` — `ProcedureHost` | `apps/spatial_server` wires the running SOP |
| `core/verify/persistence.py` — `RecordBackend`; `core/guidance/content.py` — `ContentBackend` | `InMemoryRecords`, `BrokeredRecords`, `BrokeredContent` — all needing a `FileBroker` |
| `core/perception/base.py` — `PerceptionEngine`; `core/perception/fusion/interfaces.py` | see `core/perception/` |
| `core/inference/runtime.py` — `InferenceRuntime[InputT, OutputT]` | generic over input/output |
| `ai/providers/base.py` — `SpatialAIProvider`; `ai/tools/base.py` — `SpatialTool` | `ai/applications/` |
| `transport/base.py` — `ObservationTransport` | |

Also defining Protocols worth reading before writing a rival: `core/skills`, `core/tasks`,
`core/digital_twin`, `core/visibility`, `core/time`, `core/interaction/gestures`,
`core/projection/{feedback,scheduler}`.

**A new abstraction earns its place only when two real callers need it.** Write the second caller
first, then extract.

---

## 12. Directory map

The tree as it is, not as it was planned.

```text
core/                  pure domain — no I/O, millimetres
  world/               SpatialWorld: objects, surfaces, hands, bodies, timeline, understanding
  geometry/            homography, primitives, frames, transforms — all coordinate math
  surface/             Scene, SceneElement, SceneStore, diff, warp (the one px boundary), raster
  desk_sense/          occupancy, legibility, drift, normalize, autocal, placement
  perception/          observation→semantic contract, multi-view fusion
  interaction/         hands, gestures, pointing, dwell, manipulation, association
  room/                planes, point clouds, occupancy, meshes, scan sessions (23 modules)
  projection/          semantic projection UI, multi-projector, scheduler, follow
  calibration/         intrinsics, planar mappings, ChArUco, persistence
  guidance/            procedures, parts, exploded layout, markers, render, theme, content
  verify/              PASS/FAIL/UNCERTAIN, verifiers, evidence, records, defects, scan
  listen/              buffer, vad, wake, stt, speak, phrases, router, agent, repair, notice, offers
  do/                  gateway, policy, tokens, brokers, skills, audit, untrusted
  agent/               context, memory, postconditions, loop, triggers, router
  computer/            screen, tree, pointer, apps, browser, commissioning, mapping, stop, outcome
  fusion/              links, display pose, correlators, store, reference, action graph
  proactive/           notice, budget, offers, acceptance
  shell/  cast/  input/    panels and setups; cast panes; projected keyboard and host input
  editions/            manifest, licence, catalogue — the edition boundary
  telemetry/  health/  StageTimer, LatencyBudget, STAGE0_BUDGETS, metrics, pilot events
  events/              world/sensor/hand/pointer/gesture/projection taxonomy and bus
  simulation/          the virtual desk — mandatory, and the default mode
  sdk/                 the app boundary: manifest, bundle, protocol, host
  config.py            Settings (SPATIAL_ env prefix)

devices/               hardware ports and adapters — cameras, depth, lidar, microphones, projectors
providers/             external services — vision, language, ocr, capture, accessibility, pointer, apps
transport/             the observation transport port
ai/                    tools, providers, applications above the world APIs

apps/spatial_server/   routes/ · services/ · loops.py · perception.py · lifespan.py
                       context.py + one <domain>_runtime.py per subsystem
apps/spatial-web/src/  dashboard/ (hooks + panels) · surface/ (scene mirror, transport, Renderer)

packaging/             kiosk.sh, surface-up.sh, appliance-boot.sh, service units
scripts/               build_edition.py, issue_licence.py, fetch_models.py
configs/  tests/  docs/  docker/
```

---

## 13. Coordinate frames

Named frames are `CoordinateFrame`, composed by `Transform.then()`: WORLD, ROOM, SURFACE/DESK,
CAMERA, PROJECTOR, OBJECT, HAND. Never pass bare tuples between frames.

The chain V1 actually uses:

```text
camera pixel → desk millimetre → projector pixel
```

`PlanarCalibration` holds both halves; `PlanarHomography` fits, applies, inverts and composes them
and reports reprojection error and inliers. The calibration's homography takes **metres**;
`core.surface.warp.desk_mm_to_projector_matrix` is the one conversion site.

**Three units are three different things, and confusing them is the defect `docs/hands.md` exists to
prevent:** normalized image coordinates, hand-local metres (`landmarks_metric`, from one camera) and
world metres (`landmarks_3d`, which needs two calibrated cameras). `has_3d` means the third one.

---

## 14. Real-time and non-real-time

| Real-time — never depends on a model | Non-real-time — may |
|---|---|
| Capture, perception, tracking | Scene understanding (vision advisor) |
| Hand landmarking, gestures, dwell | Spoken turns that miss the phrase table |
| Pointer, drag, projection follow | The agent loop |
| Scene diffing and the surface push | Screen reads and fusion correlation |
| Verification | Proactive observation |

Real-time tracking and projection following cannot depend on an LLM. Verification is deterministic by
gate, not by convention.

---

## 15. Data ownership

| Layer | Owns |
|---|---|
| Sensors | Raw sensor data. They produce observations and nothing else |
| Perception | Detections and observations. The only observation→world boundary |
| `SpatialWorld` | Current semantic physical state, and the bounded timeline of what happened |
| `SceneStore` | The authoritative scene, its version and its diffs |
| Geometry | Coordinate transformations |
| `EventBus` | Change notifications |
| Projection | Rendering spatial output from semantic targets, never pixel coordinates |
| `DoGateway` | Who may act on the host, and the record that they did |
| AI | Reasoning and proposals. No authority |
| Applications | User-facing capabilities on top of the platform |

Raw observations do not mutate `SpatialWorld`; callers apply a `PerceptionResult` through
`apply_perception()`, which emits events. Tracking and projection-follow controllers consume world
events directly and have no AI dependency.

---

## 16. Non-negotiable rules

1. The core works with a normal RGB camera. **Depth is optional**, and adding an RGB-D camera later
   must not require rewriting the RGB pipeline.
2. No manufacturer-specific logic in `core/`. Every physical device has an adapter, and every sensor
   advertises its capabilities.
3. Coordinate transformations live only in `core/geometry/`; pixels only in `core/surface/warp.py`.
4. AI never controls camera or projector pixels, and never becomes the spatial engine.
5. Real-time tracking, gesture recognition, manipulation and projection-follow never call a model.
6. **Nothing acts on the host except through `DoGateway`.** `core/do/` imports nothing from `ai/`,
   `providers/`, `apps/`, `devices/` or `transport/`.
7. The world model is the central semantic state; events are how anything reacts to a change.
8. Simulation and recorded-data modes stay functional. Simulation is the default and needs no
   hardware.
9. **No module-level mutable state.** It goes on `ServerContext`.
10. **No `Any` in production**, with exactly two commented exceptions (a wire boundary carrying
    arbitrary JSON, and an unconstructed model awaiting the stage that will write it). No
    `# type: ignore` in production. On the TypeScript side: no `any`, no `as any`, no `@ts-ignore`,
    no `@ts-expect-error`, no bare `Function`.
11. Files under 400 lines in `apps/spatial_server` and `apps/spatial-web/src`.
12. **Push, do not poll.** `setInterval` must not appear in `src/surface/`.
13. Audio is never persisted and never leaves the machine. Only `core/listen/agent.py` may reach a
    provider, and only with text.
14. An edition boundary is enforced by a file's absence, never by a runtime flag.
15. **No code path may produce a `PASS` from a language-model output**, and no screen-derived link may
    reach a verdict.
16. **Tests must be able to fail.** Bound every numeric assertion from both sides, make any initial
    value impossible, and prove a new test bites by breaking the code on purpose and reverting. No
    test may skip. See `docs/STATUS.md` §7 for the twenty-three times this was learned the hard way.
17. Adding a dependency is a decision, not a default. Hardware-dependent packages go in an extra the
    suite runs without (`voice`, `cad`, `scan`, `computer`, `cast`).
