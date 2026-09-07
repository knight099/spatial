# Projection

`Projector` (`devices/projectors/protocol.py`) is a spatial device boundary, not a screen-coordinate
utility. Projector intrinsics, pose, surface geometry and transforms belong to the projection
subsystem; `simulated.py` records the last projection command for tests.

**Light reaches the desk through `SurfaceHub`, not through `Projector.project`.** `BrowserProjector` is
a *display profile* — it says which display and at what resolution — and the pixels themselves are
drawn by a browser page the server pushes a scene to.

## How something gets onto the desk

```text
SceneElement  →  Scene  →  SceneStore (versioned)  →  diff_scenes  →  SurfaceHub  →  /ws/surface  →  the browser draws it
```

To put something new on the desk, **add a `SceneElement` to the `Scene`, server-side.** Do not draw it
in the browser: the transport already delivers it versioned, diffed and warp-corrected. The browser
holds no opinion about where anything belongs, so if something appears in the wrong place there is
exactly one place to look.

- `core.surface.SceneStore` holds the authoritative scene and its version, and is mutated through
  `mutate` so two writers cannot clobber each other. The fast loop's `pointer` and guidance's
  `guidance-` id namespace live in the same scene.
- `core.surface.diff_scenes` / `apply_ops` compute what changed; the socket carries the ops, not the
  scene.
- `core.surface.warp.desk_mm_to_projector_matrix` converts desk millimetres to projector pixels — note
  that the calibration's homography itself takes **metres** — and `matrix3d_from_homography` /
  `css_matrix3d` turn that into the CSS transform the page applies.
- **Push, do not poll.** `setInterval` must not appear in `src/surface/`, and a grep asserts it. (The
  dashboard *does* poll; it is not the projector.)

Client side: `src/surface/scene.ts` (the mirror), `transport.ts` (the socket, with resync from
`GET /api/surface/snapshot` on a version gap) and `Renderer.tsx` (the DOM). `ARCHITECTURE.md` §8 has
the message contract and the sequence diagram.

## What the projector is actually emitting

`core.surface.raster.rasterize`, cached by scene version through `raster_runtime.py` and read as
`context.desk_projector_image`, answers "what light is on the desk right now". Desk Sense's
`ProjectorNormalizer` divides the camera frame by it — which is why keystone correction, auto-fit and
dynamic contrast must be off in the projector, and why a shadow across the desk reads as light the
server believes it emitted.

Never read the raster back from the browser, and never claim light a kind cannot vouch for:
over-claiming invents an object, under-claiming is `unknown`.

## Coordinates

V1 maps camera pixels through the calibrated desk homography to desk coordinates and then to projector
pixels. Later 3D projection uses optional world geometry through the same API. **All coordinate
conversion lives in `core/geometry/` and `core/surface/warp.py`** — detection, interaction, guidance and
AI code must not calculate a homography. `docs/calibration.md` is the chain.

## Endpoints

`GET /api/surface/snapshot` and `WS /ws/surface` are the transport. `GET /api/projection/preview.svg`
is the *dashboard's* preview of what the projector is being told to draw — not the projector's own
feed. `GET /api/scene` reports scene status and `POST /api/scene/intent` sets the drawing intent.
Multi-projector fleets choose a calibration per projector through
`PUT /api/projection/multi-projector/{projector_id}/active-calibration/{calibration_id}`.

## The Phase-3 planar surface, and what became of it

The first projected UI predates the scene transport, and parts of it are still wired:

- `PlanarProjectionRenderer` takes a `PlanarCalibration` plus `PlanarUIElement` desk bounds and
  produces a projector-resolution SVG. It is still what `GET /api/projection/preview.svg` renders, and
  it is the origin of the rule that raw projector pixels exist only inside a rendering boundary.
- `PlanarSurfaceController` holds the local state of that first projected application, including the
  Phase-4 agent's overlay elements.
- `PlanarInteractionController` converts the tracked index fingertip from normalized camera coordinates
  to camera pixels to desk metres, hit-tests rectangles deterministically, and emits `pointer.enter`,
  `pointer.leave`, `pointer.down`, `pointer.up` and `pointer.click`. A click requires a pinch start and
  release over the same target. `GET /api/interaction/status` reports recent events.
- The **Phase-4 projection agent** (`routes/agent.py`) still draws through `context.planar_surface`
  rather than a `surface.*` skill, which is why nothing it draws is undoable or capability-narrowed.
  Its six mutating verbs are pinned by name in `tests/test_phase4_agent_authority.py`; do not add a
  seventh. A new thing the desk can do is a `SkillSpec`.

The 10 Hz full-SVG projector page that Phase 3 opened is **gone** — it was replaced by the diff stream
above, which is what the three latency budgets `ws_transport`, `browser_update` and `projector_update`
measure.

## Safety and lifecycle

A projected surface is laid out relative to the **calibrated desk bounds**, never against an assumed
desk origin or size. Starting a new ChArUco session invalidates the active planar mapping and clears
pointer, surface and validation state; starting a validation run resets those too, so its counts cannot
inherit a previous run. Before a persisted mapping is activated the server checks it belongs to the
active camera and, when intrinsics exist, that the current capture resolution matches the calibrated
one — recalibrate rather than reuse after changing camera or resolution.

## Physical validation

Still **open**: `docs/STATUS.md` §1 B1. Alignment and display latency require looking at the projected
desk, and no station here has one. `docs/commissioning.md` §7 is the checklist, and the honest limit is
that a green interaction run proves signal processing and event flow — not that the light lands where
the world model says it does.
