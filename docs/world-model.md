# World model

`core.world.world.SpatialWorld` is the **single owner** of everything the desk believes is on the desk
or in the room. Consumers query it; they never read a camera frame. The world model does not know
which sensor produced an observation — `observation_sources` records that a claim has a source, not
which device the reader should go back to.

`core/world/world.py` is 489 lines and is the one acknowledged exception to the 400-line rule.

## What hangs off it

| Attribute | Holds |
|---|---|
| `objects` | `ObjectRegistry` — `upsert`, `get`, `find(label)`, `all`, `mark_lost_for_sensor` |
| `surfaces` | `SurfaceRegistry` — desk and room surfaces by type |
| `bodies` | `BodyRegistry` — **one** `BodyState`, because a station has one operator |
| `timeline` | `Timeline` — what happened on the desk, and when |
| `events` | `EventBus` — what `apply_perception` emits |
| `sensor_registry`, `projector_registry` | `SensorDescriptor` / `ProjectorDescriptor` and their health |
| `relationships` | `WorldRelationship` — a `SpatialRelation` between two objects |
| room | Planes, point clouds, occupancy, meshes, safety zones, scan sessions: `rebuild_room`, `ingest_room_point_cloud`, `start_room_scan` and the `room_*` diagnostics. 23 modules under `core/room/` — look there before adding one |

Writes go through `apply_perception`, `update_hands`, `update_body`, `set_relationship` and the room
methods. There is no second store: a parallel occupancy grid, pose store or history is a bug.

## `WorldObject`

Planar first, 3D optional. `position_2d`, `rotation_2d`, `dimensions_2d`, `velocity_2d` are always
meaningful; `position_3d`, `rotation_3d` (a quaternion), `dimensions_3d`, `covariance_3d` and
`angular_velocity` are enrichment that a single RGB camera cannot earn. An object also carries
`entity_kind` (`physical` / `virtual` / `projected` / `hybrid`), `visibility`
(`visible` / `partially_visible` / `occluded` / `lost`), `state`, an optional `identity`, a
parent/children pair for hierarchy, and `surface_id` for what it is resting on.

`visibility` and `state` are separate on purpose: an object the camera has lost is not an object that
has moved.

## The timeline is bounded, and says so

`Timeline` is bounded by **both** `max_events` and `max_age_s`, holds numbers only, and has no way to
drop the window. That pair is load-bearing: `core.verify.temporal.window_incomplete` reads both bounds
and answers `UNCERTAIN(ambiguous_observation)` rather than judging the part of a window that survived
eviction. `core/history/` was removed — do not reintroduce an unbounded store.

Nothing in `core/verify/` may append to the timeline. A verifier that writes the history it judges
cannot be wrong. The writers are perception, touch, and the audited gateway.

## Three things the world holds that are not measurements

- **`core.world.understanding`** — what a *vision model* said it saw. A `PerceivedThing` carries its
  label as `UntrustedText(source=vision_model)` and a measured `reliable_fraction`; neither it nor
  `SceneUnderstanding` has anywhere to write an `Outcome`. A refusal carries no things, because "we
  could not ask" is not "nothing was there".
- **`core.world.bodies`** — `BodyState.landmarks_3d` is world metres and the pose depth behind it is an
  *estimate*. There is deliberately no metric-shape field: a guess in a field named like a measurement
  becomes a fact.
- **`core.world.advisory`** — how a model's belief is *drawn* so it cannot be read as something the
  desk measured: a dashed outline, a style that states the source, and nothing interactive, because a
  guess is not something to press. A thing the camera could not really see is dropped rather than
  drawn faintly.

## Units

The 3D world frame is **metres**; the desk surface, every `RectMM` and every verification region are
**millimetres**; a hand's shape is hand-local metres. Pixels exist in exactly one place,
`core/surface/warp.py`. `docs/hands.md` has the coordinate-frame contract and is required reading
before touching a `HandState` field — confusing those three units is the defect it exists to prevent.

## Reading it from outside

`GET /api/world` is `SpatialWorld.snapshot()`: objects, surfaces, relationships, hands, bodies, the
room, both device registries and the sensor/projector lists. `GET /api/understanding/state` is the
vision model's answer, kept deliberately separate from it. `docs/api.md` has the rest.
