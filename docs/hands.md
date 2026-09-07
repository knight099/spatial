# Hands

The hand pipeline is five stages across five modules. This document is the map, and the coordinate-frame contract at the end is the part most easily broken.

## The chain

| Stage | Module | What it produces |
|---|---|---|
| 1. Time-align | `core.perception.fusion.multicam.MultiCameraSynchronizer` | frames grouped within `fusion_max_skew_ms`, per-camera clock offsets applied |
| 2. Detect | `providers/vision/hands.py` | 21 normalized 2D landmarks per hand, **per camera**, no 3D |
| 3. Associate | `core.interaction.hand_association.MultiViewHandAssociator` | "these two observations are the same physical hand" |
| 4. Triangulate | `core.interaction.hand_triangulation.MultiViewHandTriangulator` over `core.perception.fusion.triangulation.MultiViewTriangulator` | all 21 joints in the shared world frame, by SVD/DLT |
| 5. Fuse and track | `core.perception.fusion.multicam.MultiCameraHandFusion` | duplicates averaged, stable `fused_hand_NNN` identity across frames |

The loop that drives all of it is `perception_cycle` in `apps/spatial_server/perception.py`; the fast loop never calls a detector.

## Coordinate frames — the contract

Three different metres appear in this pipeline and they are not interchangeable.

| Field | Frame | Units | Written by |
|---|---|---|---|
| `landmarks_2d`, `palm_position_2d` | normalized image, per camera | 0–1 of width/height | the detector |
| `landmarks_metric` *(not built yet — Stage 5.9 Task 3)* | **hand-local** — origin at the hand's geometric centre, axes aligned to the camera | metres | MediaPipe `hand_world_landmarks` |
| `landmarks_3d`, `wrist_position_3d`, `palm_position_3d` | **shared world frame** | metres | triangulation only |

**`has_3d` means world-frame.** It is what ray-casting, hit-testing and `ThreeDInteractionRuntime` gate on, and a hand-local coordinate reaching them is not a visible failure — it is a plausible-looking wrong answer somewhere near the origin. So:

- Never write `landmarks_metric` into `landmarks_3d`. A single camera cannot produce a world-frame skeleton, and a provider that appears to is lying.
- `landmarks_metric` is for scale-invariant *shape* questions: pinch aperture in millimetres, a wrist→fingertip direction, a rotation-invariant descriptor for matching one camera's hand against another's.
- `landmarks_3d` is for *position* questions: where on the desk, which object, which ray.

A single camera can answer every shape question and no position question. That is the whole distinction.

**As shipped today, a single camera answers neither**: `providers/vision/hands.py` emits 2D only, so
`PointRecognizer` returns nothing, `PinchRecognizer` falls back to normalized-image distance, and
`ThreeDInteractionRuntime` never runs. Closing that is Stage 5.9's first substantive task.

## What association actually decides

Stage 3 is the interesting one, because "the same hand from two angles" is not something either camera can know by itself. Cues available, cheapest first:

- **Handedness label.** Free, but MediaPipe assigns it *assuming a mirrored (selfie) image*. A camera that is not mirrored inverts it, and two cameras mounted differently disagree — which cross-pairs left-with-right and triangulates a phantom hand between the two real ones. Handedness belongs in a cost function as one weighted term, never as the sole hard filter.
- **Epipolar distance.** Is the wrist in camera B near the epipolar line induced by camera A? Needs only the projection matrices, which `MultiViewTriangulator._projection_matrix` already builds.
- **Reprojection error.** Triangulate the candidate pair, project the result back into both views, and reject the pairing if it lands far from either observation. This is the check that makes a wrong association *fail* rather than quietly succeed.
- **Metric span.** An adult hand is roughly 0.14–0.24 m wrist-to-fingertip. A triangulated skeleton outside that is not a hand, and the check costs one comparison.
- **Shape distance** between two views' `landmarks_metric` — rotation-invariant, so the same physical hand matches from any angle while a different person's same-handed hand does not.
- **Gesture agreement.** Two views of one hand should classify alike; disagreement means occlusion or a bad pairing.

For more than one person at the desk, hands should be scoped to a **person** before being matched to each other: torso landmarks are large, slow and rarely occluded, so triangulating a torso is far more reliable than matching fingers, and it turns a global matching problem into a per-person one.

## How a hand becomes projected light

Two routes, and they are not equally good.

**Planar (single camera).** `PlanarInteractionController.update` takes one camera's hands, reads `landmarks_2d["index_tip"]`, and pushes it through `PlanarCalibration.camera_to_desk()` — a homography — to desk millimetres, which the projection chain warps to projector pixels. Pinch is decided by `_is_pinching` on normalized 2D distance.

**World-frame (two or more calibrated cameras).** A fused fingertip already in world metres projects onto the known desk plane directly, with no dependence on which camera can currently see the hand.

The second is strictly better where it is available — it survives one camera being occluded by the user's own arm, and it does not jump when a hand leaves one camera's field of view — but the planar route is the one wired to the projector today. Treat the homography as the single-camera special case of the world-frame path, not as a separate mechanism.

## Traps

- **One detector instance per camera.** MediaPipe `VIDEO`/`LIVE_STREAM` modes are stateful: they carry tracking ROIs between calls and require monotonically increasing timestamps. Interleaving two cameras through one instance corrupts both cameras' tracking, and on the Tasks API it raises `ValueError: Input timestamp must be monotonically increasing`. The legacy `mp.solutions` graph degrades silently instead, which is harder to notice. Build the collection the way `ServerContext.perceptions` is built.
- **Detection is not free and does not parallelize by itself.** Awaiting per camera in a loop costs N × ~20 ms against a 33 ms perception period. The calls are `to_thread` into native code, so gather them.
- **`confidence` is not one thing.** Handedness score, hand-presence score and gesture score are three different numbers, and `MultiViewHandTriangulator` picks its reference view by `confidence` — so what is written there changes which view wins.
- **A fixed normalized threshold is a moving physical threshold.** Anything compared in 0–1 image units — pinch distance especially — changes meaning as the hand moves toward or away from the camera. Use metres where metres are available.
- **`RunningMode.LIVE_STREAM` does not belong in this pipeline.** It drops frames under load, and which frames it drops depends on wall-clock timing. This platform has a replay seam; perception must be reproducible. `VIDEO` mode inside a thread is synchronous, ordered and replayable.

## Where to read more

- `docs/STATUS.md` — what is still open in the hand pipeline, and why item 6 needs a bench
- `docs/archive/superpowers-2026-09-06.tar.gz`, `plans/2026-09-03-stage-5.9-hand-tracking-tasks-api.md` — the measured latency and detection-threshold numbers, the defect list with file and line, and the migration to the MediaPipe Tasks API
- `docs/calibration.md` — the camera → desk → projector chain the planar route depends on
- `docs/camera.md` — the sensor boundary
