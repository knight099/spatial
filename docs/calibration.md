# Calibration

Two mappings, in one chain:

```text
camera pixel  →  desk coordinate  →  projector pixel
```

`PlanarCalibrationService` derives validated homographies from corresponding points and records RMS
reprojection error; `PlanarCalibrationRepository` persists the record as JSON under
`configs/calibration/`. `PlanarHomography` (`core.geometry.homography`) is the **one** solver — fit,
apply, invert, compose, reprojection error, inliers. A second `cv2.findHomography` call anywhere in
this tree is a bug, and so is a per-package px→mm helper: many pixels go through
`PlanarHomography.apply_many` behind `calibration.camera_to_desk()`.

All coordinate conversion lives in `core/geometry/` and `core/surface/warp.py`. Detection, interaction,
guidance and AI code must not calculate a homography. Note the units seam: the calibration's homography
takes **metres**, while the scene and every verification region are **millimetres**.

## The accuracy is the point

`CalibrationAccuracy` carries `rms_mm`, `p95_mm`, `inlier_count` and `sample_count`, and
`is_sufficient_for(tolerance_mm)` answers `tolerance_mm >= p95_mm * 2.0`. Every Stage 5.5 verifier
consults it through the base class: **a tolerance tighter than twice the desk's p95 is
`UNCERTAIN(insufficient_calibration_accuracy)`, not a `FAIL`.** A false `PASS` and an unsubstantiable
`FAIL` are both damaging, so the desk refuses to judge what it cannot measure well enough.

**This is the repository's largest open item** (`docs/STATUS.md` §1 B1). No calibration here has a
*measured* accuracy, so every tolerance decision in the tree currently consults a simulated p95. It
needs a bench and nothing else. When it runs, record: blob decode rate, inlier count, held-out
reprojection p50/p95 in millimetres, wall-clock to converge, the spread over three runs, and one
presence verdict with its evidence hash and measured reliable fraction.

Do not record a simulated number as a measured one. That is the single failure this whole gate exists
to prevent.

## Auto-calibration — the path a station actually uses

`core.desk_sense.autocal.AutoCalibrator`: the projector shows a coded blob sequence, the camera
watches, decoded blobs give projector-pixel ↔ camera-pixel correspondences, and RANSAC turns those into
the same two homographies through `PlanarCalibrationService`. **No printed board.** Accuracy is measured
on held-out inliers and published rather than assumed.

`POST /api/desk/calibrate` runs it. `POST /api/desk/scale` gives the desk its physical size.
`GET /api/desk/state` reports occupancy, legibility and calibration drift — and drift is why the camera
and projector have to be rigid: a camera that moves is a calibration that silently expires, and
`desk_drift_check_interval_s` notices only after the fact.

## Camera intrinsics with a ChArUco board

`CharucoCameraCalibrator`, when you want intrinsics rather than the planar chain:

1. **Print-ready board** in the dashboard's Camera Calibration panel. Print at **Actual Size / 100%**,
   never "Fit to page" — the SVG is exactly 200 × 280 mm with 40 mm squares. **Phone board** shows one
   on another device for a detection-only test.
2. **Start session.** The camera panel switches to ChArUco preview: green marker outlines and orange
   corner points are what the detector sees, with the marker and corner count in the caption.
3. Present the board sharply at **eight or more** distinct angles and distances, selecting **Capture
   view** after each. Near-identical frames are rejected. Keep every board edge in frame with a margin.
4. **Save intrinsics.** The dashboard reports RMS reprojection error.

## Projector correspondences by hand

The manual alternative to auto-calibration, when a projector is present:

1. Open **Open projector target** on the projector display, full screen. The SVG labels its own
   projector-pixel coordinates.
2. For four or more well-spread points, record the matching camera pixel, the desk position in metres,
   and the labelled projector pixel.
3. Paste those equal-length arrays into **Planar Calibration** and save.

`POST /api/calibration/planar` reloads saved intrinsics, applies RANSAC to reject outliers, reports
inlier count and RMS reprojection error, and persists the `PlanarCalibration`.

## More than one camera, and extrinsics

Calibrate the primary camera first, then each additional camera against the **same `desk_id`**, sending
its `camera_id` with the calibration. Detections are mapped into that shared desk frame before fusion;
an uncalibrated or mismatched-desk view stays separate rather than being guessed together. Inspect the
mapping at `/api/calibration/planar/cameras`.

For non-planar work, `CameraExtrinsics` (camera → common-world rigid transforms) and
`MultiViewTriangulator` exist and stay outside the live object loop until a physical extrinsic capture
is validated. To capture a pose, fix one printed ChArUco board in the desired world position, save
intrinsics for every camera, then call `POST /api/calibration/extrinsics/charuco` once per camera with
its `camera_id` and the same `world_frame`. **Do not move the board between cameras**; recapture every
pose after moving it. Saved intrinsics and extrinsics reload at startup, which makes a restarted server
ready to *inspect* pose health — it does not replace a fresh physical validation after any move.

## Lifecycle rules that prevent a wrong answer

- Starting a new ChArUco session invalidates the active planar mapping and clears pointer, surface and
  validation state.
- Before activating a persisted mapping the server checks it belongs to the active camera and, when
  intrinsics exist, that the capture resolution matches the calibrated one.
- Recalibrate rather than reuse after changing camera or resolution.
- Only mappings sharing the restored primary camera's `desk_id` are activated for fusion; others stay
  persisted but unmixed.

`docs/commissioning.md` §6 is the bench procedure. `docs/projection.md` is what happens downstream of
the chain.
