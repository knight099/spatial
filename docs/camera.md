# Camera

`devices/sensors/base.py` — **`Sensor`** — is the hardware boundary, and it is the port
`perception_cycle` really consumes. Adapters: `cameras/opencv.py` (the real USB webcam),
`cameras/network.py` (an RTSP/HTTP/MJPEG stream), `cameras/rgb.py` (`SimulatedRGBCamera`) and
`sensors/replay.py` (recorded frames, which is what makes perception reproducible).

`RGBCamera` is a first-class RGB-only interface. `devices/cameras/protocol.py`'s `RGBDCamera` is an
*optional enrichment* interface, implemented by `simulated.py` alone — **an RGB camera does not
implement it and must not fake `get_point_cloud`.** A normalized `Observation` may carry RGB, depth and
point clouds independently, so a consumer asks for what it needs rather than assuming depth exists.

Vendor code stays behind the port. Nothing in `core/` imports a camera library.

## One perception model instance per camera

MediaPipe's `VIDEO` mode carries tracking ROIs between calls and requires monotonically increasing
timestamps, so feeding two cameras through one detector corrupts both cameras' tracking state. On the
Tasks API it raises `ValueError: Input timestamp must be monotonically increasing`; the legacy
`mp.solutions` graph degrades silently, which is worse.

`ServerContext` therefore holds a per-camera mapping — the way `perceptions` and `hand_detectors` are
built — and `perception_cycle` **gathers** the calls rather than awaiting one camera at a time: they
are `to_thread` calls into native code, and N × 20 ms does not fit a 33 ms perception period. Detect
through `perception.detect_hands_per_camera`, never by reaching for one shared instance.
`tests/test_stage5_9_hand_detectors.py` asserts both halves without MediaPipe installed.

**`RunningMode.LIVE_STREAM` does not belong in this pipeline.** It drops frames under load and which
frames it drops depends on wall-clock timing. This platform has a replay seam, so perception must be
reproducible: `VIDEO` mode inside a thread is synchronous, ordered and replayable.

## Framing decides whether detection is possible at all

Hand landmarking needs roughly **60–90 px of apparent hand** in frame and fails below it, and it fails
on underexposure long before it fails on motion blur. A mount, a resolution and an illumination level
are therefore perception parameters, not installation details. `docs/hands.md` has the measurements and
the coordinate-frame contract; `docs/commissioning.md` §1–2 is where the aim and the light get set.

## Two confidences, and they are not interchangeable

`HandState.confidence` is the score for the **handedness label**. `detection_confidence` is whether a
hand is there at all, and is `None` on every MediaPipe path. Never copy one into the other, and never
rank camera views by either — `MultiViewHandTriangulator._best_view` ranks by apparent hand span in
that camera's own pixels.

## More than one camera

`SPATIAL_CAMERA_DEVICE_INDEX` stays the primary camera for calibration, interaction and the dashboard
feed; `SPATIAL_CAMERA_ADDITIONAL_DEVICE_INDICES` adds more. Every camera gets its own planar
calibration sharing one `desk_id`, and an uncalibrated or mismatched-desk view stays separate rather
than being guessed into the same frame. Observations are grouped inside `SPATIAL_FUSION_MAX_SKEW_MS`.
Diagnostics: `/api/diagnostics/cameras`, `/api/diagnostics/fusion`.

Two cameras is also the *only* way a hand earns a world frame: `has_3d` means world-frame, and
`MultiViewHandTriangulator` is what writes it.

## A camera over the network

`SPATIAL_CAMERA_NETWORK_URLS` takes comma-separated stream URLs, discovered by the same
`OpenCVCameraDiscovery`. The URL is private — `redact_url` output is what reaches a payload, a log or a
`repr` — and a bad scheme or a URL with no host fails at startup naming the variable rather than at the
first frame. A dropped stream moves that camera's own counters and leaves `perception_failures` alone.

Frame *age* is deliberately not measured, because an RTSP timestamp is a stream position and not a
clock. Arrival latency is published as `network_camera_capture` and `disqualified_features` names what
a slow stream may not be used for — and `network_camera_capture` must **not** be added to
`STAGE0_BUDGETS`, which stays at seven rows.
