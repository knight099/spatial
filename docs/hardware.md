# Hardware

The V1 target is **one normal USB RGB webcam, one 1080p projector, and a Mac**. RGB-D, stereo, LiDAR,
Jetson, multiple cameras and multiple projectors are optional later capabilities, not assumptions the
code makes. Adapters are isolated behind the ports in `devices/` and `providers/`; simulation is the
supported foundation mode and is what the whole test suite runs as.

## What each piece has to be

| Piece | Requirement | Why |
|---|---|---|
| Camera | Sees all four desk corners and the operator's whole reach. Rigid. | What the camera cannot see is `Occupancy.unknown`, and `unknown` refuses verification rather than guessing. A camera that moves is a calibration that silently expires. |
| Camera | Enough resolution and light for ~60–90 px of apparent hand | Hand landmarking fails below that, and fails on underexposure long before it fails on motion blur. Framing is a perception parameter, not an installation detail. |
| Projector | Covers the same area, native resolution, keystone and auto-fit **off** | The desk applies its own projective warp (`core/surface/warp.py`); a second correction inside the projector changes the geometry the homography describes. |
| Projector | Ambient-light and dynamic-contrast adaptation off | Normalization divides the camera frame by the raster the server predicted (`core/surface/raster.py`). |
| Display wiring | One cable, and the index pinned in `SPATIAL_PROJECTOR_DISPLAY_INDEX` | `displays.py` never picks the primary display — a monitor is not a projector — and "the first non-primary display" changes the day someone plugs in a second monitor. |
| Machine | Not root, and a GUI session on macOS | The desk can write files and launch processes through `DoGateway`; a root process makes that bound decorative. The surface needs a window server, so macOS runs a LaunchAgent. |

`docs/commissioning.md` is the procedure. `docs/camera.md` and `docs/projection.md` are the two
boundaries.

## A camera that cannot be cabled

`devices/cameras/network.py` reaches an RTSP/HTTP/MJPEG stream named in
`SPATIAL_CAMERA_NETWORK_URLS`. Two limits worth knowing before choosing wireless over cabled: a
discovered stream is **listed but not yet selectable** as the primary camera, and a stream slower than
34 ms per frame disqualifies dwell selection, hand tracking and verification — the desk publishes the
measured arrival latency and refuses the feature rather than widening the budget. Frame *age* is not
measured, because an RTSP timestamp is a stream position and not a clock. Bluetooth is deliberately
absent: there is no video transport there to adapt.

## Optional hardware, and the extras behind it

Each of these is an extra the suite runs **without**, which is what keeps a missing device from being
a broken build. All of them are uninstalled on this tree.

| Extra | Hardware it needs |
|---|---|
| `hands`, `vision` | Nothing extra, but the MediaPipe `.task` bundles must be fetched with `python3 scripts/fetch_models.py` — it refuses one whose SHA-256 is still the `UNRECORDED` placeholder |
| `voice` | A microphone. `ListenRuntime.frames` is `None` on every desk, so nothing has produced an audio frame |
| `cast`, `computer` | A machine on the desk to observe and drive — plus, on macOS, an operator granting Screen Recording and Accessibility |
| `scan` | Nothing extra for QR; `datamatrix`/`code128`/`ean13` raise `ScannerUnavailable` until installed |
| `cad` | Nothing extra; part meshes are files |
| `gemini`, `database` | Credentials and a server, not hardware |

## What has never met hardware

Read `docs/STATUS.md` §1 before planning around any of it. In one line: **no calibration on this tree
has a measured accuracy, no verifier has judged a real camera frame, no pointer adapter has moved a
real mouse, no accessibility adapter has enumerated a real window, no microphone exists, and no pilot
has run.** Every one of those is a commissioning step rather than missing code — which is exactly why
a simulated number must never be recorded as a measured one.
