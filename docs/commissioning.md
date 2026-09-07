# Commissioning a desk

The procedure a person follows to turn a camera, a projector and a machine into a working
desk. It is written for someone standing at the bench with no other document open.

Nothing here is optional and nothing here is a preference. Every step exists because
skipping it produces a desk that looks like it works and is wrong about the world: an
uncalibrated desk reports objects in the wrong place, an unmeasured accuracy makes every
verdict unsubstantiable, and a root-owned server is a desk that can act on the host with
no bound on what it may touch.

Stage 5.7 is the stage that makes this document possible; the items marked **open** are the
ones that still need hardware in front of them.

Sections 1–7 are the desk itself and every station needs all of them. Sections 8–11 are the
options a particular station may have bought: models on disk, a licence, control of a machine
on the bench, and a pilot's numbers. Each is **off by default**, and a station that skips one
is not a broken station.

---

## 1. Mount

- The camera looks down at the whole working area, with the desk's four corners inside the
  frame and no part of the operator's usual reach outside it. What the camera cannot see is
  `Occupancy.unknown`, and `unknown` refuses verification rather than guessing.
- The projector covers the same area. Overlap is what makes a projected panel land where
  the world model says it should.
- Both are rigid. A camera that moves is a calibration that silently expires; drift
  detection (`desk_drift_check_interval_s`) will notice, but only after the fact.
- Nothing above the desk casts a shadow across the middle of the working area — normalization
  divides the camera frame by predicted projector light, and a shadow is light the server
  believes it emitted.

## 2. Aim

- Focus the projector on the desk surface, not on the far wall.
- Set the projector to its native resolution and turn *off* any keystone or auto-fit
  correction. The desk applies its own projective warp (`core/surface/warp.py`); a second
  correction inside the projector means the homography the server solved describes a
  geometry the projector then changes.
- Turn off any ambient-light or dynamic-contrast adaptation for the same reason: the
  raster the server predicts (`core/surface/raster.py`) is what normalization divides by.

## 3. Plug in

- One display cable to the projector. The desk chooses which display is the projector by
  enumeration (`apps/spatial_server/displays.py`) and **never** picks the primary display:
  a monitor is not a projector.
- Find the index and pin it, because "the first non-primary display" changes the day
  someone plugs in a second monitor:

  ```bash
  # Linux
  xrandr --listmonitors
  # macOS
  system_profiler SPDisplaysDataType -json
  ```

  Then set `SPATIAL_PROJECTOR_DISPLAY_INDEX` in the unit's environment. One variable, two
  readers: `surface-up.sh` passes it to `kiosk.sh` as the display to open on, and the
  server reads it as `Settings.projector_display_index` when it adopts that display's
  resolution as the browser-display profile.
- One USB cable to the camera. A powered hub if the camera shares a bus with anything else
  that streams.
- A camera that cannot be cabled — a ceiling mount, a second bench — is reached over the
  network instead. State its stream in the unit's environment, comma-separated:

  ```bash
  SPATIAL_CAMERA_NETWORK_URLS='rtsp://operator:<password>@192.168.1.90:554/stream1'
  ```

  A bad scheme or a URL with no host fails at startup naming the variable, rather than at
  the first frame. The URL is redacted everywhere it is shown (`/api/devices/cameras`, the
  diagnostics payload, the journal), so the password is only ever in the unit file — keep
  that file `0600` and out of git, like the token secret. Two limits worth knowing before
  choosing a wireless camera over a cabled one: a discovered stream is **listed but not yet
  selectable** as the primary camera (there is no URL-based selection route yet, and the row
  says so), and a stream slower than 34 ms per frame disqualifies dwell selection, 100 ms
  hand tracking, 500 ms verification — the desk publishes the measured figure and refuses
  the feature rather than widening the budget. Bluetooth is not an option; there is no video
  transport there to adapt.

## 4. Install

The tree lives at `/opt/spatial` and is **read-only to the running process**. Everything
the desk writes goes to its state directory.

### The account

The desk must not run as root. This is not hygiene: the desk can write files and launch
processes on the host through `DoGateway`, and the whole point of that gateway is that
what it may do is bounded. A root process makes the bound decorative.

```bash
# Linux
sudo useradd --system --home /var/lib/spatial --shell /usr/sbin/nologin spatial
sudo usermod -aG video spatial          # the camera, and nothing else
sudo install -d -o spatial -g spatial -m 750 /var/lib/spatial
```

The `spatial` account has no password, no sudo entry, and no write access anywhere outside
`/var/lib/spatial` — `ProtectSystem=strict` in the unit enforces the last part even if the
filesystem permissions are wrong.

On macOS the same rule holds for a different reason: the surface needs a GUI session, so
the job is a **LaunchAgent** rather than a LaunchDaemon, and a LaunchAgent runs as the
logged-in user. Create a *non-administrator* `spatial` account, enable auto-login for it,
and disable the screensaver and display sleep for that account.

### The unit

```bash
# Linux
sudo install -m 644 packaging/spatial.service /etc/systemd/system/
sudo systemctl enable --now spatial
journalctl -u spatial -f

# macOS
sudo install -m 644 packaging/com.spatial.desk.plist /Library/LaunchAgents/
launchctl bootstrap gui/$(id -u spatial) /Library/LaunchAgents/com.spatial.desk.plist
```

Both run `packaging/appliance-boot.sh`, which starts the server in the foreground and
`packaging/surface-up.sh` behind it. The surface waits for `/api/health` to answer and
*then* opens the kiosk — never for a fixed number of seconds, because a cold desk takes
ten times as long to import as a warm one, and a browser opened early shows a black desk
that never retries.

Logs go to the platform's journal (`journalctl -u spatial` on Linux, the unified log via
`logger` on macOS), never to a file inside the tree.

A crash loop stops rather than continuing quietly: five starts in five minutes and the
service gives up and says so. Check the journal — a desk that reboots itself all day
otherwise reads as merely slow.

## 5. Provision

- Until a principal and a signing key both exist, every `/api/do/*` route answers `503` and
  the desk can do nothing on the host — which is the correct default, not a fault.
- **From the desk itself, with no keyboard.** An unprovisioned station projects a panel with
  a six-character pairing code on it, and nothing else: while it is unprovisioned that panel
  is the only content on the desk, because a work instruction beside a "set your password"
  panel is a phishing surface. From a phone on the same network:

  ```bash
  curl -X POST http://<desk>:8000/api/provision/claim \
    -H 'Content-Type: application/json' \
    -d '{"code": "<the code on the desk>", "principal_id": "ada", "secret": "<12+ chars>"}'
  ```

  That creates the first principal as `admin` and generates the token secret into
  `SPATIAL_DO_TOKEN_SECRET_PATH` (mode `0600`), so no installer ever has to see it. The desk
  then projects a confirmation naming the principal — never the key.
  - The station must be reachable from the phone: set `SPATIAL_HOST=0.0.0.0` in the unit
    file, or provisioning can only be done from the desk's own loopback.
  - `POST /api/provision/claim` is `410 Gone` from the moment a principal exists, and that
    is read from the credentials file, so a restart does not re-open it. Five wrong codes
    replace the projected one.
  - **The secret crosses the LAN unencrypted.** The desk speaks plain HTTP; the pairing code
    proves physical presence and the client address proves network presence, and neither is
    confidentiality. Provision on a network you control, and change the secret afterwards
    through the gateway if that is not true.
  - It is **not** dictated. No desk has a microphone, voice is off by default, and a spoken
    password is audible to the room and passes through the audio ring buffer.
- Alternatively, on a station that has a terminal: set `SPATIAL_DO_TOKEN_SECRET` and run
  `python3 -m core.do.credentials configs/do-credentials.json ada admin`. The environment
  wins over a provisioned key file, so a unit file that states a secret keeps it.
- Never print, echo or commit `configs/do-credentials.json` or the token secret: one holds
  password hashes for the people who may approve things, and the other signs both capability
  tokens and production records.
- Set the station's own values: `SPATIAL_DESK_SIZE_M`, `SPATIAL_VERIFY_SERIAL_PATTERN`
  (without it a serial can only be `entered`), and `SPATIAL_VERIFY_DEFECT_CODES` (without
  it `verify.raise_defect` refuses by name — an unconfigured station is told it has no
  code book rather than being given a default taxonomy).

## 6. Calibrate

- Intrinsics first: capture ChArUco views and save them for the primary camera.
- Then the planar calibration, camera → desk → projector. Auto-calibration
  (`core.desk_sense.autocal`) projects coded blobs and needs no printed target.
- Record the measured accuracy. A *simulated* accuracy is not an accuracy: every verifier
  refuses a tolerance tighter than twice the desk's p95 reprojection error, so this number
  is what decides which steps this station may judge at all. **Open** — this needs the
  hardware in front of it (Stage 5.7 Task 2).

## 7. Verify

Before the desk is handed over:

- `GET /api/health` answers, and the sensor and projector it names are the real ones.
- The projected surface fills the projector with no scrollbar and no white margin.
- A hand over the desk marks cells `unknown` rather than `free`.
- A known part in a known place reads as present, and the same part moved 100 mm reads as
  absent in its old region — a verifier that passes both ways is a verifier that is
  looking.
- Seal a scrap unit's record and check the signature. A record that cannot be checked is
  not a record.

### Cold boot

Power on with no keyboard and no monitor attached, and time how long until the desk is
projecting.

| Date | Machine | Seconds to first projected frame | Notes |
|---|---|---|---|
| — | — | **not yet measured** | **Open**: needs a commissioned station. The ordering is asserted by `/api/health`, so the number is a measurement of import and browser start-up, not of a guessed `sleep`. |

Record the number here when it is measured. Stage 6A's pilot needs it: it is the
difference between "the desk is broken" and "the desk is still starting".

---

## 8. Models on disk

A station that runs the MediaPipe Tasks hand backend, or the holistic body graph, needs its
`.task` bundles fetched **at provision time**:

```bash
python3 scripts/fetch_models.py
```

They land in `settings.models_directory` (`SPATIAL_MODELS_DIRECTORY`, default `models/`), are
`.gitignore`d, and the script **refuses** a bundle whose recorded SHA-256 is still the
`UNRECORDED` placeholder rather than trusting whatever the network returned.

`appliance-boot.sh` must never download a model. A desk that cannot boot without a network is
not an appliance — so if the bundle is absent, `hands_backend="tasks"` falls back to the legacy
graph and `context.hands_backend_unavailable` says so, rather than failing to start.

Do not switch the hand backend for accuracy. Measured on identical frames the two agree to
**0.0 px**; the Tasks API buys metric hand-local landmarks and a canned gesture category.

## 9. Licence

Both `SPATIAL_LICENCE_PATH` and `SPATIAL_LICENCE_SECRET` unset is a **development** desk:
nothing enters safe mode and `do_licensed_capabilities` is the only narrowing. That is what
every test in this repository runs as, and it is not a commissioned configuration.

A station with `SPATIAL_LICENCE_PATH` set is governed by its licence from then on — **including
when the file is missing or the secret is absent.** Those are licence problems, so they put the
desk into **safe mode** rather than reading as an absent licence.

```bash
SPATIAL_LICENCE_PATH=/var/lib/spatial/licence.json
SPATIAL_LICENCE_SECRET=<the signing secret for this fleet>
```

- Issue one with `python3 scripts/issue_licence.py`. It refuses an incoherent configuration and
  has **no `--force`**. A template's expiry is one second past the epoch, so a template that
  reaches a station goes straight to safe mode instead of quietly working.
- The licence names a `station_id` and the bench check is not optional — it is what stops a
  licence being copied to a second desk.
- Expiry is compared against the wall clock, so the station's clock matters.
- A licence can only ever **narrow**: the effective set is the three-way intersection of
  licence, edition and role.
- In safe mode exactly one skill still runs (`verify.seal`), refused **by name** rather than by
  capability, so a shift can finish the unit on the bench. Reading a record back out is
  `GET /api/verify/record/{unit_serial}` and needs no skill at all.
- `GET /api/edition/state` is how you check what a station is and what it may still do. There is
  no route that installs or renews a licence, and a renewal cannot *widen* what the running
  gateway permits without a restart.

Never commit the licence secret. It is the same class of file as the token secret.

## 10. Host control — the machine on the bench

Two separate permissions, in this order, because reading somebody's screen and moving their
cursor are two different acts:

```bash
SPATIAL_COMPUTER_USE_ENABLED=true            # read the screen
SPATIAL_COMPUTER_POINTER_ENABLED=true        # and drive it
SPATIAL_COMPUTER_DISPLAY_WIDTH_PX=2560       # both, or neither
SPATIAL_COMPUTER_DISPLAY_HEIGHT_PX=1440
```

```bash
pip install -e '.[computer]'
```

Then grant the operator account Accessibility access on macOS. An operator who declines it is
`permission_not_granted`, which is **not** the same value as `no_adapter`, and OCR must not be
substituted for it — that is the same act with the audit trail removed.

A station is `commissioned` only when all seven checks are recorded, and there are exactly
**two** states — there is no `pending`, no `provisional`, no `commission`, `force` or
`override`:

| Check | What it actually proves |
|---|---|
| `hardware_present` | there is a machine to drive |
| `display_configured` | two settings ints reached `ConfiguredDisplays` and it answered with a target. Nothing enumerated or measured a display — hence not `display_detected` |
| `screen_capture_verified` | a frame was really captured |
| `pointer_adapter_verified` | a real pointer adapter loaded (`PointerUnavailable` otherwise) |
| `coordinate_mapping_verified` | recorded **only** for `MappingBasis.identity_verified` — a configured scale does not earn it |
| `revocation_verified` | somebody triggered the stop and watched it hold |
| `operator_identity_configured` | there is a principal to attribute a click to |

Never record a check from weaker evidence than its name claims. That is the one way seven gates
become decorative.

**The pointer mapping has no default scale.** On most machines the mapping *is* the identity,
which is exactly what makes `1.0` the wrong shape: right often enough that nobody notices the
one station where it is not, and there the error is a click on whatever sits next to the thing
the operator asked for. `MAPPING_UNKNOWN` and `MAPPING_INACCURATE` are different refusals — an
unmeasured accuracy cannot satisfy a tolerance, however loose. `computer_pointer_tolerance_px`
is an accuracy and `computer_action_lock_timeout_s` is a timeout; neither is a latency budget.

**The emergency stop is restart-only.** `computer.revoke`, a spoken revocation or the operator
panel engages it, the first moment and source are kept, and there is no `arm`, `enable`,
`reset`, `resume` or `undo` — coming back is an act somebody at the bench performs. Show the
operator where it is before handing the desk over, and check it: `GET /api/computer/state`
reports the commissioning state and what is missing, the mapping's basis and accuracy, the
lock's holder and counters, and the stop's source and moment.

Only four pointer skills are registered on a running desk. `computer.key_combination`,
`computer.launch_app` and the `browser.*` family are excluded by *not being registered*, and
the industrial artefact contains neither `core/computer` nor `providers/pointer` at all.

## 11. Pilot telemetry

Off unless **both** are set:

```bash
SPATIAL_PILOT_TELEMETRY_ENABLED=true
SPATIAL_PILOT_TELEMETRY_SALT=<16+ bytes, held by the customer>
SPATIAL_PILOT_TELEMETRY_PATH=/var/lib/spatial/pilot-telemetry.jsonl
```

The salt is the customer's, never the vendor's: an operator is named by
`HMAC-SHA256(principal_id, salt)` truncated to 12 hex characters, and a station-originated event
is `UNATTRIBUTED`. A `PilotEvent` has eleven fields and none of them can hold a recording, a
name, a path or a transcript.

There is no delete, prune, clear or truncate — the file is opened `"a"`. Retention is the
customer's decision, made outside the code deliberately, so agree it before the pilot starts
(`docs/pilot/retention.md`) along with consent (`docs/pilot/consent.md`).

Two counts that must not be merged when the pilot is read: `machine_pass` and
`operator_resolved`. The number that matters for a proactive desk is `suggestion_accepted` over
`suggestion_made`.

Content persistence is separate and also off by default: `SPATIAL_CONTENT_PERSISTENCE_ENABLED`
plus a `content_root`. Until it is on, records are in-memory and evidence does not survive a
restart — and note that `content_root` is **not** the gateway's `files` root, because a
`files.read` handle must not resolve to a station's evidence.
