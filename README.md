# Spatial

Spatial is a sensor-agnostic, multi-sensor, multi-camera, multi-projector platform for deterministic spatial computing. V1 uses one RGB webcam, one projector, and a Mac; the same contracts scale to RGB camera fleets plus optional RGB-D, stereo, LiDAR, hands, objects, room models, and projector fleets. AI sits above the SpatialWorld APIs.

## Foundation status

The foundation includes the typed `SpatialWorld`, sensor/projector registries, capability-based normalized observations, replay seam, perception/fusion contracts, interaction engine, semantic projection/UI models, event bus, geometry primitives, simulation adapters, FastAPI/WebSocket server, React/Vite console, configuration, logging, tests, and architecture documentation. Physical integrations begin in Phase 1 with an RGB webcam.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
uvicorn apps.spatial_server.main:app --reload
```

Then open `http://127.0.0.1:8000/api/health` or run the frontend with `cd apps/spatial-web && npm install && npm run dev`.

## Run as an appliance

A desk has no keyboard and no monitor, so on a real station the server and the projected
surface come up at boot from a platform unit:

```bash
# Linux
sudo install -m 644 packaging/spatial.service /etc/systemd/system/
sudo systemctl enable --now spatial            # journalctl -u spatial -f

# macOS
sudo install -m 644 packaging/com.spatial.desk.plist /Library/LaunchAgents/
launchctl bootstrap gui/$(id -u spatial) /Library/LaunchAgents/com.spatial.desk.plist
```

Both run `packaging/appliance-boot.sh`: the server in the foreground, and
`packaging/surface-up.sh` behind it, which waits for `/api/health` to answer before opening
`packaging/kiosk.sh` on the projector — never a fixed `sleep`. The unit runs as a non-root
`spatial` account that cannot write outside its own state directory, because the desk can
act on the host through `DoGateway`.

**[docs/commissioning.md](docs/commissioning.md)** is the whole procedure for a new station:
mount, aim, plug in, install, provision, calibrate, verify.

## Driving the machine on the desk

A station can also control the mouse of the computer beside it — four skills (`computer.move`,
`computer.click`, `computer.drag`, `computer.revoke`) through `DoGateway`, over a per-session handle
naming a display, and never a keyboard, an application launcher or a browser in this phase. It is off
by default twice over: reading somebody's screen (`computer_use_enabled`) and moving their cursor
(`computer_pointer_enabled`) are separate permissions. Before a click leaves the desk, seven
commissioning checks must all have been *recorded by whatever established them*, with the strength of
the evidence in each check's own name — `coordinate_mapping_verified` needs a measured send-and-observe
identity, while `display_configured` says out loud that it rests on two numbers somebody typed. The
coordinate must quote
the screen observation it was read from, the point must lie inside the target, the mapping from observed
pixels to device pixels must have a measured accuracy inside `computer_pointer_tolerance_px`, and this
must be the only host action in flight. `computer.revoke` — or the word said out loud — stops the
station driving until it is restarted; there is no `arm()`, deliberately. An action reports one of three
outcomes, not two: `worked`, `failed`, or `unobserved`, because "the click landed and we could not see
what it did" is not "the click failed", and a caller told `failed` clicks again. **No pointer adapter
has ever moved a real mouse in this repository** — the `computer` extra is uninstalled, no display is
configured, and two of the seven checks need a bench — so every desk here is `not_commissioned` and
every `computer.*` skill is refused by name. `GET /api/computer/state` says which checks are
outstanding. See [docs/STATUS.md](docs/STATUS.md) §1 B3.

## Development commands

```bash
python3 -m pytest
python3 -m ruff check .
python3 -m mypy .
cd apps/spatial-web && npm run build && npx playwright test
```

**Note:** The Playwright test suite is not optional. Three of the seven Stage 0 §3.4 latency budgets (`ws_transport`, `browser_update`, `projector_update`) are only measurable with a real browser, so a green Python suite alone does not clear the gate.

Modes:

1. Simulation mode is the default and needs no hardware.
2. Camera mode will use a future adapter selected by configuration.
3. Projector mode will use a future projector adapter selected by configuration.
4. Full hardware mode combines validated RGB camera and projector adapters; optional depth can enrich the world later.

## Layout

`core/` contains deterministic world, geometry, perception/fusion, interaction, projection, and events; `devices/` contains replaceable sensor/projector boundaries; `providers/` contains external-service adapters; `ai/` exposes semantic tools; `apps/` contains runtime/UI entry points. [ARCHITECTURE.md](ARCHITECTURE.md) §12 has the directory map and §1–11 the diagrams.

## Roadmap

[docs/STATUS.md](docs/STATUS.md) is the roadmap: §1 the five root blockers, §2 the gate states, §3 what each stage built, §4 the remaining work in order, §5 the thirteen open items that need no hardware.

The short version: Phases 0–4 and Stages 0–13 are built and gated by the suite. What is *not* built is anything that needs a bench — no calibration on this tree has a measured accuracy, no verifier has judged a real camera frame, the `DoGateway` answers `503` because no principal exists, no host adapter has driven a real machine, there is no microphone, and no pilot has run. Every one of those is a hardware commissioning step, not missing code.

## Where to read next

| Document | What it holds |
|---|---|
| [CLAUDE.md](CLAUDE.md) | The reuse map and the non-negotiables — read before writing code |
| [ARCHITECTURE.md](ARCHITECTURE.md) | The contracts and the whole-project diagrams |
| [docs/api.md](docs/api.md) | Every endpoint and what it does |
| [docs/STATUS.md](docs/STATUS.md) | What is built, what is open, what is blocked |
| [docs/commissioning.md](docs/commissioning.md) | Bringing a station up on real hardware |
| `docs/` | `calibration.md`, `camera.md`, `hands.md`, `projection.md`, `world-model.md`, `ai.md`, `hardware.md`, `development.md`, `pilot/` |
# spatial
