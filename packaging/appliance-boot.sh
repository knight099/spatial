#!/usr/bin/env bash
#
# What the desk runs at boot: the server in the foreground, the surface behind it.
#
# One script for both platforms. systemd could order the surface with `ExecStartPost` and
# launchd cannot order it at all, and two mechanisms for one ordering means the platform
# nobody develops on is the one that is wrong. `exec` at the end matters: the process the
# platform supervises, restarts and counts crashes for is uvicorn itself, not a shell
# that outlives it.
#
# Not root. The desk can write files and launch processes through `DoGateway`, which is
# precisely why the process holding that authority must not be able to write outside its
# own state directory. See docs/commissioning.md.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
HOST="${SPATIAL_HOST:-127.0.0.1}"
PORT="${SPATIAL_PORT:-8000}"
STATE_DIR="${SPATIAL_STATE_DIR:-/var/lib/spatial}"

# A crash loop has to be visible rather than silent. systemd bounds this itself
# (StartLimitBurst); launchd has no equivalent, so the count is kept here and both
# platforms get the same number. The exit code is the platform's: 78 leaves a systemd unit
# `failed`, and launchd only stops restarting on a *successful* exit, so its plist asks
# for 0 — see the comment there.
CRASH_WINDOW_S="${SPATIAL_CRASH_WINDOW_S:-300}"
CRASH_LIMIT="${SPATIAL_CRASH_LIMIT:-5}"
CRASH_LOOP_EXIT="${SPATIAL_CRASH_LOOP_EXIT:-78}"
STARTS_FILE="${STATE_DIR}/recent-starts"

if [[ -d "${STATE_DIR}" || -w "$(dirname "${STATE_DIR}")" ]]; then
  mkdir -p "${STATE_DIR}"
  NOW="$(date +%s)"
  RECENT=""
  if [[ -f "${STARTS_FILE}" ]]; then
    # `|| [[ -n ... ]]`: a file whose last line has no newline still has that start in it,
    # and losing one would undercount a crash loop by one restart.
    while read -r stamp || [[ -n "${stamp}" ]]; do
      [[ "${stamp}" =~ ^[0-9]+$ ]] || continue
      if (( NOW - stamp < CRASH_WINDOW_S )); then
        RECENT+="${stamp}"$'\n'
      fi
    done <"${STARTS_FILE}"
  fi
  RECENT+="${NOW}"$'\n'
  printf '%s' "${RECENT}" >"${STARTS_FILE}"
  STARTS="$(printf '%s' "${RECENT}" | grep -c .)"
  if (( STARTS >= CRASH_LIMIT )); then
    echo "spatial has started ${STARTS} times in the last ${CRASH_WINDOW_S}s: this is a crash loop, not a boot. Refusing to restart again; see journalctl -u spatial for the failures." >&2
    exit "${CRASH_LOOP_EXIT}"
  fi
fi

cd "${ROOT}"

# Backgrounded, and its failure is its own: a projector that did not open must not restart
# the server, because a restart drops the camera and the world model with it.
# `surface-up.sh` exits 75 and says so in the log.
"${HERE}/surface-up.sh" "${SPATIAL_PROJECTOR_DISPLAY_INDEX:-1}" &

# stdout and stderr, unbuffered, straight to whatever the platform captures — the journal
# on Linux, `logger` into the unified log on macOS. No log file inside the tree: this
# repository already accumulates `test-results/` and build caches, and a log the appliance
# appends to forever is the kind of thing nobody notices until a disk is full.
exec env PYTHONUNBUFFERED=1 python3 -m uvicorn apps.spatial_server.main:app \
  --host "${HOST}" \
  --port "${PORT}"
