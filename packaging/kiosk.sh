#!/usr/bin/env bash
#
# Open the desk surface full-screen on one display, and only once.
#
# The desk has no keyboard at the moment this runs. A second browser window on the same
# projector is not a cosmetic fault: two renderers warping the same scene means the desk
# shows a stale frame half the time, and nothing on the machine would report it. So the
# lock is per display, it holds a pid, and a live pid is a refusal rather than a second
# launch — running this script twice leaves exactly one surface.
#
# Usage: kiosk.sh <display-index> [url]
#
# SPATIAL_KIOSK_BROWSER overrides the browser command, which is what makes the
# idempotence test a real test: a fake browser can be launched, found alive, and refused.

set -euo pipefail

DISPLAY_INDEX="${1:-}"
URL="${2:-http://127.0.0.1:8000/surface}"
RUN_DIR="${SPATIAL_KIOSK_RUN_DIR:-${TMPDIR:-/tmp}/spatial-kiosk}"

if [[ -z "${DISPLAY_INDEX}" || ! "${DISPLAY_INDEX}" =~ ^[0-9]+$ ]]; then
  echo "usage: kiosk.sh <display-index> [url]" >&2
  exit 64
fi

mkdir -p "${RUN_DIR}"
PID_FILE="${RUN_DIR}/display-${DISPLAY_INDEX}.pid"

if [[ -f "${PID_FILE}" ]]; then
  EXISTING="$(cat "${PID_FILE}")"
  if [[ -n "${EXISTING}" ]] && kill -0 "${EXISTING}" 2>/dev/null; then
    echo "surface already open on display ${DISPLAY_INDEX} (pid ${EXISTING})" >&2
    exit 0
  fi
  # A stale file is not a running surface. Left in place it would refuse forever, and a
  # projector dark until someone SSHes in is worse than a relaunch.
  rm -f "${PID_FILE}"
fi

if [[ -n "${SPATIAL_KIOSK_BROWSER:-}" ]]; then
  BROWSER_CMD=("${SPATIAL_KIOSK_BROWSER}")
elif command -v chromium-browser >/dev/null 2>&1; then
  BROWSER_CMD=(chromium-browser)
elif command -v chromium >/dev/null 2>&1; then
  BROWSER_CMD=(chromium)
elif command -v google-chrome >/dev/null 2>&1; then
  BROWSER_CMD=(google-chrome)
elif [[ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]]; then
  BROWSER_CMD=("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
else
  echo "no Chromium-family browser found; set SPATIAL_KIOSK_BROWSER" >&2
  exit 69
fi

# `--window-position` places the window on the chosen display; the server's own display
# enumeration (apps/spatial_server/displays.py) is what decided the index, so the offset
# comes from the caller rather than being guessed here.
"${BROWSER_CMD[@]}" \
  --kiosk \
  --app="${URL}" \
  --user-data-dir="${RUN_DIR}/profile-${DISPLAY_INDEX}" \
  --window-position="${SPATIAL_KIOSK_X:-0},${SPATIAL_KIOSK_Y:-0}" \
  --noerrdialogs \
  --disable-infobars \
  --disable-session-crashed-bubble \
  --autoplay-policy=no-user-gesture-required \
  >>"${RUN_DIR}/display-${DISPLAY_INDEX}.log" 2>&1 </dev/null &

echo $! >"${PID_FILE}"
echo "surface opened on display ${DISPLAY_INDEX} (pid $(cat "${PID_FILE}"))"
