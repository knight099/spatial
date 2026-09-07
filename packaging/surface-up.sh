#!/usr/bin/env bash
#
# Wait until the server answers, then open the surface. Never `sleep <a guess>`.
#
# A fixed sleep is the bug this script exists to avoid: on a cold desk uvicorn may take
# ten seconds to import torch, and on a warm one a second. A browser opened before the
# WebSocket accepts connections shows a black desk and never retries the first snapshot,
# which looks exactly like a projector fault. So the ordering is asserted by
# `/api/health` answering, and a server that never answers is a *failure* here rather
# than a surface opened on nothing.
#
# Usage: surface-up.sh [display-index]
#
# SPATIAL_HEALTH_URL, SPATIAL_HEALTH_TIMEOUT_S and SPATIAL_HEALTH_INTERVAL_S are the
# seams the test drives.

set -euo pipefail

DISPLAY_INDEX="${1:-${SPATIAL_PROJECTOR_DISPLAY_INDEX:-1}}"
HEALTH_URL="${SPATIAL_HEALTH_URL:-http://127.0.0.1:8000/api/health}"
TIMEOUT_S="${SPATIAL_HEALTH_TIMEOUT_S:-120}"
INTERVAL_S="${SPATIAL_HEALTH_INTERVAL_S:-0.5}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# `<=`, and `SECONDS` is whole seconds: a deadline one tick away must still get a probe.
DEADLINE=$((SECONDS + TIMEOUT_S))
ATTEMPTS=0
while (( SECONDS <= DEADLINE )); do
  ATTEMPTS=$((ATTEMPTS + 1))
  if curl --silent --fail --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "server healthy after ${ATTEMPTS} probe(s); opening the surface on display ${DISPLAY_INDEX}"
    exec "${HERE}/kiosk.sh" "${DISPLAY_INDEX}"
  fi
  # The interval is between *probes*, not a wait for readiness: nothing downstream is
  # ordered by it, and the loop exits the moment the server answers.
  sleep "${INTERVAL_S}"
done

echo "server did not answer ${HEALTH_URL} within ${TIMEOUT_S}s after ${ATTEMPTS} probe(s); not opening a surface" >&2
exit 75
