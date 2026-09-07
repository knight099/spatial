// The projector renderer's entry point: socket in, mirror, one warped root out.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ReactElement } from 'react'
import { createRoot } from 'react-dom/client'

import { Renderer } from './Renderer'
import { applyOps, emptyMirror, type SceneMirror } from './scene'
import { connectSurface, type SurfaceConnection } from './transport'

// Same origin, so the Vite dev proxy carries /ws in development and no port is
// hardcoded for production.
const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
const SOCKET_URL = `${scheme}://${window.location.host}/ws/surface`

interface SurfaceMetrics {
  lastRenderMs: number
  frameWaitMs: number
  //: How many frame waits have been measured. Separate from the measurement itself so a reader can
  //: wait for one to exist without waiting for it to be greater than zero — which would make the
  //: only interesting assertion about `frameWaitMs` a condition of reading it.
  frameWaits: number
  frames: number
  lastVersion: number
  connects: number
}

declare global {
  interface Window {
    __spatialMetrics: SurfaceMetrics
    __spatialForceDrop: () => void
  }
}

window.__spatialMetrics = {
  lastRenderMs: 0,
  frameWaitMs: 0,
  frameWaits: 0,
  frames: 0,
  lastVersion: 0,
  connects: 0,
}

interface PendingFrame {
  version: number
  serverMs: number | null
  clientMs: number
  receivedMs: number
}

function Surface(): ReactElement {
  const [mirror, setMirror] = useState<SceneMirror>(emptyMirror())
  const [warp, setWarp] = useState<number[] | null>(null)
  // A queue, not a slot: two frames can arrive inside one animation frame, and a
  // slot would silently drop an ack and undercount rendered frames.
  const pending = useRef<PendingFrame[]>([])
  const connection = useRef<SurfaceConnection | null>(null)

  useEffect(() => {
    const active = connectSurface(SOCKET_URL, {
      onSnapshot(version, elements, warpMatrix, serverMs) {
        pending.current.push({ version, serverMs, clientMs: Date.now(), receivedMs: performance.now() })
        setWarp(warpMatrix)
        setMirror({
          version,
          elements: Object.fromEntries(elements.map((item) => [item.id, item])),
        })
      },
      onUpdate(version, ops, warpMatrix, serverMs) {
        pending.current.push({ version, serverMs, clientMs: Date.now(), receivedMs: performance.now() })
        // A recalibration reaches an already-connected projector here. `undefined` means
        // the frame carried no warp, which means unchanged: the server sends the warp
        // only when it differs from the one this socket last received, so overwriting on
        // every frame would blank the warp on every ordinary diff.
        if (warpMatrix !== undefined) setWarp(warpMatrix)
        setMirror((current) => applyOps(current, ops, version))
      },
      onStatus(status) {
        document.body.dataset.status = status
      },
      onOpen() {
        const metrics = window.__spatialMetrics
        window.__spatialMetrics = { ...metrics, connects: metrics.connects + 1 }
      },
    })
    connection.current = active
    window.__spatialForceDrop = () => {
      active.forceDrop()
    }
    return () => {
      active.close()
    }
  }, [])

  useLayoutEffect(() => {
    const outstanding = pending.current
    if (outstanding.length === 0) return
    pending.current = []
    // Forces style and layout recalculation so the measurement below covers the browser's
    // real update work, not just React's commit. Without this read the number excludes
    // reflow; with a rAF callback instead it would include the idle wait for the next
    // frame, which is display cadence and belongs to no §3.4 budget.
    void document.documentElement.offsetHeight
    const completedMs = performance.now()
    const newest = outstanding[outstanding.length - 1]
    const renderMs = completedMs - newest.receivedMs
    const metrics = window.__spatialMetrics
    window.__spatialMetrics = {
      lastRenderMs: renderMs,
      frameWaitMs: metrics.frameWaitMs,
      frameWaits: metrics.frameWaits,
      frames: metrics.frames + outstanding.length,
      lastVersion: newest.version,
      connects: metrics.connects,
    }
    for (const frame of outstanding) {
      // Transport time is per frame; the render measurement belongs to the newest
      // version only, so the others omit it rather than repeat it. Drop the ack when
      // serverMs is null: inventing one would fabricate transport latency.
      if (frame.serverMs !== null) {
        connection.current?.ack(
          frame.version,
          frame.serverMs,
          frame.clientMs,
          frame === newest ? renderMs : null,
        )
      }
    }
    // Measure frame cadence separately: the time from update completion to the next
    // animation frame. This is display latency, not transport or update, and has no
    // §3.4 budget, but it is observable user latency and must not regress.
    requestAnimationFrame(() => {
      const frameMs = performance.now()
      const waitMs = frameMs - completedMs
      const measured = window.__spatialMetrics
      window.__spatialMetrics = {
        ...measured,
        frameWaitMs: waitMs,
        frameWaits: measured.frameWaits + 1,
      }
    })
  }, [mirror])

  return <Renderer mirror={mirror} warp={warp} />
}

const container = document.querySelector<HTMLDivElement>('#app')
if (container === null) {
  throw new Error('#app is missing from surface.html')
}
// No StrictMode: it double-invokes effects in development, which would open two
// sockets and make the connection count the reconnect test asserts nondeterministic.
createRoot(container).render(<Surface />)
