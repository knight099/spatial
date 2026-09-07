// The socket client. It parses frames, tracks the version it holds, and reconnects.
// It makes no rendering decisions and holds no scene: the mirror lives in main.tsx.
import type { SceneElement, SceneOp } from './scene'

export type SurfaceStatus = 'connecting' | 'live' | 'lost'

export interface SurfaceHandlers {
  // `serverMs` is the frame's own wall-clock stamp, carried through so the ack can
  // echo it. Null when the field is absent: the ack is dropped, as inventing it would
  // make the server's transport measurement a lie.
  onSnapshot(version: number, elements: SceneElement[], warp: number[] | null, serverMs: number | null): void
  // `warp` is `undefined` when the frame carried no `warp` key at all and `null` when
  // the server sent one explicitly holding no warp. The distinction is load-bearing:
  // the server puts `warp` on an update only when it differs from the one this socket
  // last received, so treating absent as `null` would blank the warp on every ordinary
  // frame. An absent warp must leave the current one untouched.
  onUpdate(
    version: number,
    ops: SceneOp[],
    warp: number[] | null | undefined,
    serverMs: number | null,
  ): void
  onStatus(status: SurfaceStatus): void
  onOpen(): void
}

export interface SurfaceConnection {
  close(): void
  ack(version: number, serverMs: number, clientMs: number, renderMs: number | null): void
  forceDrop(): void
}

// Fast enough that the 1 s resync budget has room for the handshake and a snapshot.
const RECONNECT_DELAY_MS = 100

interface ServerFrame {
  type?: unknown
  version?: unknown
  ops?: unknown
  warp?: unknown
  server_ms?: unknown
  scene?: { elements?: unknown }
}

function numberOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

// A present warp is an array of numbers or an explicit null; anything else is treated
// as null, since a malformed warp must not be handed on as if it were a matrix.
function parseWarp(value: unknown): number[] | null {
  return Array.isArray(value) ? (value as number[]) : null
}

export function connectSurface(url: string, handlers: SurfaceHandlers): SurfaceConnection {
  let socket: WebSocket | null = null
  let version = 0
  let closed = false
  let reconnectTimer: number | null = null

  const open = (): void => {
    // Deliberately redundant with the `clearTimeout` in `close()`: this guard covers any
    // path that schedules `open()` without going through `reconnectTimer`, and the clear
    // stops a pending callback outliving the connection at all. Neither is observable
    // alone, so transport.test.ts asserts the invariant — no socket is constructed after
    // `close()` — rather than either mechanism. Do not delete one as dead code.
    if (closed) return
    handlers.onStatus('connecting')
    const active = new WebSocket(url)
    socket = active
    active.onopen = () => {
      // Resume from the version we hold: the server sends ops if it can and a
      // snapshot if it cannot. The client never decides which.
      active.send(JSON.stringify({ type: 'hello', version }))
      handlers.onStatus('live')
      handlers.onOpen()
    }
    active.onmessage = (event) => {
      if (typeof event.data !== 'string') return
      const frame: ServerFrame = JSON.parse(event.data) as ServerFrame
      const serverMs =
        typeof frame.server_ms === 'number' && Number.isFinite(frame.server_ms) ? frame.server_ms : null
      if (frame.type === 'snapshot') {
        version = numberOr(frame.version, version)
        const elements = (frame.scene?.elements ?? []) as SceneElement[]
        const warp = parseWarp(frame.warp)
        handlers.onSnapshot(version, elements, warp, serverMs)
      } else if (frame.type === 'update') {
        version = numberOr(frame.version, version)
        // `'warp' in frame`, not `frame.warp !== undefined`: absent and present-but-null
        // mean different things here, and only the key's presence separates them.
        const warp = 'warp' in frame ? parseWarp(frame.warp) : undefined
        handlers.onUpdate(version, (frame.ops ?? []) as SceneOp[], warp, serverMs)
      }
      // Any other type is ignored: the server is authoritative, and an unknown
      // future frame must not break an older renderer.
    }
    active.onclose = () => {
      handlers.onStatus('lost')
      if (!closed) {
        reconnectTimer = window.setTimeout(open, RECONNECT_DELAY_MS)
      }
    }
  }

  open()

  return {
    close(): void {
      closed = true
      // Paired with the `closed` guard at the top of `open()` — see the note there.
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer)
        reconnectTimer = null
      }
      socket?.close()
    },
    ack(ackVersion: number, serverMs: number, clientMs: number, renderMs: number | null): void {
      if (socket === null || socket.readyState !== WebSocket.OPEN) return
      // `client_ms` is stamped at socket receipt, not at send time, so
      // `client_ms - server_ms` measures transport alone. `render_ms` is the
      // synchronous update cost measured after forcing layout. Both are omitted
      // rather than zeroed when unavailable: the server records only fields that
      // are present, so an omission costs a sample while a zero would fabricate one.
      const message: Record<string, number | string> = {
        type: 'ack',
        version: ackVersion,
        server_ms: serverMs,
        client_ms: clientMs,
      }
      if (renderMs !== null) message.render_ms = renderMs
      socket.send(JSON.stringify(message))
    },
    forceDrop(): void {
      socket?.close()
    },
  }
}
