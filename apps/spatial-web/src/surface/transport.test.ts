import { expect, test } from '@playwright/test'
import { connectSurface } from './transport'
import type { SurfaceHandlers } from './transport'

// Minimal fake WebSocket to test reconnection logic without a real server.
// We need this because the socket leak requires precise control over when onclose
// fires relative to close() being called, which a real WebSocket cannot provide.
interface SentMessage {
  type?: string
  version?: number
  server_ms?: number
}

class FakeWebSocket {
  static instances: FakeWebSocket[] = []
  // The transport compares `readyState` against `WebSocket.OPEN`, so the fake must
  // carry the same static constant; without it every send looks like a closed socket.
  static readonly OPEN = 1
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  readyState = 0 // CONNECTING
  // Recorded so a test can assert what the transport did *not* send: `hello` and
  // nothing else is the whole claim of the no-ack case below.
  sent: SentMessage[] = []

  constructor(public url: string) {
    FakeWebSocket.instances.push(this)
    // Simulate async open
    setTimeout(() => {
      this.readyState = 1 // OPEN
      this.onopen?.()
    }, 0)
  }

  send(data: string): void {
    this.sent.push(JSON.parse(data) as SentMessage)
  }

  close(): void {
    this.readyState = 3 // CLOSED
  }

  static reset(): void {
    FakeWebSocket.instances = []
  }
}

// Node doesn't have window; stub it with the real timers
const fakeWindow = {
  setTimeout: globalThis.setTimeout.bind(globalThis),
  clearTimeout: globalThis.clearTimeout.bind(globalThis),
}

const noop: SurfaceHandlers = {
  onSnapshot: () => {},
  onUpdate: () => {},
  onStatus: () => {},
  onOpen: () => {},
}

test('reconnect scheduled before close never opens another socket', async () => {
  const originalWebSocket = globalThis.WebSocket
  const originalWindow = (globalThis as { window?: unknown }).window
  try {
    // Install fakes
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    ;(globalThis as { window: unknown }).window = fakeWindow

    FakeWebSocket.reset()
    const connection = connectSurface('ws://fake', noop)
    await new Promise((resolve) => setTimeout(resolve, 10)) // Let initial socket open

    expect(FakeWebSocket.instances.length).toBe(1)
    const socket = FakeWebSocket.instances[0]

    // Simulate server-side drop: onclose fires while closed is still false
    socket.onclose?.()

    // Immediately close the connection: this creates the race where the timer is
    // scheduled but close() is called before it fires. Without clearTimeout, the
    // timer will still fire. Without the guard, it will create a socket.
    connection.close()

    // Wait past RECONNECT_DELAY_MS (100ms) plus margin
    await new Promise((resolve) => setTimeout(resolve, 150))

    // Only the initial socket should exist; the scheduled reconnect must not have fired
    expect(FakeWebSocket.instances.length).toBe(1)
  } finally {
    globalThis.WebSocket = originalWebSocket
    ;(globalThis as { window?: unknown }).window = originalWindow
  }
})

test('drop with no close does reconnect', async () => {
  const originalWebSocket = globalThis.WebSocket
  const originalWindow = (globalThis as { window?: unknown }).window
  try {
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    ;(globalThis as { window: unknown }).window = fakeWindow

    FakeWebSocket.reset()
    connectSurface('ws://fake', noop)
    await new Promise((resolve) => setTimeout(resolve, 10))

    expect(FakeWebSocket.instances.length).toBe(1)
    const socket = FakeWebSocket.instances[0]

    // Server-side drop, but NO close() call
    socket.onclose?.()

    // Wait for reconnect
    await new Promise((resolve) => setTimeout(resolve, 250))

    // A second socket should have been created
    expect(FakeWebSocket.instances.length).toBe(2)
  } finally {
    globalThis.WebSocket = originalWebSocket
    ;(globalThis as { window?: unknown }).window = originalWindow
  }
})

test('a frame without server_ms produces no ack and updates version', async () => {
  const originalWebSocket = globalThis.WebSocket
  const originalWindow = (globalThis as { window?: unknown }).window
  try {
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    ;(globalThis as { window: unknown }).window = fakeWindow

    FakeWebSocket.reset()
    const snapshotCalls: Array<{ version: number; serverMs: number | null }> = []
    const updateCalls: Array<{ version: number; serverMs: number | null }> = []
    const handlers: SurfaceHandlers = {
      onSnapshot: (version, _elements, _warp, serverMs) => {
        snapshotCalls.push({ version, serverMs })
      },
      onUpdate: (version, _ops, _warp, serverMs) => {
        updateCalls.push({ version, serverMs })
      },
      onStatus: () => {},
      onOpen: () => {},
    }

    const connection = connectSurface('ws://fake', handlers)
    await new Promise((resolve) => setTimeout(resolve, 10))

    const socket = FakeWebSocket.instances[0]

    // Send snapshot without server_ms
    socket.onmessage?.({
      data: JSON.stringify({
        type: 'snapshot',
        version: 1,
        scene: { elements: [] },
        warp: null,
      }),
    })

    // Send update without server_ms
    socket.onmessage?.({
      data: JSON.stringify({
        type: 'update',
        version: 2,
        ops: [],
      }),
    })

    // Send update with server_ms to verify normal case still works
    socket.onmessage?.({
      data: JSON.stringify({
        type: 'update',
        version: 3,
        ops: [],
        server_ms: 1234567890,
      }),
    })

    expect(snapshotCalls).toEqual([{ version: 1, serverMs: null }])
    expect(updateCalls).toEqual([
      { version: 2, serverMs: null },
      { version: 3, serverMs: 1234567890 },
    ])

    // The title's claim, asserted: three frames in, two of them without `server_ms`,
    // and the socket has sent nothing but the opening hello. The transport never acks
    // on its own — `main.tsx` decides, from the `serverMs` handed over above — so an
    // ack appearing here would mean one was invented.
    expect(socket.sent.map((message) => message.type)).toEqual(['hello'])

    // Bound the other side, so "no ack" cannot pass because acking is broken: an
    // explicit ack does reach the socket, with the echoed stamp intact.
    connection.ack(3, 1234567890, 1234567891, 2)
    expect(socket.sent.map((message) => message.type)).toEqual(['hello', 'ack'])
    expect(socket.sent[1]).toMatchObject({ version: 3, server_ms: 1234567890 })
  } finally {
    globalThis.WebSocket = originalWebSocket
    ;(globalThis as { window?: unknown }).window = originalWindow
  }
})
