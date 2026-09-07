import { expect, test, type Page } from '@playwright/test'

import { rootWarp } from './support/surfaceWarp'

interface SurfaceMetrics {
  lastRenderMs: number
  frameWaitMs: number
  frameWaits: number
  frames: number
  lastVersion: number
  connects: number
}

interface LatencyBudget {
  name: string
  ok: boolean
  samples: number
}

interface DiagnosticsLatencyResponse {
  budgets: LatencyBudget[]
}

// The page's instrumentation, reachable without `any`: declaring the global here
// keeps the spec type-safe and documents exactly what the renderer must expose.
declare global {
  interface Window {
    __spatialMetrics: SurfaceMetrics
    __spatialForceDrop: () => void
  }
}

const SURFACE_PATH = '/surface.html'

// The three dev-seed elements, plus the pointer the fast loop draws from the
// simulated fingertip. The pointer is live scene state, not a seed, so tests that
// count elements wait for it rather than racing the first broadcast.
const SEEDED_IDS = ['dev-backdrop', 'dev-target', 'dev-label']
// `dev-dwell-ring` is a fourth seed but sits at z=1000, above the pointer, so it belongs
// at the end of the expected order rather than beside the other seeds.
const LIVE_IDS = [...SEEDED_IDS, 'pointer', 'dev-dwell-ring']

async function waitForPointer(page: Page): Promise<void> {
  await page.locator('[data-element-id="pointer"]').waitFor()
}

// A mocked surface socket. The live server sends a warp only on calibration change, so
// the delivery of a *changed* warp to an already-connected projector cannot be driven
// from the real fast loop; these tests own the frame sequence instead.
interface MockElement {
  id: string
  kind: 'rect'
  bounds: { x_mm: number; y_mm: number; w_mm: number; h_mm: number }
  z: number
}

interface ClientMessage {
  type?: string
  version?: number
  server_ms?: number
}

interface MockSocket {
  send(frame: Record<string, unknown>): void
  clientMessages(): ClientMessage[]
}

// Two distinct warps with a non-zero perspective term, so neither collapses to a 2D
// `matrix(...)` and each is distinguishable from the other and from the dev seed.
const WARP_A = [2, 0, 0, 0.001, 0, 2, 0, 0, 0, 0, 1, 0, 10, 20, 0, 1]
const WARP_B = [3, 0, 0, 0.002, 0, 3, 0, 0, 0, 0, 1, 0, 30, 40, 0, 1]

function mockElement(id: string, z: number): MockElement {
  return { id, kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z }
}

// Installs the mock and returns a handle. Answers `hello` with `seedFrame`; every other
// frame is pushed by the test through `send`.
async function mockSurfaceSocket(
  page: Page,
  seedFrame: Record<string, unknown>,
): Promise<MockSocket> {
  const senders: Array<(frame: Record<string, unknown>) => void> = []
  const received: ClientMessage[] = []
  await page.routeWebSocket('**/ws/surface', (ws) => {
    const send = (frame: Record<string, unknown>): void => {
      ws.send(JSON.stringify(frame))
    }
    senders.push(send)
    ws.onMessage((message) => {
      const text = typeof message === 'string' ? message : message.toString('utf8')
      const parsed = JSON.parse(text) as ClientMessage
      received.push(parsed)
      if (parsed.type === 'hello') send(seedFrame)
    })
  })
  return {
    send(frame: Record<string, unknown>): void {
      const sender = senders[senders.length - 1]
      if (sender === undefined) throw new Error('the page has not opened the mocked socket')
      sender(frame)
    },
    clientMessages(): ClientMessage[] {
      return [...received]
    },
  }
}

test('a warp change on an update frame reaches the rendered matrix3d', async ({ page }) => {
  const socket = await mockSurfaceSocket(page, {
    type: 'snapshot',
    version: 1,
    scene: { elements: [mockElement('mock-a', 1)] },
    warp: WARP_A,
    server_ms: Date.now(),
  })
  await page.goto(SURFACE_PATH)
  await page.locator('[data-element-id="mock-a"]').waitFor()
  // The snapshot warp first: without this the later assertions could pass on a
  // renderer that ignores warps entirely.
  expect(await rootWarp(page)).toEqual(WARP_A)

  // A recalibration mid-connection: the server puts `warp` on the next update frame.
  socket.send({
    type: 'update',
    version: 2,
    ops: [{ op: 'add', element: mockElement('mock-b', 2) }],
    warp: WARP_B,
    server_ms: Date.now(),
  })
  await page.locator('[data-element-id="mock-b"]').waitFor()
  expect(await rootWarp(page)).toEqual(WARP_B)

  // An ordinary update carries no `warp` key, because nothing changed. Absent must mean
  // unchanged: treating it as null blanks the warp on every frame, which is the failure
  // mode this asserts. The new element proves the frame was applied, so the warp
  // assertion below cannot pass merely because nothing arrived.
  socket.send({
    type: 'update',
    version: 3,
    ops: [{ op: 'add', element: mockElement('mock-c', 3) }],
    server_ms: Date.now(),
  })
  await page.locator('[data-element-id="mock-c"]').waitFor()
  expect(await rootWarp(page)).toEqual(WARP_B)

  // An explicit null is different from absent: the server saying it holds no warp
  // clears the transform rather than leaving a stale one on the desk.
  socket.send({
    type: 'update',
    version: 4,
    ops: [{ op: 'add', element: mockElement('mock-d', 4) }],
    warp: null,
    server_ms: Date.now(),
  })
  await page.locator('[data-element-id="mock-d"]').waitFor()
  expect(await rootWarp(page)).toBeNull()
})

test('a frame with no server_ms produces no ack and does not disturb the version sequence', async ({
  page,
}) => {
  const socket = await mockSurfaceSocket(page, {
    type: 'snapshot',
    version: 1,
    scene: { elements: [mockElement('mock-a', 1)] },
    warp: WARP_A,
    server_ms: Date.now(),
  })
  await page.goto(SURFACE_PATH)
  await page.locator('[data-element-id="mock-a"]').waitFor()
  // The snapshot carried a stamp, so it is acked: this is the control. Without it,
  // "no ack for version 2" below would hold on a client that never acks at all.
  await expect
    .poll(() => socket.clientMessages().filter((message) => message.type === 'ack').length)
    .toBe(1)

  // A frame with no `server_ms`: inventing one would make the server's transport
  // measurement a lie, so the ack is dropped — but the frame is still applied and the
  // version still advances.
  socket.send({
    type: 'update',
    version: 2,
    ops: [{ op: 'add', element: mockElement('mock-b', 2) }],
  })
  await page.locator('[data-element-id="mock-b"]').waitFor()
  expect(await page.evaluate(() => window.__spatialMetrics.lastVersion)).toBe(2)

  // The next stamped frame is acked, which also proves the drop above was the missing
  // stamp and not a client that had stopped acking.
  socket.send({
    type: 'update',
    version: 3,
    ops: [{ op: 'add', element: mockElement('mock-c', 3) }],
    server_ms: Date.now(),
  })
  await page.locator('[data-element-id="mock-c"]').waitFor()
  await expect
    .poll(() =>
      socket
        .clientMessages()
        .filter((message) => message.type === 'ack')
        .map((message) => message.version),
    )
    .toEqual([1, 3])
  // Version 2 was rendered and counted; it was only the ack that was dropped.
  expect(await page.evaluate(() => window.__spatialMetrics.lastVersion)).toBe(3)
})

test('renders every element from the snapshot', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  await waitForPointer(page)
  await expect(page.locator('#surface-root [data-element-id]')).toHaveCount(LIVE_IDS.length)
})

test('applies the warp matrix to the root, not to individual elements', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  const rootTransform = await page
    .locator('#surface-root')
    .evaluate((node) => getComputedStyle(node).transform)
  expect(rootTransform).toContain('matrix3d')
  const elementTransform = await page
    .locator('#surface-root [data-element-id]')
    .first()
    .evaluate((node) => getComputedStyle(node).transform)
  expect(elementTransform).toBe('none')
})

test('positions elements in desk millimetres at one pixel per millimetre', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  const box = await page.locator('[data-element-id="dev-target"]').evaluate((node) => ({
    left: (node as HTMLElement).style.left,
    top: (node as HTMLElement).style.top,
    width: (node as HTMLElement).style.width,
  }))
  // The seed places dev-target at 100,60 mm sized 40x30 mm.
  expect(box).toEqual({ left: '100px', top: '60px', width: '40px' })
})

test('draws elements in z order', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  await waitForPointer(page)
  const ids = await page
    .locator('#surface-root [data-element-id]')
    .evaluateAll((nodes) => nodes.map((node) => node.getAttribute('data-element-id')))
  // The pointer sits at z=100, above every seeded element: live scene state joins the
  // same z order rather than being drawn in a separate layer.
  expect(ids).toEqual(LIVE_IDS)
})

test('server style reaches the element but cannot override its geometry', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  const style = await page.locator('[data-element-id="dev-target"]').evaluate((node) => ({
    background: getComputedStyle(node).backgroundColor,
    left: getComputedStyle(node).left,
  }))
  expect(style.background).toBe('rgb(51, 153, 255)')
  // The seed's style tries to set `left: 0` — geometry must win.
  expect(style.left).toBe('100px')
})

test('the pointer draws a visible ring, not a transparent div', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  await waitForPointer(page)
  // Presence is what fooled us: an unstyled pointer satisfies every locator in this
  // file. Only the computed style can tell an operator's ring from an invisible box.
  const ring = await page.locator('[data-element-id="pointer"]').evaluate((node) => {
    const style = getComputedStyle(node)
    return {
      borderWidthPx: Number.parseFloat(style.borderTopWidth),
      borderColor: style.borderTopColor,
      borderStyle: style.borderTopStyle,
      borderRadius: style.borderTopLeftRadius,
    }
  })
  expect(ring.borderWidthPx).toBeGreaterThan(0)
  expect(ring.borderStyle).not.toBe('none')
  // Fully transparent computes to rgba(0, 0, 0, 0); anything opaque does not.
  expect(ring.borderColor).not.toBe('rgba(0, 0, 0, 0)')
  expect(ring.borderColor).not.toBe('transparent')
  expect(ring.borderRadius).not.toBe('0px')
})

test('a rendered frame stays under the 10 ms browser update budget', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 5)
  const renderMs = await page.evaluate(() => window.__spatialMetrics.lastRenderMs)
  expect(renderMs).toBeGreaterThan(0)
  expect(renderMs).toBeLessThan(10)
})

test('frame wait stays under two 60 Hz frames', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  // Both conditions, because they are recorded in different tasks: `frames` moves when an update
  // completes and `frameWaits` only in the animation frame after it, so reading the wait on the
  // frame count alone races and reads the initialiser. Waiting on the *count* of measurements rather
  // than on the value keeps `toBeGreaterThan(0)` an assertion about a measurement.
  await page.waitForFunction(
    () => window.__spatialMetrics.frames > 5 && window.__spatialMetrics.frameWaits > 0,
  )
  const frameWaitMs = await page.evaluate(() => window.__spatialMetrics.frameWaitMs)
  expect(frameWaitMs).toBeGreaterThan(0)
  expect(frameWaitMs).toBeLessThan(34)
})

test('reconnects and resyncs within one second after a socket drop', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)
  const before = await page.evaluate(() => window.__spatialMetrics.connects)
  expect(before).toBe(1)
  await page.evaluate(() => window.__spatialForceDrop())
  await page.waitForFunction(
    (previous) => window.__spatialMetrics.connects > previous,
    before,
    { timeout: 1000 },
  )
  await expect(page.locator('body')).toHaveAttribute('data-status', 'live', { timeout: 1000 })
  await expect(page.locator('#surface-root [data-element-id]')).toHaveCount(LIVE_IDS.length)
})

test('renders a continuous multi-frame stream and settles on the newest version', async ({
  page,
}) => {
  await page.goto(SURFACE_PATH)
  // The fast loop broadcasts a pointer update per iteration, so frames must keep
  // climbing. This is the first multi-frame producer in the system, and therefore the
  // first thing that puts more than one frame in the transport's coalescing queue.
  await page.waitForFunction(() => window.__spatialMetrics.frames > 5)
  const first = await page.evaluate(() => window.__spatialMetrics.lastVersion)
  await page.waitForFunction((seen) => window.__spatialMetrics.lastVersion > seen, first)
  const settled = await page.evaluate(() => ({
    lastVersion: window.__spatialMetrics.lastVersion,
    rendered: document.querySelectorAll('#surface-root [data-element-id]').length,
  }))
  expect(settled.lastVersion).toBeGreaterThan(first)
  expect(settled.rendered).toBeGreaterThan(0)
})

test('coalesces every frame that lands inside one animation frame, losing none', async ({
  page,
}) => {
  // Task 10 built the pending queue but nothing ever put two items in it, so a
  // single-slot "keep the latest" assignment passed its mutation probe. The fast
  // loop broadcasts at 60 Hz — the same rate as requestAnimationFrame — so a plain
  // stream still delivers about one frame per animation frame. Blocking the main
  // thread is what genuinely stacks frames up behind one rAF callback, which is
  // exactly the jank the queue exists for.
  let received = 0
  page.on('websocket', (ws) => {
    if (ws.url().includes('/ws/surface')) {
      ws.on('framereceived', () => {
        received += 1
      })
    }
  })
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 5)
  await page.waitForTimeout(300)
  const receivedBefore = received
  await page.evaluate(() => {
    const end = performance.now() + 300
    while (performance.now() < end) {
      /* deliberately synchronous: frames queue up while nothing can render */
    }
  })
  await page.waitForTimeout(150)
  const stalledMessages = received - receivedBefore
  const frames = await page.evaluate(() => window.__spatialMetrics.frames)
  // Guard the guard: if the stall did not stack frames up, the assertion below
  // would be vacuous and the queue would be untested all over again.
  expect(stalledMessages).toBeGreaterThan(4)
  // Every frame the client received has been counted, give or take the one that may
  // be sitting in the queue right now. A single slot drops the rest.
  expect(received - frames).toBeLessThanOrEqual(2)
})

test('the browser-measured budgets are met and reported by the server', async ({ page, request }) => {
  await page.goto('/surface.html')
  await page.waitForFunction(() => window.__spatialMetrics.frames > 5)
  // The ack is sent from a requestAnimationFrame callback, so give the round trip a beat.
  await expect(async () => {
    const response = await request.get('http://127.0.0.1:8000/api/diagnostics/latency')
    const body = (await response.json()) as DiagnosticsLatencyResponse
    const rows = new Map<string, { ok: boolean; samples: number }>(
      body.budgets.map((row) => [row.name, row]),
    )
    for (const name of ['ws_transport', 'browser_update', 'projector_update']) {
      expect(rows.get(name)?.samples ?? 0).toBeGreaterThan(0)
      expect(rows.get(name)?.ok).toBe(true)
    }
  }).toPass({ timeout: 5000 })
})

test('ring elements render a progress arc sized to their progress', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 5)
  const arc = page.locator('#surface-root [data-kind="ring"] circle[data-role="progress"]').first()
  await arc.waitFor()
  const dash = await arc.evaluate((node) => node.getAttribute('stroke-dasharray'))
  expect(dash).not.toBeNull()
  // Both sides. `not.toBeNull()` alone passes for "0 0", which is what an element rendered
  // with no progress at all would carry.
  const [drawn, total] = (dash ?? '').split(' ').map(Number)
  expect(total).toBeGreaterThan(0)
  expect(drawn).toBeGreaterThan(0)
  expect(drawn).toBeLessThanOrEqual(total)
  // The server said 0.45, and the arc is that fraction of the circle: the browser holds
  // no timer of its own. A ±0.02 band leaves no room for a hardcoded half or full circle.
  expect(drawn / total).toBeGreaterThan(0.43)
  expect(drawn / total).toBeLessThan(0.47)
})

test('browser update stays under 10 ms with rings present', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  await page.waitForFunction(() => window.__spatialMetrics.frames > 60)
  await expect(page.locator('#surface-root [data-kind="ring"] circle[data-role="progress"]')).not.toHaveCount(0)
  const renderMs = await page.evaluate(() => window.__spatialMetrics.lastRenderMs)
  // `lastRenderMs` initialises to 0, so the upper bound alone asserts an initialiser.
  expect(renderMs).toBeGreaterThan(0)
  expect(renderMs).toBeLessThan(10)
})

// Guidance draws parts as `outline` and leader lines as `arrow`, with the geometry in
// `style.points` — element-local desk millimetres, decided entirely by
// core/guidance/render.py. These three tests are the browser half of that contract.
//
// The mocked socket, not the dev seed: the seed carries neither kind, and inventing a
// seed for them would put guidance geometry on every desk that opens the page.
interface MockShape {
  id: string
  kind: 'outline' | 'arrow'
  bounds: { x_mm: number; y_mm: number; w_mm: number; h_mm: number }
  z: number
  style: Record<string, string | number | boolean>
}

// A 40 x 25 mm rectangular part at 60,50 mm, styled the way `PartState.installed` is.
const OUTLINE_POINTS = '0.000,0.000 40.000,0.000 40.000,25.000 0.000,25.000'
const MOCK_OUTLINE: MockShape = {
  id: 'guidance-part-body',
  kind: 'outline',
  bounds: { x_mm: 60, y_mm: 50, w_mm: 40, h_mm: 25 },
  z: 10,
  style: {
    points: OUTLINE_POINTS,
    state: 'installed',
    stroke: '#7fe07f',
    'stroke-dasharray': '12 4',
    'stroke-width': 1.6,
    fill: 'none',
  },
}
// A horizontal leader, which is where `_span_rect` pads the height to its 1 mm minimum.
const MOCK_ARROW: MockShape = {
  id: 'guidance-leader-body',
  kind: 'arrow',
  bounds: { x_mm: 120, y_mm: 100, w_mm: 80, h_mm: 1 },
  z: 9,
  style: { points: '0.000,0.000 80.000,0.000', stroke: '#8a8a8a', 'stroke-width': 0.4 },
}
// Same kind, no geometry: the server has nothing to draw, so neither has the browser. A
// blank string rather than an absent key, because blank is the value that a stringifying
// reader would happily pass to SVG; the absent and non-string cases are unit-tested in
// src/surface/Renderer.test.ts.
const MOCK_POINTLESS: MockShape = {
  id: 'guidance-part-empty',
  kind: 'outline',
  bounds: { x_mm: 10, y_mm: 10, w_mm: 20, h_mm: 20 },
  z: 8,
  style: { points: '  ', stroke: '#4a4a4a' },
}

// No warp, so a bounding box read off the page is in desk millimetres directly and a
// wrong box cannot be blamed on the matrix.
async function gotoWithShapes(page: Page, shapes: MockShape[]): Promise<void> {
  await mockSurfaceSocket(page, {
    type: 'snapshot',
    version: 1,
    scene: { elements: shapes },
    warp: null,
    server_ms: Date.now(),
  })
  await page.goto(SURFACE_PATH)
  await page.locator(`[data-element-id="${shapes[0].id}"]`).waitFor()
}

// Three measurements of the same shape, because each one alone can read as success.
// `getBBox` is the shape's own geometry in user units, so it pins the points exactly and
// notices a mis-scaled `viewBox`. `getBoundingClientRect` is where that geometry landed on
// the page, which is what proves the shape is on the desk rather than merely in the DOM —
// Chromium excludes the stroke from it, so for a straight line it is a zero-height box at
// the right place. Playwright's own `boundingBox()` is the ink box and does include the
// stroke, which is the only one of the three that can tell a drawn line from an undrawn
// one; it pads a mitred corner by the miter limit, four times the stroke width.
interface ShapeBoxes {
  tag: string
  points: string | null
  geometry: { width: number; height: number }
  centre: { x: number; y: number }
  ink: { width: number; height: number }
}

async function shapeBoxes(page: Page, elementId: string): Promise<ShapeBoxes> {
  const shape = page.locator(`[data-element-id="${elementId}"] [data-role="points"]`)
  // `attached`, not the default `visible`: a horizontal leader is a line, and Playwright
  // calls a zero-area box hidden. The assertions below are what decide whether it is drawn.
  await shape.waitFor({ state: 'attached' })
  const ink = await shape.boundingBox()
  if (ink === null) throw new Error(`${elementId} has no box on the page at all`)
  const measured = await shape.evaluate((node) => {
    const svg = node as SVGGraphicsElement
    const geometry = svg.getBBox()
    const rect = svg.getBoundingClientRect()
    return {
      tag: svg.tagName.toLowerCase(),
      points: svg.getAttribute('points'),
      geometry: { width: geometry.width, height: geometry.height },
      centre: { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 },
    }
  })
  return { ...measured, ink: { width: ink.width, height: ink.height } }
}

test('an outline is drawn as a closed polygon at the millimetres the server sent', async ({
  page,
}) => {
  await gotoWithShapes(page, [MOCK_OUTLINE, MOCK_ARROW, MOCK_POINTLESS])
  const box = await shapeBoxes(page, 'guidance-part-body')
  expect(box.tag).toBe('polygon')
  // Pass-through, unrounded: the browser holds no opinion about the shape of a part.
  expect(box.points).toBe(OUTLINE_POINTS)

  // The shape's own geometry, to a micron: a `viewBox` that mis-scaled the millimetres
  // would read 40 000 or 0.04 here, and a collapsed shape 0.
  expect(box.geometry.width).toBeCloseTo(40, 3)
  expect(box.geometry.height).toBeCloseTo(25, 3)

  // A computed box, not `toBeVisible()`: eleven panels once passed 27 tests off-screen.
  // The centre is where the server put it — 60,50 mm plus half of 40 x 25 — so this fails
  // for a shape drawn at the desk origin as well as for one not drawn at all.
  expect(box.centre.x).toBeGreaterThan(79.5)
  expect(box.centre.x).toBeLessThan(80.5)
  expect(box.centre.y).toBeGreaterThan(62)
  expect(box.centre.y).toBeLessThan(63)
  // And the ink is wider than the geometry, because the 1.6 mm stroke is really being
  // drawn: bounded above by the geometry plus a mitred stroke on each side.
  expect(box.ink.width).toBeGreaterThan(41)
  expect(box.ink.width).toBeLessThanOrEqual(46.5)
  expect(box.ink.height).toBeGreaterThan(26)
  expect(box.ink.height).toBeLessThanOrEqual(31.5)

  // Hit testing, because no box notices clipping — Playwright's ink box reports a stroke
  // that overflow has cut away, which is the same trap `toBeVisible()` sets. The top edge
  // of this part is at y = 50 mm and its 1.6 mm stroke straddles it, so 0.5 mm above the
  // edge is painted stroke unless something clipped it away, and the element's own box
  // ends at exactly 50: this is the half of every boundary stroke that lives outside it.
  const above = await page.evaluate(() => {
    const hit = document.elementFromPoint(80, 49.5)
    return hit === null ? null : hit.tagName.toLowerCase()
  })
  expect(above).toBe('polygon')
  // The control: 5 mm above the edge is outside the stroke either way, so the assertion
  // above is about the stroke and not about hit testing answering `polygon` everywhere.
  const wellAbove = await page.evaluate(() => {
    const hit = document.elementFromPoint(80, 45)
    return hit === null ? null : hit.tagName.toLowerCase()
  })
  expect(wellAbove).not.toBe('polygon')

  // An outline with no points draws nothing rather than an empty shape.
  await expect(
    page.locator('[data-element-id="guidance-part-empty"] [data-role="points"]'),
  ).toHaveCount(0)
})

test('a part state reaches the drawn shape as stroke, dash and width', async ({ page }) => {
  await gotoWithShapes(page, [MOCK_OUTLINE, MOCK_ARROW])
  // Inherited from the element's server style rather than restated by the browser — so
  // this asserts the whole chain, and a shape drawn with the browser's own defaults
  // (black, no dash, filled) would fail every line of it.
  const drawn = await page
    .locator('[data-element-id="guidance-part-body"] [data-role="points"]')
    .evaluate((node) => {
      const style = getComputedStyle(node)
      return {
        stroke: style.stroke,
        dash: style.strokeDasharray,
        widthPx: Number.parseFloat(style.strokeWidth),
        fill: style.fill,
      }
    })
  expect(drawn.stroke).toBe('rgb(127, 224, 127)')
  // Chromium comma-separates a computed dash array; the numbers are the server's.
  expect(drawn.dash).toBe('12px, 4px')
  expect(drawn.widthPx).toBeGreaterThan(1.5)
  expect(drawn.widthPx).toBeLessThan(1.7)
  // `fill: none` matters: a filled silhouette hides the real part laid inside it.
  expect(drawn.fill).toBe('none')
})

test('a leader line is an open polyline that spans its two points', async ({ page }) => {
  await gotoWithShapes(page, [MOCK_ARROW, MOCK_OUTLINE])
  const box = await shapeBoxes(page, 'guidance-leader-body')
  // Open, not closed: a two-point polygon draws the line twice, and a three-point leader
  // would draw a triangle.
  expect(box.tag).toBe('polyline')
  expect(box.geometry.width).toBeCloseTo(80, 3)
  expect(box.centre.x).toBeGreaterThan(159.5)
  expect(box.centre.x).toBeLessThan(160.5)
  expect(box.centre.y).toBeGreaterThan(99.5)
  expect(box.centre.y).toBeLessThan(100.5)
  // The 1 mm pad `_span_rect` gives a straight leader is padding, not thickness: the drawn
  // line is its stroke. Both sides, so neither an undrawn line nor a 1 mm-thick one passes.
  expect(box.ink.height).toBeGreaterThan(0.2)
  expect(box.ink.height).toBeLessThan(0.9)
  expect(box.ink.width).toBeGreaterThanOrEqual(80)
  expect(box.ink.width).toBeLessThanOrEqual(80.5)
})
