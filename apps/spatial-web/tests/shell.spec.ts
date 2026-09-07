// The desk shell, in a real browser.
//
// Nothing here is a shell component, because there is no shell component: `core/shell/layout.py`
// emits `rect` and `text` elements and `Renderer.tsx` already draws both from server-supplied
// styles. A `Panel.tsx` would put a decision about where a panel goes in the browser, which is
// the one thing the browser is not allowed to hold.
//
// What that leaves is worth testing on its own, and only measurable here: that the millimetres
// the server placed arrive as the pixels it meant, that the paint survives the CSSOM (an unknown
// property is dropped in silence — see `core/shell/paint.py`), that the close target is big
// enough for a fingertip, that z-order puts the chrome above the body, and that the browser adds
// nothing of its own.
//
// The scene is `tests/data/shell-scene.json`, a real `layout` result.
// `tests/test_stage6b_paint.py::test_the_browsers_fixture_is_the_scene_this_server_would_send`
// regenerates and compares it, so these pixel assertions are about this server's desk.
import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test, type Page } from '@playwright/test'

const SURFACE_PATH = '/surface.html'

// One CSS pixel per desk millimetre — `CSS_PX_PER_MM` in `src/surface/Renderer.tsx`. Stated
// here so a change to it fails these numbers rather than silently rescaling the desk.
const PX_PER_MM = 1

// The fingertip minimum Stage 1 settled on, in millimetres, and Stage 6B's exit gate: `layout`
// sizes the close and resize squares to `CHROME_MM`, which is this number. Anything under it is a
// target a dwell cannot reliably land on, and a browser that shrank one would fail here.
const MIN_TARGET_MM = 24

interface Fixture {
  elements: FixtureElement[]
}

interface FixtureElement {
  id: string
  kind: string
  bounds: { x_mm: number; y_mm: number; w_mm: number; h_mm: number }
  z: number
  content: string | null
}

// Read rather than imported: a JSON import needs an import attribute under Node's ESM loader,
// and the fixture is test data, not a module.
const FIXTURE_PATH = resolve(dirname(fileURLToPath(import.meta.url)), 'data/shell-scene.json')
const shellScene = JSON.parse(readFileSync(FIXTURE_PATH, 'utf8')) as Fixture
const ELEMENTS: FixtureElement[] = shellScene.elements
const BODY_ID = 'shell-panel-note-1'
const CHROME_ID = 'shell-chrome-note-1'
const TITLE_ID = 'shell-title-note-1'
const CLOSE_ID = 'shell-close-note-1'
const RESIZE_ID = 'shell-resize-note-1'

function element(id: string): FixtureElement {
  const found = ELEMENTS.find((candidate) => candidate.id === id)
  if (found === undefined) throw new Error(`the fixture has no element ${id}`)
  return found
}

// The scene the mocked server answers `hello` with: the committed shell scene, unwarped, so
// every measurement below is in the renderer's own millimetre-to-pixel scale rather than
// through a projector homography.
async function openShell(page: Page): Promise<void> {
  await page.routeWebSocket('**/ws/surface', (ws) => {
    ws.onMessage((message) => {
      const text = typeof message === 'string' ? message : message.toString('utf8')
      const parsed = JSON.parse(text) as { type?: string }
      if (parsed.type !== 'hello') return
      ws.send(
        JSON.stringify({
          type: 'snapshot',
          version: 1,
          scene: shellScene,
          warp: null,
          server_ms: Date.now(),
        }),
      )
    })
  })
  await page.goto(SURFACE_PATH)
  await page.locator(`[data-element-id="${BODY_ID}"]`).waitFor()
}

interface Box {
  left: number
  top: number
  width: number
  height: number
}

// The node's *rendered* box, not its style: `offsetWidth` includes a border, so a paint that
// grew the element by outlining it instead of insetting the shadow shows up here as extra
// millimetres the placement never agreed to.
async function renderedBox(page: Page, id: string): Promise<Box> {
  return await page.locator(`[data-element-id="${id}"]`).evaluate((node) => {
    const div = node as HTMLElement
    return {
      left: div.offsetLeft,
      top: div.offsetTop,
      width: div.offsetWidth,
      height: div.offsetHeight,
    }
  })
}

function expectedBox(id: string): Box {
  const { bounds } = element(id)
  return {
    left: bounds.x_mm * PX_PER_MM,
    top: bounds.y_mm * PX_PER_MM,
    width: bounds.w_mm * PX_PER_MM,
    height: bounds.h_mm * PX_PER_MM,
  }
}

async function computed(page: Page, id: string, property: string): Promise<string> {
  return await page
    .locator(`[data-element-id="${id}"]`)
    .evaluate(
      (node, name) => getComputedStyle(node as HTMLElement).getPropertyValue(name).trim(),
      property,
    )
}

test('every panel part lands on the millimetres the server placed it at', async ({ page }) => {
  await openShell(page)

  for (const id of [BODY_ID, CHROME_ID, TITLE_ID, CLOSE_ID, RESIZE_ID]) {
    expect(await renderedBox(page, id), id).toEqual(expectedBox(id))
  }
  // The body is the panel the placement reported, in millimetres, and not a default: 160 x 110
  // at 200, 150 is what `resolve_layout` chose, and a renderer that ignored bounds would put
  // every one of the five at the origin with a zero size.
  expect(expectedBox(BODY_ID)).toEqual({ left: 200, top: 150, width: 160, height: 110 })
})

test('the paint the server sent survives into the rendered style', async ({ page }) => {
  await openShell(page)

  // A style key that is not a CSS property is dropped by the CSSOM without a word, which is how
  // six transparent divs once passed for a panel. Each of these is read back from the DOM.
  expect(await computed(page, BODY_ID, 'background-color')).toBe('rgba(12, 12, 12, 0.82)')
  expect(await computed(page, CHROME_ID, 'background-color')).toBe('rgba(28, 28, 28, 0.92)')
  expect(await computed(page, CLOSE_ID, 'background-color')).toBe('rgba(170, 52, 52, 0.92)')

  // Focus is a colour and a width, and the focused panel is outlined *inside* its own box.
  const shadow = await computed(page, BODY_ID, 'box-shadow')
  expect(shadow).toContain('inset')
  expect(shadow).toContain('rgb(127, 224, 127)')
  expect(shadow).toContain('2px')

  // And the role travels as a custom property, which is why it reaches the browser at all.
  expect(await computed(page, BODY_ID, '--shell-role')).toBe('shell-body')
  expect(await computed(page, BODY_ID, '--shell-focused')).toBe('1')
  expect(await computed(page, BODY_ID, '--shell-pinned')).toBe('0')
})

test('the title and the note read as text the operator can see', async ({ page }) => {
  await openShell(page)

  const title = page.locator(`[data-element-id="${TITLE_ID}"]`)
  await expect(title).toHaveText('Torque spec')
  expect(await computed(page, TITLE_ID, 'color')).toBe('rgb(255, 255, 255)')
  expect(await computed(page, TITLE_ID, 'font-size')).toBe('9px')
  // Not wrapped: a second line inside a 24 mm title bar would overlap the note below it.
  expect(await computed(page, TITLE_ID, 'white-space')).toBe('nowrap')

  const lines = ['shell-content-note-1-line-0', 'shell-content-note-1-line-1']
  const texts = await Promise.all(
    lines.map((id) => page.locator(`[data-element-id="${id}"]`).innerText()),
  )
  expect(texts).toEqual(['38 Nm', 'then 42 Nm'])
  // The note's own lines are inside the panel body, in pixels, measured rather than assumed.
  const body = expectedBox(BODY_ID)
  for (const id of lines) {
    const box = await renderedBox(page, id)
    expect(box.top, id).toBeGreaterThanOrEqual(body.top)
    expect(box.top + box.height, id).toBeLessThanOrEqual(body.top + body.height)
    expect(box.left, id).toBeGreaterThanOrEqual(body.left)
    expect(box.left + box.width, id).toBeLessThanOrEqual(body.left + body.width)
  }
})

test('a fingertip has something to land on, inside the panel it belongs to', async ({ page }) => {
  await openShell(page)

  const body = expectedBox(BODY_ID)
  for (const id of [CLOSE_ID, RESIZE_ID]) {
    const box = await renderedBox(page, id)
    expect(box.width, id).toBeGreaterThanOrEqual(MIN_TARGET_MM * PX_PER_MM)
    expect(box.height, id).toBeGreaterThanOrEqual(MIN_TARGET_MM * PX_PER_MM)
    // Bounded above as well: a target the size of the whole panel is not a target.
    expect(box.width, id).toBeLessThan(body.width / 2)
    expect(box.height, id).toBeLessThan(body.height / 2)
    // And it is on the panel, not floating beside it.
    expect(box.left + box.width, id).toBeLessThanOrEqual(body.left + body.width)
    expect(box.top + box.height, id).toBeLessThanOrEqual(body.top + body.height)
  }
  // The close square is in the title bar and the resize square is not: the same corner column,
  // different rows, which is what makes two targets out of one edge.
  const close = await renderedBox(page, CLOSE_ID)
  const resize = await renderedBox(page, RESIZE_ID)
  expect(close.left).toBe(resize.left)
  expect(resize.top).toBeGreaterThan(close.top + close.height)
})

test('the chrome is drawn above the body, in the order the server ranked it', async ({ page }) => {
  await openShell(page)

  const ordered = await page
    .locator('#surface-root > div')
    .evaluateAll((nodes) => nodes.map((node) => node.getAttribute('data-element-id')))

  // Painted last is painted on top, so DOM order must follow ascending z. Compared against the
  // fixture's own ranking rather than a hand-written list.
  const byZ = [...ELEMENTS].sort((a, b) => a.z - b.z).map((item) => item.id)
  expect(ordered).toEqual(byZ)
  expect(ordered.indexOf(CLOSE_ID)).toBeGreaterThan(ordered.indexOf(CHROME_ID))
  expect(ordered.indexOf(CHROME_ID)).toBeGreaterThan(ordered.indexOf(BODY_ID))
  // The browser adds nothing: seven elements were sent and seven are on the desk.
  expect(ordered).toHaveLength(7)
  expect(ELEMENTS).toHaveLength(7)
})
