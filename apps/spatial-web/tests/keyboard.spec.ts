// The projected keyboard, in a real browser.
//
// There is no `Keyboard.tsx`, for the same reason there is no `Panel.tsx`: `core/input/feedback.py`
// emits `rect`, `text` and `ring` elements and `Renderer.tsx` already draws all three from
// server-supplied styles. A keyboard component would put the dwell timer, the flash timer and the
// key labels in the browser — three decisions the desk owns.
//
// What is left is only measurable here: that each key lands on the millimetres the server placed
// it at, that a key's own paint does not grow it past those millimetres (a border would, and
// `surface.html` sets no `box-sizing`), that the dwell progress the server computed reaches the
// arc rather than being recomputed, that the press flash is visible over the key it reports, and
// that a key says the character it would type.
//
// The scene is `tests/data/keyboard-scene.json`, a real `keyboard_elements` result taken at the
// instant `h` fired. `tests/test_stage7_feedback.py::test_the_browsers_fixture_is_the_keyboard_this_server_would_send`
// regenerates and compares it, so these pixel assertions are about this server's keyboard.
import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test, type Page } from '@playwright/test'

const SURFACE_PATH = '/surface.html'

// One CSS pixel per desk millimetre — `CSS_PX_PER_MM` in `src/surface/Renderer.tsx`.
const PX_PER_MM = 1

// The band `core/input/layout.py` sizes a key into on a well-calibrated desk. Stated from both
// sides: a 4 mm key is unhittable and a 40 mm one wastes the desk, and
// `tests/test_stage7_layout.py` is what ties the number to the calibration error.
const MIN_KEY_MM = 12
const MAX_KEY_MM = 24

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
const FIXTURE_PATH = resolve(dirname(fileURLToPath(import.meta.url)), 'data/keyboard-scene.json')
const keyboardScene = JSON.parse(readFileSync(FIXTURE_PATH, 'utf8')) as Fixture
const ELEMENTS: FixtureElement[] = keyboardScene.elements

const PRESSED_ID = 'key-h'
const DWELL_ID = 'keyboard-dwell'
const FLASH_ID = 'keyboard-flash'
const SUGGESTION_ID = 'keyboard-suggestion-0'
const KEYS = ELEMENTS.filter((candidate) => candidate.id.startsWith('key-'))

function element(id: string): FixtureElement {
  const found = ELEMENTS.find((candidate) => candidate.id === id)
  if (found === undefined) throw new Error(`the fixture has no element ${id}`)
  return found
}

async function openKeyboard(page: Page): Promise<void> {
  await page.routeWebSocket('**/ws/surface', (ws) => {
    ws.onMessage((message) => {
      const text = typeof message === 'string' ? message : message.toString('utf8')
      const parsed = JSON.parse(text) as { type?: string }
      if (parsed.type !== 'hello') return
      ws.send(
        JSON.stringify({
          type: 'snapshot',
          version: 1,
          scene: keyboardScene,
          warp: null,
          server_ms: Date.now(),
        }),
      )
    })
  })
  await page.goto(SURFACE_PATH)
  await page.locator(`[data-element-id="${PRESSED_ID}"]`).waitFor()
}

interface Box {
  left: number
  top: number
  width: number
  height: number
}

// The node's *rendered* box: `offsetWidth` includes a border, so a key painted with an outline
// instead of an inset shadow shows up here as extra millimetres the layout never agreed to.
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

test('every key lands on the millimetres the server placed it at, and no bigger', async ({
  page,
}) => {
  await openKeyboard(page)

  expect(KEYS.length).toBeGreaterThan(28)
  for (const key of KEYS) {
    const box = await renderedBox(page, key.id)
    const want = expectedBox(key.id)
    // `offsetLeft` is an integer, and a key centred on a half-millimetre column really does land
    // on a whole pixel — so half a pixel of rounding is allowed and nothing more.
    expect(Math.abs(box.left - want.left), key.id).toBeLessThanOrEqual(0.5)
    expect(Math.abs(box.top - want.top), key.id).toBeLessThanOrEqual(0.5)
    expect(Math.abs(box.width - want.width), key.id).toBeLessThanOrEqual(0.5)
    expect(Math.abs(box.height - want.height), key.id).toBeLessThanOrEqual(0.5)
  }
  // One key measured exactly, so the tolerance above is not carrying the whole assertion: `q` is
  // the top-left letter, and the fixture puts the board at 40, 76 on the desk.
  expect(await renderedBox(page, 'key-q')).toEqual({ left: 40, top: 76, width: 17, height: 17 })
  // The letter keys are square and inside the band a fingertip can land on, bounded both ways.
  const letter = expectedBox('key-q')
  expect(letter.width).toBe(letter.height)
  expect(letter.width).toBeGreaterThanOrEqual(MIN_KEY_MM * PX_PER_MM)
  expect(letter.width).toBeLessThanOrEqual(MAX_KEY_MM * PX_PER_MM)
  // And the space bar is the wide one, so the row spans really did reach the browser.
  expect(expectedBox('key-space').width).toBeGreaterThan(letter.width * 4)
})

test('a key says the character it would type', async ({ page }) => {
  await openKeyboard(page)

  await expect(page.locator(`[data-element-id="key-a"]`)).toHaveText('a')
  await expect(page.locator(`[data-element-id="key-q"]`)).toHaveText('q')
  expect(await computed(page, 'key-a', 'color')).toBe('rgb(255, 255, 255)')
  expect(await computed(page, 'key-a', 'font-size')).toBe('9px')
  // Not wrapped and not spilling: a second line inside a 17 mm key would overlap the row below.
  expect(await computed(page, 'key-a', 'white-space')).toBe('nowrap')
  expect(await computed(page, 'key-a', 'overflow')).toBe('hidden')
})

test('the key being pressed is lit in two channels, not by a hue alone', async ({ page }) => {
  await openKeyboard(page)

  // The active key's own fill differs from a resting key's, and the role travels as a custom
  // property — which is the only reason either reaches the browser at all.
  expect(await computed(page, PRESSED_ID, 'background-color')).toBe('rgba(52, 52, 52, 0.94)')
  expect(await computed(page, 'key-q', 'background-color')).toBe('rgba(28, 28, 28, 0.92)')
  expect(await computed(page, PRESSED_ID, '--key-active')).toBe('1')
  expect(await computed(page, 'key-q', '--key-active')).toBe('0')
  expect(await computed(page, PRESSED_ID, '--key-role')).toBe('key')

  // The edge is an inset shadow rather than a border, so it cannot grow the key.
  const shadow = await computed(page, PRESSED_ID, 'box-shadow')
  expect(shadow).toContain('inset')
  expect(await computed(page, PRESSED_ID, 'border-top-width')).toBe('0px')
})

test('the dwell arc is the progress the server computed', async ({ page }) => {
  await openKeyboard(page)

  const ring = page.locator(`[data-element-id="${DWELL_ID}"]`)
  await expect(ring).toBeAttached()
  // The ring sits exactly over the key it belongs to.
  expect(await renderedBox(page, DWELL_ID)).toEqual(expectedBox(PRESSED_ID))
  expect(await computed(page, DWELL_ID, 'opacity')).toBe('1')

  const arc = ring.locator('circle[data-role="progress"]')
  const dash = await arc.getAttribute('stroke-dasharray')
  expect(dash).not.toBeNull()
  const [drawn, circumference] = (dash as string).split(' ').map(Number)
  // The fixture was taken at a completed dwell, so the arc is the whole circle. Bounded both
  // ways: a browser that ignored `progress` would draw zero, and one that recomputed it from a
  // timer of its own would not land on the circumference.
  expect(circumference).toBeGreaterThan(0)
  expect(drawn).toBeGreaterThan(circumference * 0.98)
  expect(drawn).toBeLessThanOrEqual(circumference)
})

test('the press flash is visible over the key it reports', async ({ page }) => {
  await openKeyboard(page)

  expect(await renderedBox(page, FLASH_ID)).toEqual(expectedBox(PRESSED_ID))
  expect(await computed(page, FLASH_ID, 'opacity')).toBe('1')
  expect(await computed(page, FLASH_ID, 'background-color')).toBe('rgba(127, 224, 127, 0.85)')
  // Above the key it covers, so the flash is not painted underneath it. `z` reaches the browser as
  // document order (`src/surface/scene.ts` sorts by it), so that is what is measured.
  expect(element(FLASH_ID).z).toBeGreaterThan(element(PRESSED_ID).z)
  const order = await page.locator('#surface-root [data-element-id]').evaluateAll((nodes) =>
    nodes.map((node) => (node as HTMLElement).dataset.elementId ?? ''),
  )
  const positions = [PRESSED_ID, DWELL_ID, FLASH_ID].map((id) => order.indexOf(id))
  expect(positions[0]).toBeGreaterThanOrEqual(0)
  expect(positions[0]).toBeLessThan(positions[1])
  expect(positions[1]).toBeLessThan(positions[2])
  // The flash is last of all, so nothing the server sent paints over it.
  expect(positions[2]).toBe(order.length - 1)
})

test('a suggestion is a word above the keys, not a blank target', async ({ page }) => {
  await openKeyboard(page)

  const slot = page.locator(`[data-element-id="${SUGGESTION_ID}"]`)
  await expect(slot).toHaveText('bolt')
  const box = await renderedBox(page, SUGGESTION_ID)
  const topRow = Math.min(...KEYS.map((key) => key.bounds.y_mm * PX_PER_MM))
  expect(box.top + box.height).toBeLessThanOrEqual(topRow)
  // A real target: wide enough for a dwell, and it is the only slot, because the other two
  // suggestions do not exist and an empty slot is not drawn.
  expect(box.width).toBeGreaterThan(MIN_KEY_MM * PX_PER_MM * 2)
  expect(box.height).toBeGreaterThan(MIN_KEY_MM * PX_PER_MM)
  await expect(page.locator('[data-element-id^="keyboard-suggestion-"]')).toHaveCount(1)
})

test('the browser adds nothing of its own to the keyboard', async ({ page }) => {
  await openKeyboard(page)

  // Exactly the elements the server sent — a keyboard the browser decorated would have more.
  await expect(page.locator('#surface-root [data-element-id]')).toHaveCount(ELEMENTS.length)
  expect(ELEMENTS.length).toBe(KEYS.length + 3)
})
