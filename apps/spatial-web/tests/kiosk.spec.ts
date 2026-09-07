import { expect, test, type Page } from '@playwright/test'

// The surface runs on a projector with no keyboard and no window chrome. Every fault this
// file is about is invisible in a screenshot of a maximised developer window: a scrollbar
// eats 15 px off one edge, a white body margin frames the desk in light the projector is
// claiming to have put there, and `toBeVisible()` returns true through all of it.
const SURFACE_PATH = '/surface.html'

// `#surface-root` carries the desk→projector warp, so its own box is never the viewport's.
// `#app` is the unwarped frame the warped tree sits in, and that is what must fill the panel.
const FRAME = '#app'

// Waiting on a drawn element rather than on `#app`: a frame with no size is not "visible",
// so waiting on the thing under test would spend the timeout instead of measuring it.
async function openSurface(page: Page): Promise<void> {
  await page.goto(SURFACE_PATH)
  await page.locator('[data-element-id="dev-backdrop"]').waitFor()
}

test('the surface frame fills the viewport exactly', async ({ page }) => {
  await openSurface(page)
  const box = await page.locator(FRAME).boundingBox()
  const viewport = page.viewportSize()
  expect(box).not.toBeNull()
  expect(viewport).not.toBeNull()
  if (box === null || viewport === null) throw new Error('no box to measure')
  // Both sides: a zero box and an oversized one are both failures, and an element that
  // was never laid out measures 0.
  expect(box.width).toBe(viewport.width)
  expect(box.height).toBe(viewport.height)
  expect(box.width).toBeGreaterThan(0)
  expect(box.height).toBeGreaterThan(0)
  // Top-left, not merely the right size: a body margin offsets the whole desk.
  expect(box.x).toBe(0)
  expect(box.y).toBe(0)
})

test('there is no scrollbar and nothing to scroll to', async ({ page }) => {
  await openSurface(page)
  const metrics = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    scrollHeight: document.documentElement.scrollHeight,
    clientWidth: document.documentElement.clientWidth,
    clientHeight: document.documentElement.clientHeight,
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
  }))
  // A scrollbar makes clientWidth smaller than innerWidth; overflow makes scrollWidth
  // larger than clientWidth. Both are asserted, and both numbers are non-zero.
  expect(metrics.clientWidth).toBe(metrics.innerWidth)
  expect(metrics.clientHeight).toBe(metrics.innerHeight)
  expect(metrics.scrollWidth).toBe(metrics.clientWidth)
  expect(metrics.scrollHeight).toBe(metrics.clientHeight)
  expect(metrics.innerWidth).toBeGreaterThan(0)
  expect(metrics.innerHeight).toBeGreaterThan(0)
})

test('the surround the projector paints is black', async ({ page }) => {
  await openSurface(page)
  const background = await page.evaluate(() =>
    window.getComputedStyle(document.body).backgroundColor,
  )
  // The default is white, so this asserts a choice rather than a default. Light the
  // server never accounted for is light normalization divides the camera frame by.
  expect(background).toBe('rgb(0, 0, 0)')
})

test('the warped scene sits inside the frame it was measured against', async ({ page }) => {
  await page.goto(SURFACE_PATH)
  const element = page.locator('[data-element-id="dev-backdrop"]')
  await element.waitFor()
  const box = await element.boundingBox()
  const viewport = page.viewportSize()
  expect(box).not.toBeNull()
  expect(viewport).not.toBeNull()
  if (box === null || viewport === null) throw new Error('no box to measure')
  // The positive half: the frame is the right size *and* something is drawn in it. A
  // page that rendered nothing would satisfy every assertion above.
  expect(box.width).toBeGreaterThan(1)
  expect(box.height).toBeGreaterThan(1)
  expect(box.x).toBeGreaterThanOrEqual(0)
  expect(box.y).toBeGreaterThanOrEqual(0)
  expect(box.x + box.width).toBeLessThanOrEqual(viewport.width)
  expect(box.y + box.height).toBeLessThanOrEqual(viewport.height)
})
