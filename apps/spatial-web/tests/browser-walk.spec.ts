// The DevTools adapter's JavaScript, run in a real browser against a real page.
//
// `providers/browser/cdp.py` sends four scripts to a page: the walk that describes its controls,
// and the three bodies that click, focus and measure one of them. Nothing in the Python suite can
// execute any of them — `tests/test_stage10_browser_host.py` asserts what the adapter does with the
// answers, and stubs the transport that would carry the question. So the walk itself, the
// fingerprint both sides depend on, and the overlay check that decides whether a click is safe had
// no coverage at all until this file. That is the same gap `keyboard.spec.ts` exists to close for
// the projected keyboard.
//
// The scripts are not reimplemented here. They are read out of the production module by asking
// Python to compose them exactly as `DevToolsBrowser` would — including `_match_js`'s wrapper — so a
// change to the adapter changes what this file evaluates, and a drifting copy cannot pass.
import { execFileSync } from 'node:child_process'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test, type Page } from '@playwright/test'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..')

// A page with the shapes the walk has to sort out: two named buttons, one hidden, one with no
// extent at all (padding and border zeroed too — a bare `width:0` button still measures a couple of
// pixels of border, which is the sort of thing only a real browser tells you), one unnamed div that
// is not a control, a field to type into, and a div that is a control by role alone.
const FIXTURE = `<!doctype html><html><body style="margin:0">
  <button aria-label="Submit" style="position:absolute;left:10px;top:20px;width:80px;height:24px">go</button>
  <button aria-label="Cancel" style="position:absolute;left:10px;top:60px;width:80px;height:24px">no</button>
  <button aria-label="Hidden" style="visibility:hidden">h</button>
  <button aria-label="Flat" style="width:0;height:0;padding:0;border:0"></button>
  <div>not a control</div>
  <input placeholder="Serial" style="position:absolute;left:10px;top:100px;width:120px;height:24px">
  <div role="link" aria-label="Docs" style="position:absolute;left:10px;top:140px;width:60px;height:20px">Docs</div>
</body></html>`

interface Descriptor {
  handle: string
  role: string
  label: string
  bounds: [number, number, number, number]
  enabled: boolean
}

interface Refusable {
  ok: boolean
  why?: string
  x?: number
  y?: number
  length?: number
}

/** A script composed by the production module, printed verbatim. */
function script(expression: string): string {
  const program = [
    'import sys',
    'from providers.browser import cdp',
    `sys.stdout.write(${expression})`,
  ].join('\n')
  return execFileSync('python3', ['-c', program], { cwd: REPO, encoding: 'utf-8' })
}

/** The three constants the adapter's own names for its refusals. Read, not restated. */
function refusal(name: 'NO_MATCH' | 'AMBIGUOUS' | 'COVERED'): string {
  return script(`cdp.${name}`)
}

async function walk(page: Page): Promise<Descriptor[]> {
  await page.setContent(FIXTURE)
  return page.evaluate<Descriptor[]>(script('cdp._READ_JS'))
}

function handleFor(found: Descriptor[], label: string): string {
  const match = found.find((item) => item.label === label)
  expect(match, `no element labelled ${label}`).toBeTruthy()
  return (match as Descriptor).handle
}

test('the walk describes every control a person can reach and nothing else', async ({ page }) => {
  const found = await walk(page)
  // Exactly the four that are visible, sized and named. Both sides: a walk that returned the
  // hidden and extentless buttons would be six, and one that returned nothing would be 0.
  expect(found.map((item) => item.label).sort()).toEqual(['Cancel', 'Docs', 'Serial', 'Submit'])
  expect(found.map((item) => item.role).sort()).toEqual(['button', 'button', 'input', 'link'])
  // The rectangle is the page's own, in CSS pixels, and it is measured rather than defaulted.
  const submit = found.find((item) => item.label === 'Submit') as Descriptor
  expect(submit.bounds).toEqual([10, 20, 80, 24])
  expect(submit.enabled).toBe(true)
  // No field's content travels — the rule the whole adapter rests on, asserted in the browser.
  await page.fill('input', 'ABC123')
  const after = (await page.evaluate<Descriptor[]>(script('cdp._READ_JS'))).find(
    (item) => item.label === 'Serial',
  ) as Descriptor
  expect(JSON.stringify(after)).not.toContain('ABC123')
  expect(Object.keys(after).sort()).toEqual(['bounds', 'enabled', 'handle', 'label', 'role'])
})

test('a handle is stable across reads and different for different controls', async ({ page }) => {
  const first = await walk(page)
  const second = await page.evaluate<Descriptor[]>(script('cdp._READ_JS'))
  expect(second.map((item) => item.handle)).toEqual(first.map((item) => item.handle))
  // Sixteen hexadecimal characters, which is what `_FINGERPRINT` on the Python side requires, and
  // distinct per control — a hash that collided would make every action ambiguous.
  for (const item of first) expect(item.handle).toMatch(/^[0-9a-f]{16}$/)
  expect(new Set(first.map((item) => item.handle)).size).toBe(first.length)
})

test('a matched element yields its own centre point', async ({ page }) => {
  const found = await walk(page)
  const handle = handleFor(found, 'Submit')
  const answer = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handle)}, cdp._CLICK_BODY)`),
  )
  expect(answer.ok).toBe(true)
  // The centre of [10, 20, 80, 24]: computed by the page, not by this test's arithmetic being
  // copied from the script.
  expect(answer.x).toBe(50)
  expect(answer.y).toBe(32)
})

test('nothing is clicked through an overlay that arrived after the read', async ({ page }) => {
  const found = await walk(page)
  const handle = handleFor(found, 'Submit')
  await page.evaluate(() => {
    const cover = document.createElement('div')
    cover.setAttribute('style', 'position:absolute;left:0;top:0;width:300px;height:300px')
    document.body.appendChild(cover)
  })
  const answer = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handle)}, cdp._CLICK_BODY)`),
  )
  expect(answer.ok).toBe(false)
  expect(answer.why).toBe(refusal('COVERED'))
  expect(answer.x).toBeUndefined()
})

test('a handle that no longer describes anything refuses, and two matches refuse differently', async ({
  page,
}) => {
  const found = await walk(page)
  const handle = handleFor(found, 'Cancel')
  // The label changes, so the fingerprint no longer matches: a page that moved on refuses rather
  // than acting on whatever is there now.
  await page.evaluate(() => {
    document.querySelectorAll('button')[1]?.setAttribute('aria-label', 'Cancel order')
  })
  const gone = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handle)}, cdp._CLICK_BODY)`),
  )
  expect(gone.ok).toBe(false)
  expect(gone.why).toBe(refusal('NO_MATCH'))

  // Two controls with the same role, name and rectangle fingerprint identically, which is the
  // ambiguity the adapter refuses instead of picking one.
  await page.setContent(`<!doctype html><html><body style="margin:0">
    <button aria-label="Delete" style="position:absolute;left:10px;top:20px;width:80px;height:24px">a</button>
    <button aria-label="Delete" style="position:absolute;left:10px;top:20px;width:80px;height:24px">b</button>
  </body></html>`)
  const twins = await page.evaluate<Descriptor[]>(script('cdp._READ_JS'))
  expect(new Set(twins.map((item) => item.handle)).size).toBe(1)
  const ambiguous = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(twins[0].handle)}, cdp._CLICK_BODY)`),
  )
  expect(ambiguous.ok).toBe(false)
  expect(ambiguous.why).toBe(refusal('AMBIGUOUS'))
})

test('focusing a field selects it, and only its length is ever reported back', async ({ page }) => {
  const found = await walk(page)
  const handle = handleFor(found, 'Serial')
  await page.fill('input', 'OLD')
  const focused = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handle)}, cdp._FOCUS_BODY)`),
  )
  expect(focused.ok).toBe(true)
  // Selected, so what is typed next replaces rather than appends — which is what makes the length
  // check downstream mean "the field holds what we typed".
  const selected = await page.evaluate(() => {
    const field = document.querySelector('input') as HTMLInputElement
    return field.value.slice(field.selectionStart ?? 0, field.selectionEnd ?? 0)
  })
  expect(selected).toBe('OLD')

  await page.keyboard.type('NEW1')
  const held = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handle)}, cdp._LENGTH_BODY)`),
  )
  expect(held.ok).toBe(true)
  expect(held.length).toBe(4)
  // A length, and no characters: the answer carries nothing but `ok` and the count.
  expect(Object.keys(held).sort()).toEqual(['length', 'ok'])
  expect(JSON.stringify(held)).not.toContain('NEW1')
})

test('a control with no value at all reports a length of minus one rather than zero', async ({
  page,
}) => {
  const found = await walk(page)
  const held = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handleFor(found, 'Docs'))}, cdp._LENGTH_BODY)`),
  )
  // A div has no `value` property at all, and the adapter treats "cannot read" as its own answer:
  // `fill` refuses on `-1`, where a `0` would read as an empty field it had just emptied. Note that
  // a `<button>` is *not* this case — its `value` is `""`, so it answers 0 — which is why the
  // element here is one with no such property rather than merely one nobody types into.
  expect(held.length).toBe(-1)
  const button = await page.evaluate<Refusable>(
    script(`cdp._match_js(${JSON.stringify(handleFor(found, 'Submit'))}, cdp._LENGTH_BODY)`),
  )
  expect(button.length).toBe(0)
})
