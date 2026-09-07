import { expect, test } from '@playwright/test'
import { computeStyleDiff, elementPoints, warpTransform } from './Renderer'
import type { SceneElement } from './scene'

test('removes properties absent in new element style', () => {
  const currentProperties = ['background', 'color', 'font-size']
  const elementStyle = { color: 'white' }
  const { toRemove, toSet } = computeStyleDiff(currentProperties, elementStyle)
  expect(toRemove).toContain('background')
  expect(toRemove).toContain('font-size')
  expect(toRemove).not.toContain('color')
  expect(toSet).toEqual({ color: 'white' })
})

test('sets properties present in element style and does not remove them', () => {
  const currentProperties = ['color']
  const elementStyle = { color: 'red', background: 'blue' }
  const { toRemove, toSet } = computeStyleDiff(currentProperties, elementStyle)
  expect(toRemove).toEqual([])
  expect(toSet).toEqual({ color: 'red', background: 'blue' })
})

test('never removes or sets geometry properties', () => {
  const currentProperties = ['left', 'top', 'background']
  const elementStyle = { left: '100', top: '50', color: 'white' }
  const { toRemove, toSet } = computeStyleDiff(currentProperties, elementStyle)
  // Geometry properties are skipped in both directions
  expect(toRemove).not.toContain('left')
  expect(toRemove).not.toContain('top')
  expect(toRemove).toContain('background')
  expect(toSet).not.toHaveProperty('left')
  expect(toSet).not.toHaveProperty('top')
  expect(toSet).toHaveProperty('color')
})

test('handles undefined element style as empty object', () => {
  const currentProperties = ['background', 'color']
  const { toRemove, toSet } = computeStyleDiff(currentProperties, undefined)
  expect(toRemove).toEqual(['background', 'color'])
  expect(toSet).toEqual({})
})

test('warpTransform returns matrix3d for 16-element array', () => {
  const warp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  const transform = warpTransform(warp)
  expect(transform).toBe('matrix3d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)')
})

test('warpTransform returns undefined for null warp', () => {
  const transform = warpTransform(null)
  expect(transform).toBeUndefined()
})

test('warpTransform returns undefined for wrong-length warp', () => {
  // 15 elements instead of 16
  const shortWarp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
  expect(warpTransform(shortWarp)).toBeUndefined()

  // 17 elements instead of 16
  const longWarp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
  expect(warpTransform(longWarp)).toBeUndefined()

  // Empty array
  expect(warpTransform([])).toBeUndefined()
})

// `style.points` is guidance geometry, and the only thing that decides an outline's shape.
// A non-string or blank value means the server drew nothing, which must draw nothing here
// rather than an empty shape — the same rule the pointer ring follows for `progress`.
function shapeWith(style: Record<string, string | number | boolean>): SceneElement {
  return { id: 'p', kind: 'outline', bounds: { x_mm: 0, y_mm: 0, w_mm: 5, h_mm: 5 }, z: 1, style }
}

test('reads a points string the server sent, verbatim', () => {
  expect(elementPoints(shapeWith({ points: '0,0 4,0 4,3' }))).toBe('0,0 4,0 4,3')
})

test('treats an absent, blank or non-string points value as nothing to draw', () => {
  expect(elementPoints(shapeWith({ stroke: 'red' }))).toBeNull()
  expect(elementPoints(shapeWith({ points: '' }))).toBeNull()
  expect(elementPoints(shapeWith({ points: '   ' }))).toBeNull()
  // A number would stringify to something SVG accepts, which is the dangerous case.
  expect(elementPoints(shapeWith({ points: 4 }))).toBeNull()
  expect(
    elementPoints({ id: 'p', kind: 'outline', bounds: { x_mm: 0, y_mm: 0, w_mm: 5, h_mm: 5 }, z: 1 }),
  ).toBeNull()
})
