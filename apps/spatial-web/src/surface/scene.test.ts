import { expect, test } from '@playwright/test'
import { applyOps, emptyMirror, orderedElements } from './scene'

test('add op inserts element', () => {
  const mirror = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'a', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } },
  ])
  expect(Object.keys(mirror.elements)).toEqual(['a'])
})

test('remove op deletes element', () => {
  let mirror = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'a', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } },
  ])
  mirror = applyOps(mirror, [{ op: 'remove', id: 'a' }])
  expect(Object.keys(mirror.elements)).toEqual([])
})

test('update op replaces element and bumps version', () => {
  let mirror = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'a', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } },
  ])
  mirror = applyOps(
    mirror,
    [{ op: 'update', element: { id: 'a', kind: 'rect', bounds: { x_mm: 50, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } }],
    7,
  )
  expect(mirror.elements['a'].bounds.x_mm).toBe(50)
  expect(mirror.version).toBe(7)
})

test('applyOps does not mutate original mirror', () => {
  const original = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'a', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } },
  ])
  applyOps(original, [{ op: 'remove', id: 'a' }])
  expect(Object.keys(original.elements)).toEqual(['a'])
})

test('orders elements by z regardless of insertion order', () => {
  const mirror = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'top', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 2 } },
    { op: 'add', element: { id: 'bottom', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 0 } },
  ])
  expect(orderedElements(mirror).map((element) => element.id)).toEqual(['bottom', 'top'])
})

test('breaks z ties by id, matching the server canonical order', () => {
  const mirror = applyOps(emptyMirror(), [
    { op: 'add', element: { id: 'b', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 1 } },
    { op: 'add', element: { id: 'a', kind: 'rect', bounds: { x_mm: 0, y_mm: 0, w_mm: 10, h_mm: 10 }, z: 1 } },
  ])
  expect(orderedElements(mirror).map((element) => element.id)).toEqual(['a', 'b'])
})
