import { expect, test } from '@playwright/test'
import {
  promotePlanePatch,
  promoteRoomScanPlanePatch,
  promotePlaneSegment,
  promoteRoomScanPlaneSegment,
} from './roomPromotions'
import type { RoomPromotionDeps } from './types'

// Minimal mock for RoomPromotionDeps with spies for setters
function mockDeps(overrides: Partial<RoomPromotionDeps> = {}): RoomPromotionDeps {
  return {
    planePatchSurfaceId: '',
    planePatchSurfaceType: 'floor',
    planeSegmentIndex: '1',
    planeSegmentSurfaceId: '',
    planeSegmentSurfaceType: 'floor',
    roomScanPatchSurfaceId: '',
    roomScanPatchSurfaceType: 'floor',
    roomScanSegmentIndex: '1',
    roomScanSegmentSurfaceId: '',
    roomScanSegmentSurfaceType: 'floor',
    setPlanePatchMessage: () => {},
    setPlaneSegmentMessage: () => {},
    setRoomScanPatchMessage: () => {},
    setRoomScanSegmentMessage: () => {},
    ...overrides,
  }
}

test('promotePlanePatch calls the right endpoint with the right surface id', async () => {
  let fetchedUrl: string | undefined
  let fetchedBody: unknown

  const originalFetch = globalThis.fetch
  try {
    globalThis.fetch = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
      fetchedUrl = url.toString()
      if (init?.body) {
        fetchedBody = JSON.parse(init.body as string)
      }
      return new Response(JSON.stringify({ id: 'promoted-id' }), { status: 200 })
    }

    const deps = mockDeps({ planePatchSurfaceId: 'test-plane-patch-id', planePatchSurfaceType: 'wall' })
    await promotePlanePatch(deps)

    expect(fetchedUrl).toBe('/api/room/point-clouds/plane-patch/promote')
    expect(fetchedBody).toEqual({
      surface_id: 'test-plane-patch-id',
      surface_type: 'wall',
      approved: true,
    })
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('promoteRoomScanPlanePatch calls the right endpoint with the right surface id', async () => {
  let fetchedUrl: string | undefined
  let fetchedBody: unknown

  const originalFetch = globalThis.fetch
  try {
    globalThis.fetch = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
      fetchedUrl = url.toString()
      if (init?.body) {
        fetchedBody = JSON.parse(init.body as string)
      }
      return new Response(JSON.stringify({ id: 'promoted-id' }), { status: 200 })
    }

    const deps = mockDeps({ roomScanPatchSurfaceId: 'test-scan-patch-id', roomScanPatchSurfaceType: 'ceiling' })
    await promoteRoomScanPlanePatch(deps)

    expect(fetchedUrl).toBe('/api/room/scan/plane-patch/promote')
    expect(fetchedBody).toEqual({
      surface_id: 'test-scan-patch-id',
      surface_type: 'ceiling',
      approved: true,
    })
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('promotePlaneSegment calls the right endpoint with the right surface id', async () => {
  let fetchedUrl: string | undefined
  let fetchedBody: unknown

  const originalFetch = globalThis.fetch
  try {
    globalThis.fetch = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
      fetchedUrl = url.toString()
      if (init?.body) {
        fetchedBody = JSON.parse(init.body as string)
      }
      return new Response(JSON.stringify({ id: 'promoted-id' }), { status: 200 })
    }

    const deps = mockDeps({
      planeSegmentSurfaceId: 'test-segment-id',
      planeSegmentSurfaceType: 'table',
      planeSegmentIndex: '3',
    })
    await promotePlaneSegment(deps)

    expect(fetchedUrl).toBe('/api/room/point-clouds/plane-segments/3/promote')
    expect(fetchedBody).toEqual({
      surface_id: 'test-segment-id',
      surface_type: 'table',
      approved: true,
    })
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('promoteRoomScanPlaneSegment calls the right endpoint with the right surface id', async () => {
  let fetchedUrl: string | undefined
  let fetchedBody: unknown

  const originalFetch = globalThis.fetch
  try {
    globalThis.fetch = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
      fetchedUrl = url.toString()
      if (init?.body) {
        fetchedBody = JSON.parse(init.body as string)
      }
      return new Response(JSON.stringify({ id: 'promoted-id' }), { status: 200 })
    }

    const deps = mockDeps({
      roomScanSegmentSurfaceId: 'test-scan-segment-id',
      roomScanSegmentSurfaceType: 'floor',
      roomScanSegmentIndex: '2',
    })
    await promoteRoomScanPlaneSegment(deps)

    expect(fetchedUrl).toBe('/api/room/scan/plane-segments/2/promote')
    expect(fetchedBody).toEqual({
      surface_id: 'test-scan-segment-id',
      surface_type: 'floor',
      approved: true,
    })
  } finally {
    globalThis.fetch = originalFetch
  }
})
