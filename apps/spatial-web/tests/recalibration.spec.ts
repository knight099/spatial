import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, test } from '@playwright/test'

import { rootWarp } from './support/surfaceWarp'

// The one test that runs a real recalibration through the real server into a real browser.
//
// Stage 0 tested warp delivery at the contract only: the hub was asked what it would send,
// and a mocked socket was asked what the renderer did with it. Nothing joined the two, so a
// warp could have been derived correctly, sent correctly, and still never reach the desk.
// Stage 0 had nothing real to change — the only warp in the system was a development
// constant. Task 2 makes the warp a measurement, so there is finally something to change.

const SERVER = 'http://127.0.0.1:8000'

// `import.meta.dirname`, not `__dirname`: the package is `"type": "module"`. The directory is
// redirected by playwright.config.ts into the gitignored test-results tree, so seeding
// intrinsics here cannot touch the operator's real configs/calibration.
const CALIBRATION_DIRECTORY = resolve(
  import.meta.dirname,
  '../../../test-results/playwright-calibration',
)

// `POST /api/calibration/planar` refuses with 409 unless intrinsics for the camera are
// saved, and it reads them from the repository per request — so writing the file is enough,
// no restart. Producing them the honest way needs a ChArUco board in front of the camera,
// which a simulated camera cannot show; seeding the file is the only route that leaves the
// assertion at full strength. `settings.simulation` defaults to true, so the camera id is
// deterministic.
const CAMERA_ID = 'sim-rgb-camera'

// Two calibrations, not one, because `reuseExistingServer` means the server may already hold
// the calibration a previous run installed. Establishing the first state inside the test is
// what makes the change assertion mean something on the second run as well as the first.
//
// desk_points are metres, projector_points are projector pixels. Both quadrilaterals are
// deliberately not affine: an affine warp computes to `matrix(...)` in Chrome, and
// renderer.spec.ts reads the computed style for `matrix3d`.
function calibrationRequest(
  calibrationId: string,
  projectorPoints: number[][],
): Record<string, unknown> {
  return {
    calibration_id: calibrationId,
    desk_id: 'desk-1',
    projector_id: 'projector-1',
    camera_points: [
      [100, 100],
      [500, 100],
      [500, 300],
      [100, 300],
    ],
    desk_points: [
      [0, 0],
      [1, 0],
      [1, 0.5],
      [0, 0.5],
    ],
    projector_points: projectorPoints,
  }
}

const FIRST = calibrationRequest('stage1-live-recalibration-a', [
  [200, 120],
  [1200, 200],
  [1100, 620],
  [300, 540],
])

const SECOND = calibrationRequest('stage1-live-recalibration-b', [
  [260, 150],
  [1180, 120],
  [1240, 700],
  [220, 600],
])

// What each calibration must become on the root: matrix3d in column-major order, desk
// millimetres in, projector pixels out, composed from the same homography the server fits.
//
// These numbers are the metre/millimetre seam under test. The homography maps metres, so its
// first entry is 944.19 pixels per metre; the scene is millimetres, so the transform's first
// entry must be 0.944 pixels per millimetre. Dropping the conversion leaves a desk drawn a
// thousand times too large — and it would still be a valid matrix3d, still change on
// recalibration, and still pass an assertion that only checked that something changed.
const FIRST_WARP = [
  0.944186047, 0.070697674, 0, -4.6511628e-5,
  0.346511628, 1.10372093, 0, 4.88372093e-4,
  0, 0, 1, 0,
  200, 120, 0, 1,
]

const SECOND_WARP = [
  0.67295765, -0.055122951, 0, -2.09358e-4,
  -0.117718579, 0.797131148, 0, -1.71448e-4,
  0, 0, 1, 0,
  260, 150, 0, 1,
]

// Four decimals, not more: the CSSOM rounds what it serialises, so reading the transform back
// gives 1.10372 where the server composed 1.10372093. That tolerance is five orders of
// magnitude tighter than the error this is here to catch — a dropped metre conversion moves
// the first entry from 0.944 to 944.
const WARP_PRECISION = 4

function expectWarp(actual: number[] | null, expected: number[]): void {
  expect(actual).not.toBeNull()
  expect(actual).toHaveLength(16)
  for (const [index, entry] of expected.entries()) {
    expect(actual?.[index] ?? Number.NaN).toBeCloseTo(entry, WARP_PRECISION)
  }
}

test('a real recalibration reaches the transform on an already-connected projector', async ({
  page,
  request,
}) => {
  mkdirSync(CALIBRATION_DIRECTORY, { recursive: true })
  writeFileSync(
    resolve(CALIBRATION_DIRECTORY, `${CAMERA_ID}.intrinsics.json`),
    JSON.stringify({
      camera_id: CAMERA_ID,
      image_size: [640, 480],
      matrix: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      distortion_coefficients: [],
      reprojection_error_px: 0,
    }),
    'utf8',
  )

  const first = await request.post(`${SERVER}/api/calibration/planar`, { data: FIRST })
  // The body, not just the code: a 409 here means the intrinsics seeding above stopped
  // working, and that should say so rather than surface as a warp that never changed.
  expect(first.status(), await first.text()).toBe(200)

  await page.goto('/surface.html')
  await page.waitForFunction(() => window.__spatialMetrics.frames > 0)

  // The projector is connected and warped by the first calibration before anything
  // recalibrates. Asserted entry by entry, so the change below is a warp being replaced
  // rather than a warp appearing — and so a desk drawing unwarped fails here.
  const before = await rootWarp(page)
  expectWarp(before, FIRST_WARP)

  // No reload, no reconnect: the socket that was open before this POST is the one that must
  // carry the new warp.
  const second = await request.post(`${SERVER}/api/calibration/planar`, { data: SECOND })
  expect(second.status(), await second.text()).toBe(200)

  await expect.poll(() => rootWarp(page), { timeout: 5000 }).not.toEqual(before)
  expectWarp(await rootWarp(page), SECOND_WARP)

  // The server agrees with the browser: the snapshot route derives the same warp from the
  // same calibration, so the transform on the desk is the one the server decided.
  const snapshot = await request.get(`${SERVER}/api/surface/snapshot`)
  expect(snapshot.status()).toBe(200)
  const served = (await snapshot.json()) as { warp: number[] | null }
  expectWarp(served.warp, SECOND_WARP)
})
