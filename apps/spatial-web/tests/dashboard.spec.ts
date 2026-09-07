import { expect, test } from '@playwright/test'
import type { CalibrationSession, InteractionStatus, WorkflowStatus } from '../src/dashboard/types'

// A workflow that is loaded and ready to approve. Without it the Approve SOP button is
// disabled by its `stage !== 'ready'` gate, and asserting "disabled" would prove nothing
// about the sign-in gate this file is here to test.
const READY_SOP: WorkflowStatus = {
  stage: 'ready',
  title: 'Torque check',
  steps: [
    { index: 1, instruction: 'Set the wrench' },
    { index: 2, instruction: 'Torque the bolt' },
  ],
  current_step: null,
  expected_visible_objects: [],
  safety_note: 'Approved by a human before projection.',
}

// The dashboard has no unit coverage and this task moves ~1500 lines of it. This spec is
// the only thing that will notice if a panel stops rendering, so it asserts every panel
// heading rather than a representative sample.
const PANEL_HEADINGS = [
  'Camera Debug View',
  'Diagnostics',
  'Fusion Health',
  'Camera & Display',
  'Room Model',
  'Camera Calibration',
  'Multi-Camera Pose',
  'Planar Calibration',
  'Interactive Surface',
  'Spatial Assistant',
  'QR + OCR',
  'Scene Goal',
  'Projection Agent',
  'SOP Workflow',
  'Tracked Objects',
]

test('the operator dashboard renders its shell', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Spatial', exact: true })).toBeVisible()
  await expect(page.locator('.system-state')).toContainText(/Camera online|Simulation mode/)
  await expect(page.locator('footer')).toContainText('Deterministic RGB perception')
})

test('every panel heading is present', async ({ page }) => {
  await page.goto('/')
  for (const heading of PANEL_HEADINGS) {
    await expect(page.getByRole('heading', { name: heading, exact: true })).toBeVisible()
  }
})

test('the projector surface link points at the renderer, not the retired JPEG route', async ({
  page,
}) => {
  await page.goto('/')
  const links = page.locator('a.board-link')
  const count = await links.count()
  for (let index = 0; index < count; index += 1) {
    // Task 14a retired GET /api/projection/surface; a link to it would 404.
    expect(await links.nth(index).getAttribute('href')).not.toContain('/api/projection/surface')
  }
})

test('the Interactive Surface panel guards the projector surface behind projectionReady', async ({
  page,
}) => {
  await page.goto('/')
  // Fetch the same session endpoint that projectionReady derives from
  const response = await page.request.get('/api/calibration/charuco/session')
  const session = response.ok() ? await response.json() : null
  const hasPlanarCalibration = session?.planar_calibration != null

  // Find the Interactive Surface panel by its class
  const surfacePanel = page.locator('article.projection-panel')
  const statusLabel = surfacePanel.locator('.item-count')

  if (hasPlanarCalibration) {
    await expect(statusLabel).toHaveText('Ready')
    // The surface link must be present
    const surfaceLink = surfacePanel.locator('a.board-link[href="/surface.html"]')
    await expect(surfaceLink).toBeVisible()
  } else {
    await expect(statusLabel).toHaveText('Needs mapping')
    // The surface link must not be present
    const surfaceLink = surfacePanel.locator('a.board-link[href="/surface.html"]')
    await expect(surfaceLink).toHaveCount(0)
  }
})

test('the workspace has exactly one sidebar containing all 14 panels', async ({ page }) => {
  await page.goto('/')
  // Exactly one sidebar page-wide (catches both sibling and nested duplicates)
  const allSidebars = page.locator('aside.sidebar')
  await expect(allSidebars).toHaveCount(1)

  // Exactly one sidebar as a direct child of .workspace (catches sibling duplicates)
  const sidebar = page.locator('.workspace > aside.sidebar')
  await expect(sidebar).toHaveCount(1)

  // .workspace has exactly two direct element children: the stage panel and the sidebar
  const workspaceChildren = page.locator('.workspace > *')
  await expect(workspaceChildren).toHaveCount(2)

  // All 14 panel headings are inside the sidebar
  const sidebarHeadings = page.locator('aside.sidebar h2')
  await expect(sidebarHeadings).toHaveCount(14)
})

test('the Interactive Surface panel guards both projection buttons behind projectionReady', async ({
  page,
}) => {
  await page.goto('/')
  // Fetch the same session endpoint that projectionReady derives from
  const response = await page.request.get('/api/calibration/charuco/session')
  const session = response.ok() ? await response.json() : null
  const hasPlanarCalibration = session?.planar_calibration != null

  // Find the Interactive Surface panel
  const surfacePanel = page.locator('article.projection-panel')
  const restoreButton = surfacePanel.getByRole('button', {
    name: 'Restore saved agent layout',
  })
  const startValidationButton = surfacePanel.getByRole('button', {
    name: 'Start live validation',
  })

  if (hasPlanarCalibration) {
    // Both buttons should be enabled when projection is ready (unless other conditions apply)
    // restoreButton is also gated by agentPending, so we check it's not disabled by projectionReady
    // startValidationButton is also gated by validation.active, so we check baseline state
    await expect(startValidationButton).not.toBeDisabled()
  } else {
    // Both buttons must be disabled when projection is not ready
    await expect(restoreButton).toBeDisabled()
    await expect(startValidationButton).toBeDisabled()
  }
})

test('the Interactive Surface panel shows Ready state with anchor and enabled buttons', async ({
  page,
}) => {
  // Intercept the calibration session endpoint with a synthetic response containing planar_calibration
  await page.route('/api/calibration/charuco/session', async (route) => {
    const syntheticSession: CalibrationSession = {
      active: false,
      observation_count: 15,
      minimum_observations: 10,
      last_corner_count: 64,
      intrinsics: {
        reprojection_error_px: 0.42,
      },
      planar_calibration: {
        id: 'synthetic-planar-cal-1',
        camera_to_desk_error: 0.015,
        desk_to_projector_error_px: 1.2,
        camera_to_desk_inlier_count: 12,
        desk_to_projector_inlier_count: 10,
      },
    }
    await route.fulfill({ json: syntheticSession })
  })
  // The start-validation button is gated by `interaction?.validation.active` as well as
  // by projectionReady, so leaving the interaction endpoint live left half of this test
  // coupled to server state that another test could change under it. Both inputs are now
  // fixed here: validation inactive, which is what makes "start enabled, stop disabled"
  // a determinate pair rather than a coin toss.
  await page.route('/api/interaction/status', async (route) => {
    const syntheticInteraction: InteractionStatus = {
      hovered: {},
      recent_events: [],
      surface: { folder_open: false },
      validation: {
        active: false,
        hover_count: 0,
        click_count: 0,
        max_update_ms: 0,
        interaction_budget_ms: 50,
        software_signal_passed: false,
      },
    }
    await route.fulfill({ json: syntheticInteraction })
  })

  await page.goto('/')

  // Find the Interactive Surface panel
  const surfacePanel = page.locator('article.projection-panel')
  const statusLabel = surfacePanel.locator('.item-count')
  const surfaceLink = surfacePanel.locator('a.board-link[href="/surface.html"]')
  const restoreButton = surfacePanel.getByRole('button', {
    name: 'Restore saved agent layout',
  })
  const startValidationButton = surfacePanel.getByRole('button', {
    name: 'Start live validation',
  })

  // Assert Ready state: anchor present, label reads "Ready", both buttons enabled
  await expect(surfaceLink).toBeVisible()
  await expect(statusLabel).toHaveText('Ready')
  await expect(restoreButton).not.toBeDisabled()
  await expect(startValidationButton).not.toBeDisabled()
  // The other side of the same mocked flag: with validation inactive, stopping it is
  // disabled. Asserting only the enabled button would pass on a panel that never
  // disables anything.
  await expect(
    surfacePanel.getByRole('button', { name: 'Stop validation' }),
  ).toBeDisabled()
})

// Stage 3 replaced the SOP panel's one-click approval — which sent a self-declared
// `X-Spatial-Role: approver` header — with a real sign-in. These two tests assert the
// gate from both sides: refused credentials leave approval unavailable, and a signed-in
// approver is named on screen.
test('an SOP cannot be approved without signing in, and a refusal says why', async ({ page }) => {
  await page.route('/api/workflow', async (route) => {
    await route.fulfill({ json: READY_SOP })
  })
  await page.route('/api/do/login', async (route) => {
    await route.fulfill({
      status: 401,
      json: { detail: 'Those credentials were not accepted.' },
    })
  })
  await page.goto('/')
  const panel = page
    .locator('article')
    .filter({ has: page.getByRole('heading', { name: 'SOP Workflow', exact: true }) })
  const approve = panel.getByRole('button', { name: 'Approve SOP' })
  const message = panel.getByTestId('do-session-message')

  // Off-screen elements report visible, so assert the panel really occupies space.
  const box = await message.boundingBox()
  expect(box).not.toBeNull()
  expect(box!.width).toBeGreaterThan(50)
  expect(await message.textContent()).toContain('Sign in to approve')
  await expect(approve).toBeDisabled()

  await panel.getByLabel('Approver id').fill('ada')
  await panel.getByLabel('Approver secret').fill('wrong secret')
  await panel.getByRole('button', { name: 'Sign in' }).click()
  await expect(message).toHaveText('Those credentials were not accepted.')
  await expect(approve).toBeDisabled()
  await expect(panel.getByRole('button', { name: 'Sign in' })).toBeVisible()
})

test('signing in as an approver names them on the panel', async ({ page }) => {
  await page.route('/api/workflow', async (route) => {
    await route.fulfill({ json: READY_SOP })
  })
  await page.route('/api/do/login', async (route) => {
    await route.fulfill({
      json: {
        session_id: 'session-abcdefgh12345678',
        principal_id: 'ada',
        display_name: 'Ada Lovelace',
        role: 'approver',
        expires_at_s: 28800,
      },
    })
  })
  let logouts = 0
  await page.route('/api/do/logout', async (route) => {
    logouts += 1
    await route.fulfill({ json: { signed_out: true, principal_id: 'ada' } })
  })
  await page.goto('/')
  const panel = page
    .locator('article')
    .filter({ has: page.getByRole('heading', { name: 'SOP Workflow', exact: true }) })
  await panel.getByLabel('Approver id').fill('ada')
  await panel.getByLabel('Approver secret').fill('correct horse battery staple')
  await panel.getByRole('button', { name: 'Sign in' }).click()

  await expect(panel.getByTestId('do-session-message')).toHaveText(
    'Signed in as Ada Lovelace (approver).',
  )
  const signOut = panel.getByRole('button', { name: 'Sign out Ada Lovelace' })
  await expect(signOut).toBeEnabled()
  // The secret field is cleared once it has been exchanged for a session.
  await expect(panel.getByLabel('Approver secret')).toHaveValue('')

  // The only remaining gate was the session, so with a ready SOP mocked in, approval
  // is now available. This is the assertion that fails if the gate is removed.
  await expect(panel.getByRole('button', { name: 'Approve SOP' })).toBeEnabled()

  expect(logouts).toBe(0)
  await signOut.click()
  await expect(panel.getByTestId('do-session-message')).toContainText('Signed out')
  expect(logouts).toBe(1)
  await expect(panel.getByRole('button', { name: 'Approve SOP' })).toBeDisabled()
})
