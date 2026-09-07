import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: '.',
  testMatch: ['src/**/*.test.ts', 'tests/**/*.spec.ts'],
  testIgnore: ['node_modules/**', 'dist/**'],
  use: { baseURL: 'http://127.0.0.1:5173' },
  webServer: [
    {
      // `python3`, not `python`: this machine has no `python` and no virtualenv.
      // SPATIAL_SURFACE_DEV_SCENE is what gives the renderer something to draw.
      command: 'python3 -m uvicorn apps.spatial_server.main:app --port 8000',
      url: 'http://127.0.0.1:8000/api/surface/snapshot',
      cwd: '../..',
      // The calibration directory is redirected into the gitignored test-results tree:
      // the live recalibration test seeds intrinsics on disk, and it must never write
      // into the operator's real configs/calibration.
      env: {
        SPATIAL_SURFACE_DEV_SCENE: '1',
        SPATIAL_CALIBRATION_DIRECTORY: 'test-results/playwright-calibration',
      },
      reuseExistingServer: true,
      timeout: 120_000,
    },
    {
      // Vite binds `localhost` only by default, so a 127.0.0.1 probe never resolves.
      command: 'npm run dev -- --port 5173 --host 127.0.0.1',
      url: 'http://127.0.0.1:5173/surface.html',
      reuseExistingServer: true,
      timeout: 120_000,
    },
  ],
})
