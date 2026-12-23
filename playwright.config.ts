import { defineConfig, devices } from '@playwright/test';

/** The production build, served from a sub-path exactly as GitHub Pages serves it. */
const PORT = 4319;
export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 2 : 6,
  timeout: 45_000,
  expect: { timeout: 10_000 },
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : 'list',
  use: { actionTimeout: 10_000, baseURL: `http://localhost:${PORT}/neurallab/`, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], channel: 'chromium', viewport: { width: 1440, height: 900 } } },
    { name: 'phone', use: { ...devices['Pixel 7'], channel: 'chromium' } },
  ],
  webServer: { command: `node e2e/serve.mjs ${PORT}`, url: `http://localhost:${PORT}/neurallab/`, reuseExistingServer: !process.env.CI },
});
