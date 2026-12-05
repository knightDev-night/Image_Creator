import { defineConfig } from "@playwright/test";

/**
 * End-to-end tests against a running backend that serves the built UI (FastAPI serves frontend/dist).
 *   E2E_API_KEY         required: an Image_Creator key (image-creator keys create --name e2e)
 *   E2E_BASE_URL        default http://127.0.0.1:8000
 *   E2E_MODEL           model to generate and train with, default "demo" (use "sd15" on a GPU)
 *   E2E_TRAIN_STEPS     default 20
 *   E2E_BROWSER_CHANNEL e.g. "msedge" to use an installed browser instead of Playwright's Chromium
 */
export default defineConfig({
  testDir: "e2e",
  fullyParallel: false,
  workers: 1,
  timeout: 15 * 60_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  outputDir: "../.tmp/e2e-results",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://127.0.0.1:8000",
    channel: process.env.E2E_BROWSER_CHANNEL || undefined,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
});
