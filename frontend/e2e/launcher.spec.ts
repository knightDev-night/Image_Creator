import { expect, test } from "@playwright/test";

const KEY = process.env.E2E_API_KEY ?? "";

// The one-click launcher opens http://127.0.0.1:<port>/#key=ic_... to sign the browser in.
test("the launcher link signs the browser in and removes the key from the address bar", async ({ page }) => {
  expect(KEY, "Set E2E_API_KEY").toMatch(/^ic_/);
  await page.goto(`/#key=${KEY}`);
  await expect(page.getByRole("region", { name: "System status" })).toContainText(/online/i);
  await expect(page.getByRole("dialog", { name: /connect to your image_creator backend/i })).toBeHidden();
  expect(new URL(page.url()).hash).toBe("");
  // The entry was replaced, not pushed: going Back must not bring the key back.
  await page.goBack();
  expect(page.url()).not.toContain("key=");
});
