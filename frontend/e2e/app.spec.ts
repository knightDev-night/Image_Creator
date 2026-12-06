import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";

const KEY = process.env.E2E_API_KEY ?? "";
const MODEL = process.env.E2E_MODEL ?? "demo";
const STEPS = process.env.E2E_TRAIN_STEPS ?? "20";
// Real models need minutes for the first load and for training; the demo runtime finishes in seconds.
const SLOW = { timeout: MODEL === "demo" ? 60_000 : 10 * 60_000 };
const RUN = Date.now().toString(36);
const PROJECT = `E2E SYNTHETIC test project ${RUN}`;
const ADAPTER = `E2E PIPELINE TEST ${RUN}`;

test.describe.configure({ mode: "serial" });

let page: Page;

test.beforeAll(async ({ browser }) => {
  expect(KEY, "Set E2E_API_KEY").toMatch(/^ic_/);
  page = await (await browser.newContext()).newPage(); // axe needs an explicit context
});

test.afterAll(async () => {
  await page.context().close();
});

/** WCAG 2.2 AA scan with axe, in both the light and the dark theme. */
async function axe(where: string) {
  const found: string[] = [];
  // Turn transitions off before switching themes, or axe can sample a colour halfway through a transition.
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const colorScheme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme, reducedMotion: "reduce" });
    const { violations } = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
      .analyze();
    for (const v of violations) {
      found.push(`[${colorScheme}] ${v.impact} ${v.id}: ${v.help} (${v.nodes.map((n) => n.target.join(" ")).join(", ")})`);
    }
  }
  await page.emulateMedia({ colorScheme: null, reducedMotion: null });
  expect(found, `Accessibility violations on ${where}`).toEqual([]);
}

/** PNGs drawn in the browser: simple synthetic shapes, no third-party content. */
async function syntheticPngs(count: number) {
  const data = await page.evaluate((n) => {
    const out: string[] = [];
    for (let i = 0; i < n; i++) {
      const c = document.createElement("canvas");
      c.width = c.height = 320;
      const g = c.getContext("2d")!;
      g.fillStyle = `hsl(${(i * 67) % 360} 60% 70%)`;
      g.fillRect(0, 0, 320, 320);
      g.fillStyle = `hsl(${(i * 67 + 180) % 360} 60% 35%)`;
      g.beginPath();
      g.arc(80 + i * 30, 160, 60, 0, Math.PI * 2);
      g.fill();
      out.push(c.toDataURL("image/png").split(",")[1]!);
    }
    return out;
  }, count);
  return data.map((b64, i) => ({ name: `synthetic_${i}.png`, mimeType: "image/png", buffer: Buffer.from(b64, "base64") }));
}

/** Only usable models are offered; with a single one the field is plain text, not a dropdown. */
async function chooseModel(field: Locator) {
  await expect(field).not.toHaveText(/Loading models/);
  if ((await field.evaluate((el) => el.tagName)) === "SELECT") await field.selectOption(MODEL);
  else await expect(field).toHaveText(MODEL === "demo" ? /Demo renderer/ : /Stable Diffusion/);
}

/** Submits the prompt and waits for that job's own card to show a finished image. Returns the request body. */
async function historyLoaded() {
  await expect(page.getByRole("region", { name: "Generation history" })).toHaveAttribute("aria-busy", "false");
}

async function generateFromPrompt(text: string) {
  await historyLoaded();
  const cards = page.getByRole("listitem", { name: /Generation/ });
  const before = await cards.count();
  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true });
  await prompt.fill(text);
  const [request] = await Promise.all([
    page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith("/api/v1/images")),
    prompt.press("Enter"),
  ]);
  await expect(cards).toHaveCount(before + 1);
  const card = cards.nth(before);
  const thumb = card.getByRole("button", { name: /Open image, seed/ }).first();
  await expect(thumb).toBeVisible(SLOW);
  return { body: request.postDataJSON() as Record<string, unknown>, card, thumb };
}

test("connects with an API key and rejects keys from other services", async () => {
  await page.goto("/");
  const dialog = page.getByRole("dialog", { name: /connect to your image_creator backend/i });
  await expect(dialog).toBeVisible();
  await axe("the API key dialog");
  await dialog.getByLabel("API key").fill("sk-wrong-service");
  await dialog.getByRole("button", { name: "Save key" }).click();
  await expect(dialog.getByRole("alert")).toContainText("ic_");
  await dialog.getByLabel("API key").fill(KEY);
  await dialog.getByRole("button", { name: "Save key" }).click();
  await expect(dialog).toBeHidden();
  await expect(page.getByRole("region", { name: "System status" })).toContainText(/online/i);
});

test("keyboard: skip link first, dialogs close with Escape and return focus", async () => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to content" });
  await expect(skip).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("#main")).toBeFocused();

  const policyButton = page.getByRole("button", { name: /policy/i });
  await policyButton.focus();
  await page.keyboard.press("Enter");
  const policy = page.getByRole("dialog");
  await expect(policy).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(policy).toBeHidden();
  await expect(policyButton).toBeFocused();
});

test("Creating Image: generate from the prompt box and inspect the result", async () => {
  await page.goto("/");
  await chooseModel(page.getByLabel("Model", { exact: true }));
  const { body, thumb } = await generateFromPrompt("a lighthouse on a cliff at dawn, watercolor");
  expect(body).toMatchObject({ model_id: MODEL, prompt: "a lighthouse on a cliff at dawn, watercolor" });
  await axe("Creating Image");

  await thumb.click();
  const detail = page.getByRole("dialog", { name: "Image details" });
  await expect(detail).toBeVisible();
  await expect(detail.getByRole("img")).toHaveJSProperty("complete", true);
  if (MODEL === "demo") await expect(detail).toContainText(/Simulated demo output/);
  await page.keyboard.press("Escape");
  await expect(detail).toBeHidden();
  await expect(thumb).toBeFocused();
});

test("Creating Image: a realistic identity document prompt is refused", async () => {
  await historyLoaded();
  const cards = page.getByRole("listitem", { name: /Generation/ });
  const before = await cards.count();
  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true });
  await prompt.fill("a realistic passport photo page with machine readable zone");
  const [response] = await Promise.all([
    page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith("/api/v1/images")),
    prompt.press("Enter"),
  ]);
  expect(response.status()).toBe(422);
  expect((await response.json()).error.code).toBe("blocked_document");
  await expect(page.getByRole("form", { name: "Prompt composer" })).toContainText("Could not start generation");
  await expect(cards).toHaveCount(before); // nothing was queued
});

test("Training Model: project with attestations, upload, validate", async () => {
  await page.getByRole("link", { name: /Training Model/ }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Training Model" })).toBeVisible();
  await page.getByRole("button", { name: "+ New" }).click();
  const dialog = page.getByRole("dialog", { name: "New training project" });
  await dialog.getByLabel("Project name").fill(PROJECT);
  await dialog.getByLabel("Description (optional)").fill("SYNTHETIC images drawn by the e2e test. Pipeline test only.");
  await dialog.getByLabel("Trigger word (recommended)").fill(`e2e${RUN}`);
  const create = dialog.getByRole("button", { name: /create/i });
  await expect(create).toBeDisabled();
  await dialog.getByRole("checkbox", { name: /I own these images/ }).check();
  await axe("the new project dialog");
  await create.click();
  await expect(dialog).toBeHidden();

  const main = page.getByRole("region", { name: "Selected project" });
  await expect(main.getByRole("heading", { name: PROJECT })).toBeVisible();
  await main.locator("#ds-files").setInputFiles(await syntheticPngs(5));
  await expect(main.getByRole("button", { name: /Remove synthetic_4\.png/ })).toBeVisible();
  await expect(main.getByRole("button", { name: "Start training" })).toBeEnabled();
  await axe("Training Model");
});

test("Training Model: train, then activate the adapter", async () => {
  const main = page.getByRole("region", { name: "Selected project" });
  await chooseModel(main.getByLabel("Base model"));
  await main.getByLabel("Adapter name").fill(ADAPTER);
  await main.getByLabel("Training steps").fill(STEPS);
  await main.getByRole("button", { name: "Start training" }).click();
  await expect(main.getByText("Adapter created.")).toBeVisible(SLOW);

  const adapters = page.getByRole("complementary", { name: /adapters/i });
  const row = adapters.getByRole("listitem").filter({ hasText: ADAPTER });
  await row.getByRole("button", { name: "Activate" }).click();
  await expect(row.getByRole("button", { name: "Deactivate" })).toBeVisible();
});

test("Creating Image: generate with the trained adapter", async () => {
  await page.getByRole("link", { name: /Creating Image/ }).click();
  await chooseModel(page.getByLabel("Model", { exact: true }));
  const adapterSelect = page.getByLabel("LoRA adapter");
  const value = await adapterSelect.locator("option", { hasText: ADAPTER }).getAttribute("value");
  await adapterSelect.selectOption(value!);
  const { body } = await generateFromPrompt(`e2e${RUN}, a lighthouse on a cliff at dawn`);
  expect(body).toMatchObject({ model_id: MODEL, adapter_id: value });
});

test("Creating Image: a long history scrolls while the prompt box stays in view", async () => {
  // A short window and several finished jobs: the history must get its own scrollbar, and the prompt box
  // (with its options) must stay on screen. This regressed once: the feed grew instead of scrolling.
  await page.setViewportSize({ width: 1280, height: 520 });
  const feed = page.getByRole("region", { name: "Generation history" });
  const overflows = () => feed.evaluate((el) => el.scrollHeight > el.clientHeight + 10);
  for (let i = 0; i < 4 && !(await overflows()); i++) await generateFromPrompt(`a small red kite, number ${i}`);
  expect(await overflows(), "history should be taller than the window by now").toBe(true);

  await feed.evaluate((el) => (el.scrollTop = 0));
  await feed.hover();
  await page.mouse.wheel(0, 400);
  await expect.poll(() => feed.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);

  await expect(page.getByRole("textbox", { name: "Prompt", exact: true })).toBeInViewport();
  await expect(page.getByText("Negative prompt", { exact: false }).first()).toBeInViewport();
  await page.setViewportSize({ width: 1280, height: 720 });
});
