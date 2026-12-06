import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { fakeApi, type Handler } from "./test/fakeApi";
import { demoModel, emptyPage, health, image, job } from "./test/fixtures";

const policy = {
  usage: "",
  rules: [],
  limitations: "",
  require_rights_confirmation: true,
  require_consent_for_real_person: true,
  safety_checker: true,
  visible_label_default: true,
  metadata_label: true,
};

const base: Record<string, Handler> = {
  "GET /health": () => health(),
  "GET /models": () => [demoModel],
  "GET /adapters": () => emptyPage,
  "GET /jobs": () => emptyPage,
  "GET /datasets": () => emptyPage,
  "GET /training-runs": () => emptyPage,
  "GET /policy": () => policy,
};

function renderAt(path: string) {
  window.history.pushState({}, "", path);
  return render(<App />);
}

describe("API key dialog", () => {
  it("opens without a key, rejects non-Image_Creator keys and stores a valid one", async () => {
    const user = userEvent.setup();
    const { calls } = fakeApi(base);
    renderAt("/");
    const dialog = await screen.findByRole("dialog", { name: /connect to your image_creator backend/i });
    const input = within(dialog).getByLabelText("API key");

    await user.type(input, "sk-not-ours");
    await user.click(within(dialog).getByRole("button", { name: "Save key" }));
    expect(within(dialog).getByRole("alert")).toHaveTextContent(/start with “ic_”/);
    expect(localStorage.getItem("image_creator.api_key")).toBeNull();

    await user.clear(input);
    await user.type(input, "ic_valid_key");
    await user.click(within(dialog).getByRole("button", { name: "Save key" }));
    expect(localStorage.getItem("image_creator.api_key")).toBe("ic_valid_key");
    await waitFor(() => expect(calls.some((c) => c.path === "/models" && c.auth === "Bearer ic_valid_key")).toBe(true));
  });

  it("reopens when the backend rejects the key", async () => {
    localStorage.setItem("image_creator.api_key", "ic_revoked");
    fakeApi({
      ...base,
      "GET /models": () => Response.json({ error: { code: "unauthorized", message: "Invalid key" } }, { status: 401 }),
    });
    renderAt("/");
    expect(await screen.findByRole("dialog", { name: /connect/i })).toBeInTheDocument();
  });
});

describe("Creating Image page", () => {
  beforeEach(() => localStorage.setItem("image_creator.api_key", "ic_test"));

  it("labels demo mode as simulated", async () => {
    fakeApi(base);
    renderAt("/");
    expect(await screen.findByText("Demo mode")).toBeInTheDocument();
    expect(screen.getByText(/simulated/i, { selector: "strong" })).toBeInTheDocument();
  });

  it("submits the prompt with Enter, then shows the finished image", async () => {
    const user = userEvent.setup();
    let polled = 0;
    const { calls } = fakeApi({
      ...base,
      "POST /images": () => Response.json(job(), { status: 202 }),
      "GET /jobs/job_1": () => (++polled > 1 ? job({ status: "completed", progress: 1 }) : job({ status: "running", progress: 0.5 })),
      "GET /images": () => ({ ...emptyPage, items: [image()], total: 1 }),
      "GET /images/img_1/file": () => new Response(new Blob(["png"], { type: "image/png" })),
    });
    renderAt("/");
    const prompt = await screen.findByRole("textbox", { name: "Prompt" });
    await user.type(prompt, "  a red kite  ");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.type(prompt, "{Enter}");

    const post = calls.find((c) => c.method === "POST" && c.path === "/images");
    expect(post?.body).toMatchObject({ prompt: "a red kite", model_id: "demo", width: 512, height: 512, visible_label: true });
    expect(await screen.findByRole("button", { name: "Open image, seed 42" }, { timeout: 5000 })).toBeInTheDocument();
  });

  it("offers only the usable models: no demo renderer or undownloaded model next to a ready real one", async () => {
    const sd15 = { ...demoModel, id: "sd15", name: "Stable Diffusion 1.5", family: "sd15", simulated: false };
    const sdxl = { ...sd15, id: "sdxl", name: "Stable Diffusion XL", ready_for_inference: false, ready_for_training: false };
    fakeApi({ ...base, "GET /models": () => [demoModel, sd15, sdxl] });
    renderAt("/");
    const settings = await screen.findByRole("complementary", { name: "Generation settings" });
    await waitFor(() => expect(within(settings).getByLabelText("Model")).toHaveTextContent("Stable Diffusion 1.5"));
    expect(within(settings).queryByRole("combobox", { name: "Model" })).toBeNull();
    // The prompt help line follows the model switch one render later.
    await waitFor(() => expect(screen.queryByText(/Demo renderer/)).toBeNull());
    expect(screen.queryByText(/Stable Diffusion XL/)).toBeNull();
  });

  it("explains a blocked prompt returned by the policy", async () => {
    const user = userEvent.setup();
    fakeApi({
      ...base,
      "POST /images": () =>
        Response.json(
          { error: { code: "blocked_document", message: "Realistic identity documents are not supported." } },
          { status: 422 },
        ),
    });
    renderAt("/");
    const prompt = await screen.findByRole("textbox", { name: "Prompt" });
    await user.type(prompt, "a passport");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    await user.type(prompt, "{Enter}");
    expect(await screen.findByText("Realistic identity documents are not supported.")).toBeInTheDocument();
  });
});

describe("Training Model page", () => {
  beforeEach(() => localStorage.setItem("image_creator.api_key", "ic_test"));

  it("requires the rights attestation, and consent when a real person is shown", async () => {
    const user = userEvent.setup();
    const { calls } = fakeApi({
      ...base,
      "POST /datasets": ({ body }) =>
        Response.json({ id: "ds_1", image_count: 0, ...(body as object) }, { status: 201 }),
    });
    renderAt("/train");
    expect(await screen.findByRole("heading", { level: 1, name: "Training Model" })).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: "+ New" }));
    const dialog = await screen.findByRole("dialog", { name: "New training project" });
    const create = within(dialog).getByRole("button", { name: /create/i });

    await user.type(within(dialog).getByLabelText("Project name"), "My style");
    expect(create).toBeDisabled();
    await user.click(within(dialog).getByRole("checkbox", { name: /i own these images/i }));
    expect(create).toBeEnabled();
    await user.click(within(dialog).getByRole("checkbox", { name: /identifiable real person/i }));
    expect(create).toBeDisabled();
    await user.click(within(dialog).getByRole("checkbox", { name: /documented consent/i }));
    expect(create).toBeEnabled();

    await user.click(create);
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path === "/datasets")).toBe(true));
    expect(calls.find((c) => c.path === "/datasets" && c.method === "POST")?.body).toMatchObject({
      name: "My style",
      rights_confirmed: true,
      contains_real_person: true,
      consent_confirmed: true,
    });
  });

  it("asks for no confirmations when the policy file requires none", async () => {
    const user = userEvent.setup();
    const { calls } = fakeApi({
      ...base,
      "GET /policy": () => ({ ...policy, require_rights_confirmation: false, require_consent_for_real_person: false }),
      "POST /datasets": ({ body }) =>
        Response.json({ id: "ds_1", image_count: 0, ...(body as object) }, { status: 201 }),
    });
    renderAt("/train");
    await user.click(await screen.findByRole("button", { name: "+ New" }));
    const dialog = await screen.findByRole("dialog", { name: "New training project" });
    await user.type(within(dialog).getByLabelText("Project name"), "My style");
    const create = within(dialog).getByRole("button", { name: /create/i });
    await waitFor(() => expect(create).toBeEnabled());
    expect(within(dialog).queryByRole("checkbox")).not.toBeInTheDocument();
    await user.click(create);
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.path === "/datasets")).toBe(true));
  });
});

describe("Policy file defaults", () => {
  beforeEach(() => localStorage.setItem("image_creator.api_key", "ic_test"));

  it("takes the visible label default from the policy file", async () => {
    fakeApi({ ...base, "GET /policy": () => ({ ...policy, visible_label_default: false }) });
    renderAt("/");
    const label = await screen.findByRole("checkbox", { name: /visible .AI-GENERATED. label/i });
    await waitFor(() => expect(label).not.toBeChecked());
  });
});

describe("Generation history", () => {
  beforeEach(() => localStorage.setItem("image_creator.api_key", "ic_test"));

  it("deletes one entry, and clears the finished ones while keeping a running job", async () => {
    vi.stubGlobal("confirm", () => true);
    const user = userEvent.setup();
    const failed = job({ id: "job_a", status: "failed", label: "first try", error_code: "worker_interrupted" });
    const cancelled = job({ id: "job_b", status: "cancelled", label: "second try" });
    const running = job({ id: "job_c", status: "running", label: "still going" });
    let history = [running, cancelled, failed]; // newest first, like the API
    const { calls } = fakeApi({
      ...base,
      "GET /jobs": () => ({ items: history, total: history.length, limit: 50, offset: 0 }),
      "GET /jobs/job_c": () => running,
      "DELETE /jobs/job_a": () => {
        history = history.filter((j) => j.id !== "job_a");
        return new Response(null, { status: 204 });
      },
      "DELETE /jobs?kind=generate": () => {
        history = history.filter((j) => j.id === "job_c");
        return { deleted_jobs: 1, deleted_images: 0 };
      },
    });
    renderAt("/");
    const feed = await screen.findByRole("region", { name: "Generation history" });
    expect(await within(feed).findByText("first try")).toBeInTheDocument();

    const entry = within(feed).getByText("first try").closest("li")!;
    await user.click(within(entry as HTMLElement).getByRole("button", { name: /delete entry/i }));
    await waitFor(() => expect(within(feed).queryByText("first try")).toBeNull());
    expect(calls.some((c) => c.method === "DELETE" && c.path === "/jobs/job_a")).toBe(true);
    // A running job offers Cancel, not Delete.
    const live = within(feed).getByText("still going").closest("li") as HTMLElement;
    expect(within(live).queryByRole("button", { name: /delete entry/i })).toBeNull();

    await user.click(screen.getByRole("button", { name: "Clear history" }));
    await waitFor(() => expect(within(feed).queryByText("second try")).toBeNull());
    expect(within(feed).getByText("still going")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear history" })).toBeNull();
  });
});

describe("Dataset import summary", () => {
  beforeEach(() => localStorage.setItem("image_creator.api_key", "ic_test"));

  it("uploads a ZIP and shows what was imported, missing and skipped", async () => {
    const user = userEvent.setup();
    const ds = { id: "ds_1", name: "Zip set", description: null, trigger_word: "zst", rights_confirmed: true,
      contains_real_person: false, consent_confirmed: false, image_count: 0, captioned_count: 0, total_bytes: 0,
      created_at: "2026-12-06T10:00:00Z" };
    const summary = { images_imported: 3, captions_matched: 2, missing_captions: ["images/c.png"],
      ambiguous_captions: [], duplicates: ["images/a_copy.png"], invalid: 1 };
    // jsdom has no real network: answer the progress-reporting upload with a stub XMLHttpRequest.
    const sent: FormData[] = [];
    class FakeXhr {
      status = 201;
      statusText = "Created";
      responseText = JSON.stringify({ accepted: [], rejected: [{ file_name: "x.zip/notes.pdf", reason: "Unsupported file type." }], summary });
      upload: { onprogress?: (e: ProgressEvent) => void; onload?: () => void } = {};
      onload?: () => void;
      onerror?: () => void;
      open() {}
      setRequestHeader() {}
      send(body: FormData) {
        sent.push(body);
        this.upload.onprogress?.({ lengthComputable: true, loaded: 5, total: 10 } as ProgressEvent);
        this.upload.onload?.();
        setTimeout(() => this.onload?.(), 0);
      }
    }
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    fakeApi({
      ...base,
      "GET /datasets": () => ({ items: [ds], total: 1, limit: 50, offset: 0 }),
      "GET /datasets/ds_1": () => ds,
      "GET /datasets/ds_1/images": () => emptyPage,
      "GET /datasets/ds_1/validation": () => ({ ok: false, image_count: 0, captioned_count: 0, issues: [] }),
      "GET /training-runs": () => emptyPage,
    });
    renderAt("/train");
    const input = await screen.findByLabelText(/ZIP dataset to upload/i);
    await user.upload(input, new File([new Uint8Array([80, 75, 3, 4])], "set.zip", { type: "application/zip" }));

    const report = (await screen.findByText("Import summary")).closest(".notice") as HTMLElement;
    expect(sent[0]?.getAll("files").map((f) => (f as File).name)).toEqual(["set.zip"]);
    expect(within(report).getByText("Imported").nextSibling).toHaveTextContent("3");
    expect(within(report).getByText("Duplicates").nextSibling).toHaveTextContent("1");
    expect(within(report).getByText("No description found (1)")).toBeInTheDocument();
    expect(screen.getByText("x.zip/notes.pdf")).toBeInTheDocument();
  });
});
