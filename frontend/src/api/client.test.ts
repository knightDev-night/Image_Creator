import { describe, expect, it, vi } from "vitest";
import { fakeApi } from "../test/fakeApi";
import { api, ApiError, apiKeyStore, consumeKeyFromUrl, errorMessage, isTerminal, onUnauthorized } from "./client";

describe("api client", () => {
  it("sends the stored key as a Bearer token and JSON bodies with a content type", async () => {
    apiKeyStore.set("  ic_secret  ");
    const { calls, fetchMock } = fakeApi({ "POST /images": () => ({ id: "job_1" }) });
    await api.createImages({
      prompt: "p", model_id: "demo", width: 512, height: 512, num_images: 1, steps: 4, guidance_scale: 7,
      sampler: "euler_a", visible_label: true,
    });
    expect(calls[0]).toMatchObject({ method: "POST", path: "/images", auth: "Bearer ic_secret" });
    const init = fetchMock.mock.calls[0]![1] as RequestInit;
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
  });

  it("sends no Authorization header without a key", async () => {
    const { calls } = fakeApi({ "GET /health": () => ({}) });
    await api.health();
    expect(calls[0]!.auth).toBeNull();
  });

  it("turns the uniform error body into an ApiError", async () => {
    fakeApi({
      "GET /jobs/job_x": () =>
        Response.json({ error: { code: "not_found", message: "Job not found", details: null } }, { status: 404 }),
    });
    const err = await api.getJob("job_x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 404, code: "not_found", message: "Job not found" });
  });

  it("falls back to http_<status> for non-JSON errors", async () => {
    fakeApi({ "GET /health": () => new Response("boom", { status: 502, statusText: "Bad Gateway" }) });
    await expect(api.health()).rejects.toMatchObject({ code: "http_502" });
  });

  it("reports a network failure as network_error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(api.health()).rejects.toMatchObject({ status: 0, code: "network_error" });
  });

  it("notifies listeners on 401", async () => {
    fakeApi({ "GET /models": () => Response.json({ error: { code: "unauthorized", message: "no" } }, { status: 401 }) });
    const listener = vi.fn();
    const off = onUnauthorized(listener);
    await api.models().catch(() => undefined);
    off();
    await api.models().catch(() => undefined);
    expect(listener).toHaveBeenCalledTimes(1);
  });

  it("drops empty query parameters and encodes ids", async () => {
    const { calls } = fakeApi({
      "GET /jobs": () => ({ items: [] }),
      "GET /datasets/a%2Fb": () => ({}),
    });
    await api.listJobs({ kind: "generate", status: undefined, limit: 5 });
    await api.getDataset("a/b");
    expect(calls.map((c) => c.path)).toEqual(["/jobs", "/datasets/a%2Fb"]);
    expect(String(vi.mocked(fetch).mock.calls[0]![0])).toBe("/api/v1/jobs?kind=generate&limit=5");
  });

  it("uploads dataset files as multipart form data without forcing a JSON content type", async () => {
    const { fetchMock } = fakeApi({ "POST /datasets/ds_1/images": () => ({ accepted: [], rejected: [] }) });
    const file = new File(["x"], "a.png", { type: "image/png" });
    await api.uploadDatasetFiles("ds_1", [file], { "a.png": "a caption" });
    const init = fetchMock.mock.calls[0]![1] as RequestInit;
    expect(init.body).toBeInstanceOf(FormData);
    expect(new Headers(init.headers).has("Content-Type")).toBe(false);
    expect((init.body as FormData).get("captions")).toBe(JSON.stringify({ "a.png": "a caption" }));
  });
});

describe("errorMessage", () => {
  it("formats validation details by field", () => {
    const e = new ApiError(422, "invalid_request", "Invalid", [
      { loc: ["body", "width"], msg: "must be a multiple of 8" },
    ]);
    expect(errorMessage(e)).toBe("Invalid settings — width: must be a multiple of 8");
  });

  it("appends dataset problems", () => {
    const e = new ApiError(409, "dataset_invalid", "Dataset is not ready.", [{ message: "Add at least 5 images." }]);
    expect(errorMessage(e)).toBe("Dataset is not ready. Add at least 5 images.");
  });

  it("handles plain errors and other values", () => {
    expect(errorMessage(new Error("x"))).toBe("x");
    expect(errorMessage("y")).toBe("y");
  });
});

it("isTerminal", () => {
  expect(["completed", "failed", "cancelled"].every(isTerminal)).toBe(true);
  expect(isTerminal("running")).toBe(false);
});

describe("consumeKeyFromUrl", () => {
  it("stores a launcher key from the fragment and strips it from the address bar", () => {
    apiKeyStore.set("");
    window.history.replaceState(null, "", "/?tab=x#key=ic_abcdefghijklmnop");
    expect(consumeKeyFromUrl()).toBe(true);
    expect(apiKeyStore.get()).toBe("ic_abcdefghijklmnop");
    expect(window.location.hash).toBe("");
    expect(window.location.search).toBe("?tab=x");
  });

  it("ignores other fragments and malformed keys", () => {
    apiKeyStore.set("ic_existing_key_123");
    for (const hash of ["#main", "#key=notakey", "#key=ic_short", "#key=ic_abcdefghijklmnop&x=1"]) {
      window.history.replaceState(null, "", "/" + hash);
      expect(consumeKeyFromUrl()).toBe(false);
    }
    expect(apiKeyStore.get()).toBe("ic_existing_key_123");
  });
});
