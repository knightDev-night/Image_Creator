import { describe, expect, it } from "vitest";
import { usableModels } from "./models";
import { demoModel } from "./test/fixtures";

const sd15 = { ...demoModel, id: "sd15", simulated: false };
const notReady = { ...sd15, id: "sdxl", ready_for_inference: false, ready_for_training: false };

describe("usableModels", () => {
  it("hides the demo renderer and unready models when a real model is ready", () => {
    expect(usableModels([demoModel, sd15, notReady], "inference").map((m) => m.id)).toEqual(["sd15"]);
  });

  it("falls back to the demo renderer in demo mode", () => {
    expect(usableModels([demoModel, { ...sd15, ready_for_inference: false }], "inference").map((m) => m.id)).toEqual([
      "demo",
    ]);
  });

  it("lists everything when nothing is ready, so the reason can be shown", () => {
    expect(usableModels([notReady], "inference").map((m) => m.id)).toEqual(["sdxl"]);
  });

  it("only offers trainable models for training", () => {
    const inferenceOnly = { ...sd15, id: "x", supports_training: false };
    expect(usableModels([inferenceOnly, sd15], "training").map((m) => m.id)).toEqual(["sd15"]);
  });
});
