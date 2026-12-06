import type { ModelInfo } from "./api/types";

/**
 * The models worth offering on this machine: only those ready for the task, and never the demo renderer
 * while a real model is ready. If nothing is ready, everything is listed so the "not ready" reason shows.
 */
export function usableModels(models: ModelInfo[], task: "inference" | "training"): ModelInfo[] {
  const candidates = task === "training" ? models.filter((m) => m.supports_training) : models;
  const ready = candidates.filter((m) => (task === "training" ? m.ready_for_training : m.ready_for_inference));
  const real = ready.filter((m) => !m.simulated);
  if (real.length) return real;
  if (ready.length) return ready;
  return candidates;
}
