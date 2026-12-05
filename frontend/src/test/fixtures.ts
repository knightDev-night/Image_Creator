import type { GeneratedImage, Health, Job, ModelInfo } from "../api/types";

export const health = (over: Partial<Health> = {}): Health => ({
  status: "ok",
  version: "0.1.0",
  runtime: "demo",
  simulated: true,
  worker: { online: true, worker_id: "w1", runtime: "demo", device: "cpu", current_job_id: null, last_seen_at: null },
  models: [{ id: "demo", ready: true, code: null, message: null }],
  hardware: { torch_installed: false, diffusers_installed: false, cuda_available: false, best_vram_gb: 0, gpus: [] },
  storage: { free_gb: 100, min_free_gb: 5 },
  queue: { queued: 0, running: 0 },
  ...over,
});

export const demoModel: ModelInfo = {
  id: "demo",
  name: "Demo renderer (simulated)",
  family: "demo",
  installed: true,
  ready_for_inference: true,
  ready_for_training: true,
  readiness_code: null,
  readiness_message: null,
  training_readiness_message: null,
  default_size: 512,
  download_gb: 0,
  min_vram_inference_gb: 0,
  min_vram_training_gb: 0,
  supports_training: true,
  simulated: true,
  notes: "",
};

export const job = (over: Partial<Job> = {}): Job => ({
  id: "job_1",
  kind: "generate",
  status: "queued",
  progress: 0,
  message: "Queued",
  error_code: null,
  error: null,
  simulated: true,
  cancel_requested: false,
  result: null,
  label: "a red kite",
  notes: [],
  created_at: "2026-12-05T10:00:00Z",
  started_at: null,
  finished_at: null,
  ...over,
});

export const image = (over: Partial<GeneratedImage> = {}): GeneratedImage => ({
  id: "img_1",
  job_id: "job_1",
  prompt: "a red kite",
  negative_prompt: null,
  model_id: "demo",
  adapter_id: null,
  adapter_scale: null,
  seed: 42,
  width: 512,
  height: 512,
  steps: 25,
  guidance_scale: 7,
  sampler: "euler_a",
  simulated: true,
  visible_label: true,
  prop_label: false,
  file_url: "/api/v1/images/img_1/file",
  created_at: "2026-12-05T10:00:05Z",
  ...over,
});

export const emptyPage = { items: [], total: 0, limit: 20, offset: 0 };
