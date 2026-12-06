// Types mirroring backend/image_creator/schemas.py. The OpenAPI spec at /api/v1/openapi.json is the source of truth.

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type Sampler = "euler_a" | "euler" | "dpmpp_2m" | "ddim";

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface ApiErrorBody {
  error: { code: string; message: string; details?: unknown };
}

export interface WorkerStatus {
  online: boolean;
  worker_id: string | null;
  runtime: string | null;
  device: string | null;
  current_job_id: string | null;
  last_seen_at: string | null;
}

export interface Health {
  status: "ok" | "degraded";
  version: string;
  runtime: string;
  simulated: boolean;
  worker: WorkerStatus;
  models: { id: string; ready: boolean; code: string | null; message: string | null }[];
  hardware: {
    torch_installed: boolean;
    diffusers_installed: boolean;
    cuda_available: boolean;
    best_vram_gb: number;
    gpus: { name: string; total_vram_gb: number }[];
  };
  storage: { free_gb: number; min_free_gb: number };
  queue: { queued: number; running: number };
}

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  installed: boolean;
  ready_for_inference: boolean;
  ready_for_training: boolean;
  readiness_code: string | null;
  readiness_message: string | null;
  training_readiness_message: string | null;
  default_size: number;
  download_gb: number;
  min_vram_inference_gb: number;
  min_vram_training_gb: number;
  supports_training: boolean;
  simulated: boolean;
  notes: string;
}

export interface Job {
  id: string;
  kind: "generate" | "train";
  status: JobStatus;
  progress: number;
  message: string | null;
  error_code: string | null;
  error: string | null;
  simulated: boolean;
  cancel_requested: boolean;
  result: Record<string, unknown> | null;
  label: string | null;
  notes: string[];
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface ImageCreate {
  prompt: string;
  negative_prompt?: string | null;
  model_id: string;
  adapter_id?: string | null;
  adapter_scale?: number;
  width: number;
  height: number;
  num_images: number;
  seed?: number | null;
  steps: number;
  guidance_scale: number;
  sampler: Sampler;
  visible_label: boolean;
}

export interface GeneratedImage {
  id: string;
  job_id: string;
  prompt: string;
  negative_prompt: string | null;
  model_id: string;
  adapter_id: string | null;
  adapter_scale: number | null;
  seed: number;
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  sampler: string;
  simulated: boolean;
  visible_label: boolean;
  prop_label: boolean;
  created_at: string;
  file_url: string;
}

export interface DatasetCreate {
  name: string;
  description?: string | null;
  trigger_word?: string | null;
  rights_confirmed: boolean;
  contains_real_person: boolean;
  consent_confirmed: boolean;
}

export interface Dataset {
  id: string;
  name: string;
  description: string | null;
  trigger_word: string | null;
  rights_confirmed: boolean;
  contains_real_person: boolean;
  consent_confirmed: boolean;
  image_count: number;
  captioned_count: number;
  total_bytes: number;
  created_at: string;
}

export interface DatasetImage {
  id: string;
  dataset_id: string;
  original_name: string;
  caption: string;
  width: number;
  height: number;
  size_bytes: number;
  created_at: string;
  file_url: string;
}

export interface ImportSummary {
  images_imported: number;
  captions_matched: number;
  missing_captions: string[];
  ambiguous_captions: string[];
  duplicates: string[];
  invalid: number;
}

export interface UploadResult {
  accepted: DatasetImage[];
  rejected: { file_name: string; reason: string }[];
  summary: ImportSummary;
}

export interface ValidationIssue {
  level: "error" | "warning";
  code: string;
  message: string;
  image_id: string | null;
}

export interface DatasetValidation {
  ok: boolean;
  image_count: number;
  captioned_count: number;
  issues: ValidationIssue[];
}

export interface TrainingRunCreate {
  dataset_id: string;
  base_model_id: string;
  adapter_name: string;
  resolution: number;
  rank: number;
  alpha?: number | null;
  learning_rate: number;
  max_train_steps: number;
  batch_size: number;
  gradient_accumulation_steps: number;
  checkpoint_every: number;
  seed?: number | null;
  mixed_precision: "fp16" | "bf16" | "fp32";
  gradient_checkpointing: boolean;
}

export interface Checkpoint {
  id: string;
  step: number;
  loss: number | null;
  size_bytes: number;
  created_at: string;
}

export interface TrainingRun {
  id: string;
  dataset_id: string;
  base_model_id: string;
  adapter_name: string;
  config: Record<string, unknown>;
  adapter_id: string | null;
  created_at: string;
  job: Job;
  checkpoints: Checkpoint[];
}

export interface Adapter {
  id: string;
  name: string;
  base_model_id: string;
  run_id: string | null;
  trigger_word: string | null;
  rank: number;
  size_bytes: number;
  simulated: boolean;
  is_active: boolean;
  created_at: string;
}

/** What the server's policy file (policy.json) currently enforces. */
export interface Policy {
  usage: string;
  rules: string[];
  limitations: string;
  require_rights_confirmation: boolean;
  require_consent_for_real_person: boolean;
  safety_checker: boolean;
  visible_label_default: boolean;
  metadata_label: boolean;
}
