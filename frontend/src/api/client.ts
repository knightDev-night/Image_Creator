import type {
  Adapter,
  ApiErrorBody,
  Dataset,
  DatasetCreate,
  DatasetImage,
  DatasetValidation,
  GeneratedImage,
  Health,
  ImageCreate,
  Job,
  ModelInfo,
  Page,
  Policy,
  TrainingRun,
  TrainingRunCreate,
  UploadResult,
} from "./types";

const KEY_STORAGE = "image_creator.api_key";
const BASE = "/api/v1";

export class ApiError extends Error {
  status: number;
  code: string;
  details?: unknown;
  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

type Listener = () => void;
const unauthorizedListeners = new Set<Listener>();
export const onUnauthorized = (fn: Listener) => {
  unauthorizedListeners.add(fn);
  return () => void unauthorizedListeners.delete(fn);
};

export const apiKeyStore = {
  get: (): string => localStorage.getItem(KEY_STORAGE) ?? "",
  set: (key: string) => {
    if (key) localStorage.setItem(KEY_STORAGE, key.trim());
    else localStorage.removeItem(KEY_STORAGE);
    blobCache.clear();
  },
};

/**
 * The one-click launcher opens the app as `/#key=ic_...`. The fragment never reaches the server; store the key
 * and remove it from the address bar (and this history entry) straight away. Returns true if a key was taken.
 */
export function consumeKeyFromUrl(loc: Location = window.location, hist: History = window.history): boolean {
  const match = /^#key=(ic_[A-Za-z0-9_-]{10,200})$/.exec(loc.hash);
  const key = match?.[1];
  if (!key) return false;
  apiKeyStore.set(key);
  hist.replaceState(hist.state, "", loc.pathname + loc.search);
  return true;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = apiKeyStore.get();
  if (key) headers.set("Authorization", `Bearer ${key}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, headers });
  } catch {
    throw new ApiError(0, "network_error", "Cannot reach the Image_Creator backend. Is it running?");
  }
  if (res.status === 401) unauthorizedListeners.forEach((fn) => fn());
  if (!res.ok) {
    let body: ApiErrorBody | null = null;
    try {
      body = (await res.json()) as ApiErrorBody;
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(
      res.status,
      body?.error?.code ?? `http_${res.status}`,
      body?.error?.message ?? res.statusText,
      body?.error?.details,
    );
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? res.json() : res.blob()) as Promise<T>;
}

/**
 * POST a form with upload progress (fetch cannot report it). `onProgress` gets 0..1 while the body is sent;
 * the server's processing time after that is not measurable here. Same auth and errors as `request`.
 */
function sendForm<T>(path: string, form: FormData, onProgress: (fraction: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", BASE + path);
    const key = apiKeyStore.get();
    if (key) xhr.setRequestHeader("Authorization", `Bearer ${key}`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.upload.onload = () => onProgress(1);
    xhr.onerror = () => reject(new ApiError(0, "network_error", "Cannot reach the Image_Creator backend. Is it running?"));
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON */
      }
      if (xhr.status === 401) unauthorizedListeners.forEach((fn) => fn());
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as T);
      const err = (body as ApiErrorBody | null)?.error;
      reject(new ApiError(xhr.status, err?.code ?? `http_${xhr.status}`, err?.message ?? xhr.statusText, err?.details));
    };
    xhr.send(form);
  });
}

const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });
const qs = (params: Record<string, string | number | boolean | undefined | null>) => {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") s.set(k, String(v));
  const str = s.toString();
  return str ? `?${str}` : "";
};

// Images need the Authorization header, so they are fetched as blobs and shown via object URLs.
const blobCache = new Map<string, Promise<string>>();
export function authedObjectUrl(fileUrl: string): Promise<string> {
  const path = fileUrl.replace(/^\/api\/v1/, "");
  let p = blobCache.get(path);
  if (!p) {
    p = request<Blob>(path).then((b) => URL.createObjectURL(b));
    p.catch(() => blobCache.delete(path));
    blobCache.set(path, p);
  }
  return p;
}

export async function downloadFile(fileUrl: string, fileName: string): Promise<void> {
  const url = await authedObjectUrl(fileUrl);
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export const api = {
  health: () => request<Health>("/health"),
  policy: () => request<Policy>("/policy"),
  models: () => request<ModelInfo[]>("/models"),

  createImages: (body: ImageCreate) => request<Job>("/images", json(body)),
  listImages: (p: { limit?: number; offset?: number; job_id?: string } = {}) =>
    request<Page<GeneratedImage>>(`/images${qs(p)}`),
  deleteImage: (id: string) => request<void>(`/images/${encodeURIComponent(id)}`, { method: "DELETE" }),

  listJobs: (p: { kind?: "generate" | "train"; status?: string; limit?: number; offset?: number } = {}) =>
    request<Page<Job>>(`/jobs${qs(p)}`),
  getJob: (id: string) => request<Job>(`/jobs/${encodeURIComponent(id)}`),
  cancelJob: (id: string) => request<Job>(`/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  /** Delete a finished generation, with its images. */
  deleteJob: (id: string) => request<void>(`/jobs/${encodeURIComponent(id)}`, { method: "DELETE" }),
  /** Delete every finished generation and its images; queued and running ones are kept. */
  clearHistory: () =>
    request<{ deleted_jobs: number; deleted_images: number }>("/jobs?kind=generate", { method: "DELETE" }),

  createDataset: (body: DatasetCreate) => request<Dataset>("/datasets", json(body)),
  listDatasets: (p: { limit?: number; offset?: number } = {}) => request<Page<Dataset>>(`/datasets${qs(p)}`),
  getDataset: (id: string) => request<Dataset>(`/datasets/${encodeURIComponent(id)}`),
  deleteDataset: (id: string) => request<void>(`/datasets/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listDatasetImages: (id: string, p: { limit?: number; offset?: number } = {}) =>
    request<Page<DatasetImage>>(`/datasets/${encodeURIComponent(id)}/images${qs(p)}`),
  /** Images, .txt captions and .zip datasets. Pass `onProgress` to follow the upload (0..1). */
  uploadDatasetFiles: (
    id: string,
    files: File[],
    captions?: Record<string, string>,
    onProgress?: (fraction: number) => void,
  ) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    if (captions && Object.keys(captions).length) form.append("captions", JSON.stringify(captions));
    const path = `/datasets/${encodeURIComponent(id)}/images`;
    return onProgress
      ? sendForm<UploadResult>(path, form, onProgress)
      : request<UploadResult>(path, { method: "POST", body: form });
  },
  updateCaption: (datasetId: string, imageId: string, caption: string) =>
    request<DatasetImage>(`/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(imageId)}`, {
      method: "PATCH",
      body: JSON.stringify({ caption }),
    }),
  deleteDatasetImage: (datasetId: string, imageId: string) =>
    request<void>(`/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(imageId)}`, {
      method: "DELETE",
    }),
  validateDataset: (id: string, resolution = 512) =>
    request<DatasetValidation>(`/datasets/${encodeURIComponent(id)}/validation${qs({ resolution })}`),

  createTrainingRun: (body: TrainingRunCreate) => request<TrainingRun>("/training-runs", json(body)),
  listTrainingRuns: (p: { dataset_id?: string; limit?: number; offset?: number } = {}) =>
    request<Page<TrainingRun>>(`/training-runs${qs(p)}`),
  getTrainingRun: (id: string) => request<TrainingRun>(`/training-runs/${encodeURIComponent(id)}`),
  cancelTrainingRun: (id: string) =>
    request<TrainingRun>(`/training-runs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  trainingLogs: (id: string, tail = 200) =>
    request<{ lines: string[]; total_lines: number }>(`/training-runs/${encodeURIComponent(id)}/logs${qs({ tail })}`),

  listAdapters: (p: { base_model_id?: string; active?: boolean; limit?: number; offset?: number } = {}) =>
    request<Page<Adapter>>(`/adapters${qs(p)}`),
  activateAdapter: (id: string) => request<Adapter>(`/adapters/${encodeURIComponent(id)}/activate`, { method: "POST" }),
  deactivateAdapter: (id: string) =>
    request<Adapter>(`/adapters/${encodeURIComponent(id)}/deactivate`, { method: "POST" }),
  deleteAdapter: (id: string) => request<void>(`/adapters/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

export const isTerminal = (s: string) => s === "completed" || s === "failed" || s === "cancelled";

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.code === "invalid_request" && Array.isArray(e.details)) {
      const parts = (e.details as { loc: (string | number)[]; msg: string }[]).map(
        (d) => `${d.loc.filter((l) => l !== "body").join(".")}: ${d.msg}`,
      );
      return `Invalid settings — ${parts.join("; ")}`;
    }
    if (e.code === "dataset_invalid" && Array.isArray(e.details)) {
      return `${e.message} ${(e.details as { message: string }[]).map((d) => d.message).join(" ")}`;
    }
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}
