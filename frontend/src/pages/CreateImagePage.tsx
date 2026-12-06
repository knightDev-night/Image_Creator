import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { api, ApiError, downloadFile, errorMessage, isTerminal } from "../api/client";
import type { GeneratedImage, ImageCreate, Job, Sampler } from "../api/types";
import { useApp } from "../AppContext";
import { AuthedImage } from "../components/AuthedImage";
import {
  Button,
  EmptyState,
  Field,
  Modal,
  Notice,
  ProgressBar,
  SimBadge,
  Spinner,
  StatusBadge,
  formatTime,
} from "../components/ui";
import { usePolicy } from "../hooks/usePolicy";
import { usePolling } from "../hooks/usePolling";
import { usableModels } from "../models";

const ASPECTS = [
  { id: "1:1", w: 1, h: 1 },
  { id: "4:3", w: 4, h: 3 },
  { id: "3:4", w: 3, h: 4 },
  { id: "16:9", w: 16, h: 9 },
  { id: "9:16", w: 9, h: 16 },
] as const;

const SAMPLERS: { id: Sampler; label: string }[] = [
  { id: "euler_a", label: "Euler ancestral" },
  { id: "euler", label: "Euler" },
  { id: "dpmpp_2m", label: "DPM++ 2M" },
  { id: "ddim", label: "DDIM" },
];

const PAGE = 10;

function dimsFor(aspect: { w: number; h: number }, base: number) {
  const area = base * base;
  const h = Math.sqrt((area * aspect.h) / aspect.w);
  const w = (h * aspect.w) / aspect.h;
  const r = (v: number) => Math.max(256, Math.min(2048, Math.round(v / 64) * 64));
  return { width: r(w), height: r(h) };
}

const ERROR_HINTS: Record<string, string> = {
  model_missing: "Download the model weights first (see README → Real model setup).",
  insufficient_memory: "Try a smaller size, fewer images, or close other GPU applications.",
  runtime_demo: "The worker runs in demo mode. Choose the Demo model or switch the runtime to diffusers.",
  worker_interrupted: "The worker stopped mid-job. Restart it and generate again.",
  blocked_document: "This app does not create realistic identity or financial documents.",
  blocked_impersonation: "Impersonation of real people is not supported.",
  safety_filtered: "Rephrase the prompt and try again.",
};

interface FormState {
  prompt: string;
  negative: string;
  modelId: string;
  adapterId: string;
  adapterScale: number;
  aspect: string;
  width: number;
  height: number;
  numImages: number;
  seed: number;
  randomSeed: boolean;
  steps: number;
  guidance: number;
  sampler: Sampler;
  visibleLabel: boolean;
}

const DEFAULT_FORM: FormState = {
  prompt: "",
  negative: "",
  modelId: "demo",
  adapterId: "",
  adapterScale: 0.8,
  aspect: "1:1",
  width: 512,
  height: 512,
  numImages: 1,
  seed: 1234,
  randomSeed: true,
  steps: 25,
  guidance: 7,
  sampler: "euler_a",
  visibleLabel: true,
};

export function CreateImagePage() {
  const { models, adapters, health, hasKey, announce } = useApp();
  const [form, setForm] = useState<FormState>(DEFAULT_FORM);
  const [jobs, setJobs] = useState<Job[]>([]); // oldest first
  const [images, setImages] = useState<Record<string, GeneratedImage[]>>({});
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<{ message: string; code?: string } | null>(null);
  const [selected, setSelected] = useState<GeneratedImage | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const feedEnd = useRef<HTMLDivElement>(null);
  const promptRef = useRef<HTMLTextAreaElement>(null);

  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => setForm((f) => ({ ...f, [k]: v }));

  const model = models.find((m) => m.id === form.modelId);
  const activeAdapters = useMemo(
    () => adapters.filter((a) => a.is_active && a.base_model_id === form.modelId),
    [adapters, form.modelId],
  );
  const selectedAdapter = activeAdapters.find((a) => a.id === form.adapterId);

  // Offer only the models usable here (no demo renderer while a real model is ready); keep the user's choice
  // while it is still on the list.
  const choices = useMemo(() => usableModels(models, "inference"), [models]);
  useEffect(() => {
    if (choices.length && !choices.some((m) => m.id === form.modelId)) set("modelId", choices[0]!.id);
  }, [choices, form.modelId]);

  // The visible label's default comes from the policy file; once the user sets it, theirs wins.
  const policy = usePolicy();
  const labelTouched = useRef(false);
  useEffect(() => {
    if (policy && !labelTouched.current) set("visibleLabel", policy.visible_label_default);
  }, [policy]);

  // Drop an adapter selection that no longer applies.
  useEffect(() => {
    if (form.adapterId && !selectedAdapter) set("adapterId", "");
  }, [form.adapterId, selectedAdapter]);

  const loadImagesFor = useCallback(async (jobIds: string[]) => {
    const results = await Promise.all(
      jobIds.map((id) => api.listImages({ job_id: id, limit: 8 }).then((p) => [id, p.items] as const)),
    );
    setImages((prev) => {
      const next = { ...prev };
      for (const [id, items] of results) next[id] = [...items].reverse();
      return next;
    });
  }, []);

  const loadPage = useCallback(
    async (offset: number) => {
      const page = await api.listJobs({ kind: "generate", limit: PAGE, offset });
      setTotal(page.total);
      const chronological = [...page.items].reverse();
      setJobs((prev) => {
        const seen = new Set(prev.map((j) => j.id));
        return offset === 0
          ? [...chronological, ...prev.filter((j) => !chronological.some((c) => c.id === j.id))]
          : [...chronological.filter((j) => !seen.has(j.id)), ...prev];
      });
      await loadImagesFor(page.items.filter((j) => j.status === "completed").map((j) => j.id));
    },
    [loadImagesFor],
  );

  useEffect(() => {
    if (!hasKey) {
      setLoading(false);
      return;
    }
    setLoading(true);
    loadPage(0)
      .then(() => setLoadError(null))
      .catch((e) => setLoadError(errorMessage(e)))
      .finally(() => {
        setLoading(false);
        requestAnimationFrame(() => feedEnd.current?.scrollIntoView({ block: "end" }));
      });
  }, [hasKey, loadPage]);

  const activeJobs = jobs.filter((j) => !isTerminal(j.status));

  usePolling(
    async () => {
      const updates = await Promise.all(activeJobs.map((j) => api.getJob(j.id)));
      const finished = updates.filter((u) => isTerminal(u.status));
      setJobs((prev) => prev.map((j) => updates.find((u) => u.id === j.id) ?? j));
      if (finished.length) {
        await loadImagesFor(finished.filter((f) => f.status === "completed").map((f) => f.id));
        for (const f of finished) {
          announce(
            f.status === "completed"
              ? `Generation completed${f.simulated ? " (simulated)" : ""}.`
              : f.status === "failed"
                ? `Generation failed: ${f.error ?? "unknown error"}`
                : "Generation cancelled.",
          );
        }
      }
    },
    1000,
    activeJobs.length > 0,
  );

  const submit = async (e?: FormEvent) => {
    e?.preventDefault();
    if (!form.prompt.trim() || submitting) return;
    setSubmitting(true);
    setSubmitError(null);
    const body: ImageCreate = {
      prompt: form.prompt.trim(),
      negative_prompt: form.negative.trim() || null,
      model_id: form.modelId,
      adapter_id: form.adapterId || null,
      adapter_scale: form.adapterScale,
      width: form.width,
      height: form.height,
      num_images: form.numImages,
      seed: form.randomSeed ? null : form.seed,
      steps: form.steps,
      guidance_scale: form.guidance,
      sampler: form.sampler,
      visible_label: form.visibleLabel,
    };
    try {
      const job = await api.createImages(body);
      setJobs((prev) => [...prev, job]);
      setTotal((t) => t + 1);
      announce("Generation queued.");
      requestAnimationFrame(() => feedEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" }));
    } catch (err) {
      const code = err instanceof ApiError ? err.code : undefined;
      setSubmitError({ message: errorMessage(err), code });
      announce(`Could not start generation: ${errorMessage(err)}`);
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async (job: Job) => {
    try {
      const updated = await api.cancelJob(job.id);
      setJobs((prev) => prev.map((j) => (j.id === job.id ? updated : j)));
      announce("Cancellation requested.");
    } catch (err) {
      announce(errorMessage(err));
    }
  };

  const forgetJobs = (ids: string[]) => {
    const gone = new Set(ids);
    setJobs((prev) => prev.filter((j) => !gone.has(j.id)));
    setTotal((t) => Math.max(0, t - ids.length));
    setImages((prev) => Object.fromEntries(Object.entries(prev).filter(([id]) => !gone.has(id))));
    setSelected((img) => (img && gone.has(img.job_id) ? null : img));
  };

  const removeJob = async (job: Job) => {
    if (!window.confirm("Delete this entry and its images permanently?")) return;
    try {
      await api.deleteJob(job.id);
      forgetJobs([job.id]);
      announce("Entry deleted.");
    } catch (err) {
      announce(errorMessage(err));
    }
  };

  const clearHistory = async () => {
    if (!window.confirm("Delete the whole history, with all its images, permanently? Running generations are kept."))
      return;
    try {
      const res = await api.clearHistory();
      forgetJobs(jobs.filter((j) => isTerminal(j.status)).map((j) => j.id));
      await loadPage(0); // the server may hold older entries that were not loaded here
      announce(`History cleared: ${res.deleted_jobs} entries and ${res.deleted_images} images deleted.`);
    } catch (err) {
      announce(errorMessage(err));
    }
  };

  const onPromptKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submit();
    }
  };

  const applyAspect = (id: string) => {
    const a = ASPECTS.find((x) => x.id === id);
    if (!a) return set("aspect", "custom");
    const d = dimsFor(a, model?.default_size ?? 512);
    setForm((f) => ({ ...f, aspect: id, ...d }));
  };

  useEffect(() => {
    // Re-apply aspect when the model's native size changes.
    const a = ASPECTS.find((x) => x.id === form.aspect);
    if (a && model) setForm((f) => ({ ...f, ...dimsFor(a, model.default_size) }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model?.default_size]);

  const reuse = (img: GeneratedImage) => {
    setForm((f) => ({
      ...f,
      prompt: img.prompt,
      negative: img.negative_prompt ?? "",
      modelId: img.model_id,
      adapterId: img.adapter_id ?? "",
      adapterScale: img.adapter_scale ?? f.adapterScale,
      width: img.width,
      height: img.height,
      aspect: "custom",
      seed: img.seed,
      randomSeed: false,
      steps: img.steps,
      guidance: img.guidance_scale,
      sampler: img.sampler as Sampler,
    }));
    setSelected(null);
    promptRef.current?.focus();
    announce("Settings copied to the composer, including the seed.");
  };

  const removeImage = async (img: GeneratedImage) => {
    if (!window.confirm("Delete this image permanently?")) return;
    try {
      await api.deleteImage(img.id);
      setImages((prev) => ({ ...prev, [img.job_id]: (prev[img.job_id] ?? []).filter((i) => i.id !== img.id) }));
      setSelected(null);
      announce("Image deleted.");
    } catch (err) {
      announce(errorMessage(err));
    }
  };

  const modelBlocked = model && !model.ready_for_inference;
  const workerOffline = health && !health.worker.online;

  return (
    <div className="create-layout">
      <div className="workspace">
        <header className="page-head">
          <div>
            <h1>Creating Image</h1>
            <p className="muted">Describe an image. Results stay on this machine.</p>
          </div>
          <div className="head-actions">
            {jobs.some((j) => isTerminal(j.status)) && (
              <Button size="sm" variant="ghost" onClick={() => void clearHistory()}>
                Clear history
              </Button>
            )}
            <Button className="settings-toggle" size="sm" aria-expanded={settingsOpen} aria-controls="gen-settings" onClick={() => setSettingsOpen((v) => !v)}>
              ⚙ Settings
            </Button>
          </div>
        </header>

        {health?.simulated && (
          <Notice kind="warn" title="Demo mode">
            The worker is producing <strong>simulated</strong> placeholder images, not real model inference. Every result
            is stamped “SIMULATED”. See the README to enable real local models.
          </Notice>
        )}

        <section className="feed" aria-label="Generation history" aria-busy={loading}>
          {!hasKey ? (
            <EmptyState title="Connect an API key" icon="🔑">
              Set your Image_Creator API key to load history and generate images.
            </EmptyState>
          ) : loading ? (
            <Spinner label="Loading history…" />
          ) : loadError ? (
            <Notice kind="error" title="Could not load history">
              {loadError}
            </Notice>
          ) : jobs.length === 0 ? (
            <EmptyState title="No images yet" icon="✦">
              Write a prompt below and press Enter. Shift+Enter adds a new line.
            </EmptyState>
          ) : (
            <>
              {jobs.length < total && (
                <div className="center">
                  <Button size="sm" onClick={() => void loadPage(jobs.length).catch((e) => setLoadError(errorMessage(e)))}>
                    Load older
                  </Button>
                </div>
              )}
              <ol className="job-list">
                {jobs.map((job) => (
                  <JobCard
                    key={job.id}
                    job={job}
                    images={images[job.id]}
                    onCancel={() => void cancel(job)}
                    onDelete={() => void removeJob(job)}
                    onOpen={setSelected}
                  />
                ))}
              </ol>
            </>
          )}
          <div ref={feedEnd} />
        </section>

        <form className="composer" onSubmit={submit} aria-label="Prompt composer">
          {submitError && (
            <Notice kind="error" title="Could not start generation">
              {submitError.message}
              {submitError.code && ERROR_HINTS[submitError.code] && <div className="small">{ERROR_HINTS[submitError.code]}</div>}
            </Notice>
          )}
          {workerOffline && (
            <p className="small text-warn" role="status">
              Worker offline — jobs will wait in the queue until it starts.
            </p>
          )}
          <label htmlFor="prompt" className="sr-only">
            Prompt
          </label>
          <div className="composer-box">
            <textarea
              id="prompt"
              ref={promptRef}
              rows={2}
              maxLength={2000}
              value={form.prompt}
              onChange={(e) => set("prompt", e.target.value)}
              onKeyDown={onPromptKey}
              placeholder="A watercolor lighthouse on a cliff at dawn…"
              aria-describedby="prompt-help"
            />
            <div className="composer-actions">
              {activeJobs.length > 0 && (
                <Button variant="ghost" onClick={() => activeJobs.forEach((j) => void cancel(j))} aria-label="Cancel active generations">
                  ■ Cancel
                </Button>
              )}
              <Button
                type="submit"
                variant="primary"
                busy={submitting}
                disabled={!form.prompt.trim() || !hasKey || !!modelBlocked}
              >
                Generate
              </Button>
            </div>
          </div>
          <details className="negative">
            <summary>Negative prompt {form.negative && <span className="muted">· set</span>}</summary>
            <label htmlFor="negative" className="sr-only">
              Negative prompt
            </label>
            <textarea
              id="negative"
              rows={2}
              maxLength={2000}
              value={form.negative}
              onChange={(e) => set("negative", e.target.value)}
              placeholder="blurry, low quality, extra fingers"
            />
          </details>
          <p id="prompt-help" className="small muted">
            Enter to generate · Shift+Enter for a new line · {form.width}×{form.height} · {form.numImages} image
            {form.numImages > 1 ? "s" : ""} · {model?.name ?? form.modelId}
            {selectedAdapter ? ` + ${selectedAdapter.name}` : ""}
          </p>
        </form>
      </div>

      <aside id="gen-settings" className={`settings ${settingsOpen ? "settings-open" : ""}`} aria-label="Generation settings">
        <h2 className="h3">Settings</h2>

        <Field
          label="Model"
          hint={
            model?.readiness_message ??
            (model ? `${model.notes}` : undefined)
          }
          error={modelBlocked ? `Not ready: ${model?.readiness_code}` : null}
        >
          {choices.length <= 1 ? (
            <output className="field-static">{choices[0]?.name ?? "Loading models…"}</output>
          ) : (
            <select value={form.modelId} onChange={(e) => set("modelId", e.target.value)}>
              {choices.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                  {m.ready_for_inference ? "" : " — not ready"}
                </option>
              ))}
            </select>
          )}
        </Field>

        <Field
          label="LoRA adapter"
          hint={
            activeAdapters.length === 0
              ? "No active adapters for this model. Activate one on the Training page."
              : selectedAdapter?.trigger_word
                ? `Trigger word: ${selectedAdapter.trigger_word}`
                : undefined
          }
        >
          <select value={form.adapterId} onChange={(e) => set("adapterId", e.target.value)} disabled={!activeAdapters.length}>
            <option value="">None</option>
            {activeAdapters.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
                {a.simulated ? " (simulated)" : ""}
              </option>
            ))}
          </select>
        </Field>
        {form.adapterId && (
          <Field label={`Adapter strength: ${form.adapterScale.toFixed(2)}`}>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={form.adapterScale}
              onChange={(e) => set("adapterScale", Number(e.target.value))}
            />
          </Field>
        )}

        <fieldset className="fieldset">
          <legend>Aspect ratio</legend>
          <div className="segmented" role="radiogroup" aria-label="Aspect ratio">
            {[...ASPECTS.map((a) => a.id), "custom"].map((id) => (
              <label key={id} className={`seg ${form.aspect === id ? "seg-on" : ""}`}>
                <input
                  type="radio"
                  name="aspect"
                  value={id}
                  checked={form.aspect === id}
                  onChange={() => applyAspect(id)}
                />
                {id === "custom" ? "Custom" : id}
              </label>
            ))}
          </div>
        </fieldset>

        <div className="grid-2">
          <Field label="Width" hint="256–2048, multiple of 8">
            <input
              type="number"
              min={256}
              max={2048}
              step={8}
              value={form.width}
              onChange={(e) => setForm((f) => ({ ...f, width: Number(e.target.value), aspect: "custom" }))}
            />
          </Field>
          <Field label="Height">
            <input
              type="number"
              min={256}
              max={2048}
              step={8}
              value={form.height}
              onChange={(e) => setForm((f) => ({ ...f, height: Number(e.target.value), aspect: "custom" }))}
            />
          </Field>
        </div>

        <Field label="Number of images">
          <select value={form.numImages} onChange={(e) => set("numImages", Number(e.target.value))}>
            {[1, 2, 3, 4, 6, 8].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </Field>

        <fieldset className="fieldset">
          <legend>Seed</legend>
          <label className="check">
            <input type="checkbox" checked={form.randomSeed} onChange={(e) => set("randomSeed", e.target.checked)} />
            Random seed
          </label>
          {!form.randomSeed && (
            <div className="row">
              <label htmlFor="seed" className="sr-only">
                Seed value
              </label>
              <input
                id="seed"
                type="number"
                min={0}
                max={4294967295}
                value={form.seed}
                onChange={(e) => set("seed", Math.max(0, Math.floor(Number(e.target.value))))}
              />
              <Button size="sm" onClick={() => set("seed", Math.floor(Math.random() * 2 ** 31))} aria-label="Randomize seed value">
                🎲
              </Button>
            </div>
          )}
          <p className="small muted">A fixed seed with identical settings reproduces the same image.</p>
        </fieldset>

        <details className="advanced">
          <summary>Advanced settings</summary>
          <Field label={`Steps: ${form.steps}`} hint="More steps = slower, usually finer detail">
            <input type="range" min={1} max={100} value={form.steps} onChange={(e) => set("steps", Number(e.target.value))} />
          </Field>
          <Field label={`Guidance scale: ${form.guidance}`} hint="How strongly to follow the prompt">
            <input
              type="range"
              min={0}
              max={20}
              step={0.5}
              value={form.guidance}
              onChange={(e) => set("guidance", Number(e.target.value))}
            />
          </Field>
          <Field label="Sampler">
            <select value={form.sampler} onChange={(e) => set("sampler", e.target.value as Sampler)}>
              {SAMPLERS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </Field>
          <label className="check">
            <input type="checkbox" checked={form.visibleLabel} onChange={(e) => {
                labelTouched.current = true;
                set("visibleLabel", e.target.checked);
              }} />
            Visible “AI-GENERATED” label
          </label>
          <p className="small muted">
            Synthetic-image metadata is always embedded in the PNG. Demo output is always stamped SIMULATED.
          </p>
        </details>

        <Notice kind="info" title="Document props">
          Newspapers, letters, posters and other paper props must be clearly fictional. They automatically get a visible
          “FICTIONAL PROP” stamp. Realistic IDs, passports, bank statements and checks are refused.
        </Notice>
      </aside>

      <ImageDetail image={selected} onClose={() => setSelected(null)} onReuse={reuse} onDelete={removeImage} />
    </div>
  );
}

function JobCard({
  job,
  images,
  onCancel,
  onDelete,
  onOpen,
}: {
  job: Job;
  images: GeneratedImage[] | undefined;
  onCancel: () => void;
  onDelete: () => void;
  onOpen: (img: GeneratedImage) => void;
}) {
  const prompt = job.label ?? images?.[0]?.prompt;
  const count = (job.result?.image_ids as string[] | undefined)?.length;
  return (
    <li className="job-card" aria-label={`Generation ${job.status}`}>
      <div className="job-head">
        <StatusBadge status={job.status} />
        {job.simulated && <SimBadge />}
        <span className="muted small">{formatTime(job.created_at)}</span>
        {!isTerminal(job.status) ? (
          <Button size="sm" variant="ghost" onClick={onCancel} disabled={job.cancel_requested}>
            {job.cancel_requested ? "Cancelling…" : "Cancel"}
          </Button>
        ) : (
          <Button size="sm" variant="ghost" onClick={onDelete} aria-label={`Delete entry from ${formatTime(job.created_at)}`}>
            Delete
          </Button>
        )}
      </div>
      {prompt && <p className="job-prompt">{prompt}</p>}
      {job.notes.map((n) => (
        <p key={n} className="small text-warn">
          {n}
        </p>
      ))}
      {(job.status === "queued" || job.status === "running") && (
        <div className="job-progress">
          <ProgressBar value={job.progress} label="Generation progress" />
          <span className="small muted">{job.status === "queued" ? "Waiting for worker…" : job.message}</span>
        </div>
      )}
      {job.status === "failed" && (
        <Notice kind="error" title={job.error_code ?? "Failed"}>
          {job.error}
          {job.error_code && ERROR_HINTS[job.error_code] && <div className="small">{ERROR_HINTS[job.error_code]}</div>}
        </Notice>
      )}
      {job.status === "cancelled" && <p className="small muted">Cancelled.</p>}
      {job.status === "completed" &&
        (images === undefined ? (
          <Spinner label="Loading images…" />
        ) : images.length === 0 ? (
          <p className="small muted">{count ? "All images from this job were deleted." : "No images."}</p>
        ) : (
          <ul className="thumbs">
            {images.map((img) => (
              <li key={img.id}>
                <button
                  type="button"
                  className="thumb"
                  onClick={() => onOpen(img)}
                  aria-label={`Open image, seed ${img.seed}`}
                  style={{ aspectRatio: `${img.width} / ${img.height}` }}
                >
                  <AuthedImage fileUrl={img.file_url} alt={img.prompt} loading="lazy" />
                </button>
              </li>
            ))}
          </ul>
        ))}
    </li>
  );
}

function ImageDetail({
  image,
  onClose,
  onReuse,
  onDelete,
}: {
  image: GeneratedImage | null;
  onClose: () => void;
  onReuse: (img: GeneratedImage) => void;
  onDelete: (img: GeneratedImage) => void;
}) {
  return (
    <Modal open={!!image} onClose={onClose} title="Image details" wide>
      {image && (
        <div className="detail">
          <div className="detail-img">
            <AuthedImage fileUrl={image.file_url} alt={image.prompt} />
          </div>
          <div className="detail-meta">
            {image.simulated && (
              <Notice kind="warn">Simulated demo output — not produced by a real model.</Notice>
            )}
            <h3 className="h4">Prompt</h3>
            <p className="prewrap">{image.prompt}</p>
            {image.negative_prompt && (
              <>
                <h3 className="h4">Negative prompt</h3>
                <p className="prewrap">{image.negative_prompt}</p>
              </>
            )}
            <dl className="meta-grid">
              <dt>Model</dt>
              <dd>{image.model_id}</dd>
              {image.adapter_id && (
                <>
                  <dt>Adapter</dt>
                  <dd>
                    {image.adapter_id} @ {image.adapter_scale}
                  </dd>
                </>
              )}
              <dt>Seed</dt>
              <dd>{image.seed}</dd>
              <dt>Size</dt>
              <dd>
                {image.width}×{image.height}
              </dd>
              <dt>Steps</dt>
              <dd>{image.steps}</dd>
              <dt>Guidance</dt>
              <dd>{image.guidance_scale}</dd>
              <dt>Sampler</dt>
              <dd>{image.sampler}</dd>
              <dt>Labels</dt>
              <dd>
                {[image.visible_label && "AI-GENERATED", image.prop_label && "FICTIONAL PROP", image.simulated && "SIMULATED"]
                  .filter(Boolean)
                  .join(", ") || "metadata only"}
              </dd>
              <dt>Created</dt>
              <dd>{formatTime(image.created_at)}</dd>
            </dl>
            <div className="row wrap">
              <Button variant="primary" onClick={() => void downloadFile(image.file_url, `${image.id}.png`)}>
                ⬇ Download
              </Button>
              <Button onClick={() => onReuse(image)}>Reuse settings</Button>
              <Button variant="danger" onClick={() => onDelete(image)}>
                Delete
              </Button>
            </div>
          </div>
        </div>
      )}
    </Modal>
  );
}
