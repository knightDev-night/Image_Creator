import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";
import { api, errorMessage, isTerminal } from "../api/client";
import type {
  ImportSummary,
  Dataset,
  DatasetImage,
  DatasetValidation,
  TrainingRun,
  TrainingRunCreate,
  UploadResult,
} from "../api/types";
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
  formatBytes,
  formatTime,
} from "../components/ui";
import { usePolicy } from "../hooks/usePolicy";
import { usePolling } from "../hooks/usePolling";
import { usableModels } from "../models";

export function TrainingPage() {
  const { hasKey, announce } = useApp();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  const refresh = useCallback(async () => {
    const page = await api.listDatasets({ limit: 100 });
    setDatasets(page.items);
    return page.items;
  }, []);

  useEffect(() => {
    if (!hasKey) {
      setLoading(false);
      return;
    }
    refresh()
      .then((items) => {
        setSelectedId((cur) => cur ?? items[0]?.id ?? null);
        setError(null);
      })
      .catch((e) => setError(errorMessage(e)))
      .finally(() => setLoading(false));
  }, [hasKey, refresh]);

  const selected = datasets.find((d) => d.id === selectedId) ?? null;

  return (
    <div className="train-layout">
      <header className="page-head span-all">
        <div>
          <h1>Training Model</h1>
          <p className="muted">Build a dataset from images you own, then train a LoRA adapter on a local base model.</p>
        </div>
      </header>

      <aside className="projects" aria-label="Training projects">
        <div className="row-between">
          <h2 className="h3">Projects</h2>
          <Button size="sm" variant="primary" onClick={() => setCreating(true)} disabled={!hasKey}>
            + New
          </Button>
        </div>
        {loading ? (
          <Spinner />
        ) : error ? (
          <Notice kind="error">{error}</Notice>
        ) : datasets.length === 0 ? (
          <p className="muted small">No projects yet.</p>
        ) : (
          <ul className="project-list">
            {datasets.map((d) => (
              <li key={d.id}>
                <button
                  type="button"
                  className={`project-item ${d.id === selectedId ? "active" : ""}`}
                  aria-current={d.id === selectedId ? "true" : undefined}
                  onClick={() => setSelectedId(d.id)}
                >
                  <span className="project-name">{d.name}</span>
                  <span className="small muted">
                    {d.image_count} images{d.trigger_word ? ` · ${d.trigger_word}` : ""}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
        <StorageLayout />
      </aside>

      <section className="project-main" aria-label="Selected project">
        {!hasKey ? (
          <EmptyState title="Connect an API key" icon="🔑">
            Set your API key to manage training projects.
          </EmptyState>
        ) : !selected ? (
          !loading && (
            <EmptyState title="Create a training project" icon="◈">
              A project holds the images and captions used to train one adapter.
              <div className="mt">
                <Button variant="primary" onClick={() => setCreating(true)}>
                  New project
                </Button>
              </div>
            </EmptyState>
          )
        ) : (
          <ProjectView
            key={selected.id}
            dataset={selected}
            onChanged={() => void refresh().catch((e) => setError(errorMessage(e)))}
            onDeleted={() => {
              setSelectedId(null);
              void refresh()
                .then((items) => setSelectedId(items[0]?.id ?? null))
                .catch((e) => setError(errorMessage(e)));
              announce("Project deleted.");
            }}
          />
        )}
      </section>

      <AdaptersPanel />

      <NewProjectDialog
        open={creating}
        onClose={() => setCreating(false)}
        onCreated={(d) => {
          setCreating(false);
          setDatasets((prev) => [d, ...prev]);
          setSelectedId(d.id);
          announce(`Project ${d.name} created.`);
        }}
      />
    </div>
  );
}

function StorageLayout() {
  return (
    <details className="storage-layout">
      <summary>Where files are stored</summary>
      <ul className="small">
        <li>
          <code>data/datasets/</code> — your uploaded images
        </li>
        <li>
          <code>data/models/base/</code> — base model weights (read-only, never modified)
        </li>
        <li>
          <code>data/models/checkpoints/</code> — intermediate training checkpoints
        </li>
        <li>
          <code>data/models/adapters/</code> — final LoRA adapters
        </li>
      </ul>
    </details>
  );
}

// --------------------------------------------------------------------------- new project

function NewProjectDialog({
  open,
  onClose,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  onCreated: (d: Dataset) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [trigger, setTrigger] = useState("");
  const [rights, setRights] = useState(false);
  const [realPerson, setRealPerson] = useState(false);
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Which confirmations are required comes from the server's policy file.
  const policy = usePolicy(open);
  const needRights = policy?.require_rights_confirmation ?? false;
  const needConsent = policy?.require_consent_for_real_person ?? false;
  const triggerError = trigger && !/^[A-Za-z0-9_-]{1,60}$/.test(trigger) ? "Letters, numbers, _ and - only." : null;
  const canSubmit =
    policy !== null && name.trim() && (!needRights || rights) && (!needConsent || !realPerson || consent) && !triggerError;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    setBusy(true);
    setError(null);
    try {
      const d = await api.createDataset({
        name: name.trim(),
        description: description.trim() || null,
        trigger_word: trigger.trim() || null,
        rights_confirmed: rights,
        contains_real_person: realPerson,
        consent_confirmed: consent,
      });
      setName("");
      setDescription("");
      setTrigger("");
      setRights(false);
      setRealPerson(false);
      setConsent(false);
      onCreated(d);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal open={open} onClose={onClose} title="New training project">
      <form className="stack" onSubmit={submit}>
        <Field label="Project name">
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={100} required />
        </Field>
        <Field label="Description (optional)">
          <textarea value={description} onChange={(e) => setDescription(e.target.value)} rows={2} maxLength={2000} />
        </Field>
        <Field
          label="Trigger word (recommended)"
          hint="A unique token added to every caption, used later in prompts to invoke the adapter, e.g. “mystyle_v1”."
          error={triggerError}
        >
          <input value={trigger} onChange={(e) => setTrigger(e.target.value)} maxLength={60} spellCheck={false} />
        </Field>
        {(needRights || needConsent) && (
          <fieldset className="fieldset attest">
            <legend>Rights &amp; consent</legend>
            {needRights && (
              <label className="check">
                <input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} required />I own
                these images or have permission to use them for training.
              </label>
            )}
            {needConsent && (
              <label className="check">
                <input type="checkbox" checked={realPerson} onChange={(e) => setRealPerson(e.target.checked)} />
                The images show an identifiable real person.
              </label>
            )}
            {needConsent && realPerson && (
              <label className="check">
                <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} required />I
                have that person's documented consent to train a model on their likeness.
              </label>
            )}
            <p className="small muted">These confirmations are recorded with the project.</p>
          </fieldset>
        )}
        {error && <Notice kind="error">{error}</Notice>}
        <div className="row-end">
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" variant="primary" busy={busy} disabled={!canSubmit}>
            Create project
          </Button>
        </div>
      </form>
    </Modal>
  );
}

// --------------------------------------------------------------------------- project view

function ProjectView({
  dataset,
  onChanged,
  onDeleted,
}: {
  dataset: Dataset;
  onChanged: () => void;
  onDeleted: () => void;
}) {
  const { announce, refreshAdapters } = useApp();
  const [images, setImages] = useState<DatasetImage[]>([]);
  const [loading, setLoading] = useState(true);
  const [validation, setValidation] = useState<DatasetValidation | null>(null);
  const [resolution, setResolution] = useState(512);
  const [upload, setUpload] = useState<UploadResult | null>(null);
  const [uploading, setUploading] = useState(false);
  // Fraction of the upload sent; 1 means the server is now unpacking and matching descriptions.
  const [sent, setSent] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runsVersion, setRunsVersion] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null);

  const loadImages = useCallback(async () => {
    const all: DatasetImage[] = [];
    for (let offset = 0; ; offset += 100) {
      const page = await api.listDatasetImages(dataset.id, { limit: 100, offset });
      all.push(...page.items);
      if (all.length >= page.total || page.items.length === 0) break;
    }
    setImages(all);
  }, [dataset.id]);

  const loadValidation = useCallback(async () => {
    setValidation(await api.validateDataset(dataset.id, resolution));
  }, [dataset.id, resolution]);

  useEffect(() => {
    setLoading(true);
    Promise.all([loadImages(), loadValidation()])
      .catch((e) => setError(errorMessage(e)))
      .finally(() => setLoading(false));
  }, [loadImages, loadValidation]);

  const afterChange = async () => {
    onChanged();
    await Promise.all([loadImages(), loadValidation()]);
  };

  const doUpload = async (files: File[]) => {
    if (!files.length) return;
    setUploading(true);
    setSent(0);
    setUpload(null);
    setError(null);
    try {
      const res = await api.uploadDatasetFiles(dataset.id, files, undefined, setSent);
      setUpload(res);
      const s = res.summary;
      announce(
        `${s.images_imported} image(s) imported, ${s.captions_matched} with a description` +
          (s.duplicates.length ? `, ${s.duplicates.length} duplicate(s) skipped` : "") +
          (s.invalid ? `, ${s.invalid} file(s) rejected.` : "."),
      );
      await afterChange();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    void doUpload(Array.from(e.dataTransfer.files));
  };

  const removeImage = async (img: DatasetImage) => {
    try {
      await api.deleteDatasetImage(dataset.id, img.id);
      announce(`Removed ${img.original_name}.`);
      await afterChange();
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  const saveCaption = async (img: DatasetImage, caption: string) => {
    if (caption === img.caption) return;
    try {
      const updated = await api.updateCaption(dataset.id, img.id, caption);
      setImages((prev) => prev.map((i) => (i.id === img.id ? updated : i)));
      announce("Caption saved.");
      void loadValidation().catch(() => undefined); // the panel keeps its last result
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  const deleteProject = async () => {
    let what = "all its uploaded images";
    try {
      const runs = (await api.listTrainingRuns({ dataset_id: dataset.id, limit: 100 })).items;
      const made = runs.filter((r) => r.adapter_id).length;
      if (runs.length)
        what +=
          `, its ${runs.length} training run${runs.length > 1 ? "s" : ""} with their checkpoints and logs` +
          (made ? `, and the ${made} LoRA adapter${made > 1 ? "s" : ""} trained from it` : "");
    } catch {
      what += ", its training runs and the adapters trained from it";
    }
    if (!window.confirm(`Delete project “${dataset.name}”, ${what}? Images you already generated are kept.`)) return;
    try {
      await api.deleteDataset(dataset.id);
      void refreshAdapters();
      onDeleted();
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  const issuesByImage = new Map<string, string[]>();
  validation?.issues.forEach((i) => {
    if (i.image_id) issuesByImage.set(i.image_id, [...(issuesByImage.get(i.image_id) ?? []), i.message]);
  });

  return (
    <div className="stack-lg">
      <div className="row-between wrap">
        <div>
          <h2>{dataset.name}</h2>
          {dataset.description && <p className="muted">{dataset.description}</p>}
        </div>
        <Button variant="danger" size="sm" onClick={() => void deleteProject()}>
          Delete project
        </Button>
      </div>

      <dl className="stats">
        <div>
          <dt>Images</dt>
          <dd>{images.length}</dd>
        </div>
        <div>
          <dt>Captioned</dt>
          <dd>
            {images.filter((i) => i.caption.trim()).length}/{images.length}
          </dd>
        </div>
        <div>
          <dt>Size</dt>
          <dd>{formatBytes(images.reduce((s, i) => s + i.size_bytes, 0))}</dd>
        </div>
        <div>
          <dt>Trigger word</dt>
          <dd>{dataset.trigger_word ?? "—"}</dd>
        </div>
      </dl>

      {error && <Notice kind="error">{error}</Notice>}

      <section aria-labelledby="ds-upload">
        <h3 id="ds-upload" className="h3">
          Dataset
        </h3>
        <div
          className={`dropzone ${dragOver ? "dropzone-over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
        >
          <p>
            Drop PNG, JPEG or WEBP images here, with optional <code>.txt</code> caption files of the same name, or a
            whole dataset as one <code>.zip</code>.
          </p>
          <input
            ref={fileInput}
            id="ds-files"
            type="file"
            multiple
            accept="image/png,image/jpeg,image/webp,.txt,.zip,application/zip"
            className="sr-only"
            aria-label="Images, caption files or a ZIP dataset to upload"
            tabIndex={-1} /* the "Choose files…" button opens it; avoid a second, invisible tab stop */
            onChange={(e) => void doUpload(Array.from(e.target.files ?? []))}
          />
          <Button variant="primary" busy={uploading} onClick={() => fileInput.current?.click()}>
            Choose files…
          </Button>
          <p className="small muted">Min 256 px on the shortest side · max 20 MB per image · metadata is stripped.</p>
          <details className="small muted zip-help">
            <summary>ZIP layouts</summary>
            <p>
              Images with <code>.txt</code> files of the same name next to them; or <code>images/</code> and{" "}
              <code>captions/</code> folders; or <code>images/</code> with a <code>metadata.jsonl</code> holding one{" "}
              <code>{'{"file_name": "images/a.jpg", "text": "…"}'}</code> per line. Nothing starts training by itself.
            </p>
          </details>
        </div>
        {uploading && (
          <div className="upload-progress" role="status">
            <ProgressBar value={sent} label="Upload progress" />
            <span className="small muted">
              {sent < 1 ? `Uploading… ${Math.round(sent * 100)}%` : "Unpacking and matching descriptions…"}
            </span>
          </div>
        )}
        {upload && !uploading && <ImportReport summary={upload.summary} />}
        {upload && upload.rejected.length > 0 && (
          <Notice kind="warn" title={`${upload.rejected.length} file(s) rejected`}>
            <ul className="small">
              {upload.rejected.map((r, i) => (
                <li key={`${r.file_name}-${i}`}>
                  <strong>{r.file_name}</strong>: {r.reason}
                </li>
              ))}
            </ul>
          </Notice>
        )}

        {loading ? (
          <Spinner label="Loading dataset…" />
        ) : images.length === 0 ? (
          <EmptyState title="No images yet">Upload 5 or more images to start. 15–50 varied images work well.</EmptyState>
        ) : (
          <ul className="ds-grid">
            {images.map((img) => (
              <DatasetTile
                key={img.id}
                img={img}
                issues={issuesByImage.get(img.id)}
                onRemove={() => void removeImage(img)}
                onCaption={(c) => void saveCaption(img, c)}
              />
            ))}
          </ul>
        )}
      </section>

      <section aria-labelledby="ds-validation" className="card">
        <div className="row-between">
          <h3 id="ds-validation" className="h3">
            Validation
          </h3>
          {validation && (
            <span className={`badge ${validation.ok ? "badge-completed" : "badge-failed"}`}>
              {validation.ok ? "Ready to train" : "Not ready"}
            </span>
          )}
        </div>
        {validation && validation.issues.filter((i) => !i.image_id).length > 0 && (
          <ul className="issues">
            {validation.issues
              .filter((i) => !i.image_id)
              .map((i) => (
                <li key={i.code} className={i.level === "error" ? "text-danger" : "text-warn"}>
                  {i.level === "error" ? "✕" : "!"} {i.message}
                </li>
              ))}
          </ul>
        )}
        {validation && validation.issues.some((i) => i.image_id) && (
          <p className="small muted">
            {validation.issues.filter((i) => i.image_id).length} per-image note(s) are shown on the tiles above.
          </p>
        )}
      </section>

      <TrainingForm
        dataset={dataset}
        validation={validation}
        resolution={resolution}
        onResolution={setResolution}
        onStarted={() => setRunsVersion((v) => v + 1)}
      />

      <RunsList datasetId={dataset.id} version={runsVersion} />
    </div>
  );
}

function DatasetTile({
  img,
  issues,
  onRemove,
  onCaption,
}: {
  img: DatasetImage;
  issues?: string[];
  onRemove: () => void;
  onCaption: (c: string) => void;
}) {
  const [caption, setCaption] = useState(img.caption);
  useEffect(() => setCaption(img.caption), [img.caption]);
  const id = `cap-${img.id}`;
  return (
    <li className="ds-tile">
      <div className="ds-thumb">
        <AuthedImage fileUrl={img.file_url} alt={img.original_name} loading="lazy" />
      </div>
      <div className="ds-info">
        <span className="small ellipsis" title={img.original_name}>
          {img.original_name}
        </span>
        <span className="small muted">
          {img.width}×{img.height} · {formatBytes(img.size_bytes)}
        </span>
        <label htmlFor={id} className="sr-only">
          Caption for {img.original_name}
        </label>
        <textarea
          id={id}
          rows={2}
          maxLength={1000}
          value={caption}
          placeholder="Caption…"
          onChange={(e) => setCaption(e.target.value)}
          onBlur={() => onCaption(caption.trim())}
        />
        {issues?.map((m) => (
          <span key={m} className="small text-warn">
            {m.replace(`${img.original_name}: `, "")}
          </span>
        ))}
        <Button size="sm" variant="ghost" onClick={onRemove} aria-label={`Remove ${img.original_name}`}>
          Remove
        </Button>
      </div>
    </li>
  );
}

// --------------------------------------------------------------------------- training form

const DEFAULTS = {
  rank: 8,
  learning_rate: 1e-4,
  max_train_steps: 800,
  batch_size: 1,
  gradient_accumulation_steps: 1,
  checkpoint_every: 200,
};

function TrainingForm({
  dataset,
  validation,
  resolution,
  onResolution,
  onStarted,
}: {
  dataset: Dataset;
  validation: DatasetValidation | null;
  resolution: number;
  onResolution: (r: number) => void;
  onStarted: () => void;
}) {
  const { models, announce } = useApp();
  const trainable = useMemo(() => usableModels(models, "training"), [models]);
  const [baseModel, setBaseModel] = useState("");
  const [adapterName, setAdapterName] = useState(`${dataset.name} v1`);
  const [rank, setRank] = useState(DEFAULTS.rank);
  const [alpha, setAlpha] = useState<number | "">("");
  const [lr, setLr] = useState(DEFAULTS.learning_rate);
  const [steps, setSteps] = useState(DEFAULTS.max_train_steps);
  const [batch, setBatch] = useState(DEFAULTS.batch_size);
  const [accum, setAccum] = useState(DEFAULTS.gradient_accumulation_steps);
  const [ckptEvery, setCkptEvery] = useState(DEFAULTS.checkpoint_every);
  const [seed, setSeed] = useState<number | "">("");
  const [precision, setPrecision] = useState<"fp16" | "bf16" | "fp32">("fp16");
  const [gradCkpt, setGradCkpt] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (trainable.length && !trainable.some((m) => m.id === baseModel)) setBaseModel(trainable[0]!.id);
  }, [trainable, baseModel]);

  const model = models.find((m) => m.id === baseModel);
  const maxRes = model && !model.simulated ? model.default_size : 1024;

  const start = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const body: TrainingRunCreate = {
      dataset_id: dataset.id,
      base_model_id: baseModel,
      adapter_name: adapterName.trim(),
      resolution,
      rank,
      alpha: alpha === "" ? null : alpha,
      learning_rate: lr,
      max_train_steps: steps,
      batch_size: batch,
      gradient_accumulation_steps: accum,
      checkpoint_every: ckptEvery,
      seed: seed === "" ? null : seed,
      mixed_precision: precision,
      gradient_checkpointing: gradCkpt,
    };
    try {
      await api.createTrainingRun(body);
      announce("Training queued.");
      onStarted();
    } catch (err) {
      setError(errorMessage(err));
      announce(`Training not started: ${errorMessage(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const blocked = !validation?.ok || !model?.ready_for_training || !adapterName.trim();

  return (
    <form className="card stack" onSubmit={start} aria-labelledby="train-head">
      <h3 id="train-head" className="h3">
        Train a LoRA adapter
      </h3>
      <div className="grid-2">
        <Field
          label="Base model"
          hint={
            model
              ? model.simulated
                ? model.notes
                : `Needs ~${model.min_vram_training_gb} GB VRAM. ${model.notes}`
              : undefined
          }
          error={model && !model.ready_for_training ? model.training_readiness_message ?? "Not ready for training" : null}
        >
          {trainable.length <= 1 ? (
            <output className="field-static">{trainable[0]?.name ?? "Loading models…"}</output>
          ) : (
            <select value={baseModel} onChange={(e) => setBaseModel(e.target.value)}>
              {trainable.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                  {m.ready_for_training ? "" : " — not ready"}
                </option>
              ))}
            </select>
          )}
        </Field>
        <Field label="Adapter name">
          <input value={adapterName} onChange={(e) => setAdapterName(e.target.value)} maxLength={100} required />
        </Field>
        <Field label="Resolution" hint="Images are center-cropped to a square">
          <select value={resolution} onChange={(e) => onResolution(Number(e.target.value))}>
            {[256, 384, 512, 640, 768, 1024]
              .filter((r) => r <= maxRes)
              .map((r) => (
                <option key={r} value={r}>
                  {r}px
                </option>
              ))}
          </select>
        </Field>
        <Field label="Training steps" hint="~50–100 per image is a common starting point">
          <input type="number" min={10} max={20000} value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
        </Field>
        <Field label="LoRA rank" hint="Higher = more capacity, larger file, more VRAM">
          <select value={rank} onChange={(e) => setRank(Number(e.target.value))}>
            {[4, 8, 16, 32, 64].map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Learning rate" hint="1e-4 is a safe default">
          <select value={lr} onChange={(e) => setLr(Number(e.target.value))}>
            {[5e-5, 1e-4, 2e-4, 5e-4].map((v) => (
              <option key={v} value={v}>
                {v.toExponential(0)}
              </option>
            ))}
          </select>
        </Field>
      </div>
      <details className="advanced">
        <summary>Advanced LoRA settings</summary>
        <div className="grid-2">
          <Field label="Alpha" hint="Blank = same as rank">
            <input
              type="number"
              min={1}
              max={256}
              value={alpha}
              onChange={(e) => setAlpha(e.target.value === "" ? "" : Number(e.target.value))}
            />
          </Field>
          <Field label="Batch size" hint="Keep 1 on 6–8 GB GPUs">
            <input type="number" min={1} max={8} value={batch} onChange={(e) => setBatch(Number(e.target.value))} />
          </Field>
          <Field label="Gradient accumulation">
            <input type="number" min={1} max={16} value={accum} onChange={(e) => setAccum(Number(e.target.value))} />
          </Field>
          <Field label="Checkpoint every N steps" hint="0 disables intermediate checkpoints">
            <input
              type="number"
              min={0}
              max={20000}
              value={ckptEvery}
              onChange={(e) => setCkptEvery(Number(e.target.value))}
            />
          </Field>
          <Field label="Seed" hint="Blank = random">
            <input
              type="number"
              min={0}
              value={seed}
              onChange={(e) => setSeed(e.target.value === "" ? "" : Number(e.target.value))}
            />
          </Field>
          <Field label="Mixed precision">
            <select value={precision} onChange={(e) => setPrecision(e.target.value as "fp16" | "bf16" | "fp32")}>
              <option value="fp16">fp16 (recommended)</option>
              <option value="bf16">bf16 (RTX 30xx+)</option>
              <option value="fp32">fp32 (needs much more VRAM)</option>
            </select>
          </Field>
        </div>
        <label className="check">
          <input type="checkbox" checked={gradCkpt} onChange={(e) => setGradCkpt(e.target.checked)} />
          Gradient checkpointing (saves VRAM, slightly slower)
        </label>
      </details>
      {model?.simulated && (
        <Notice kind="warn">Demo model selected: training is simulated and the adapter will contain no weights.</Notice>
      )}
      {error && <Notice kind="error" title="Training not started">{error}</Notice>}
      <div className="row-end">
        <Button type="submit" variant="primary" busy={busy} disabled={blocked}>
          Start training
        </Button>
      </div>
      {!validation?.ok && <p className="small muted">Fix the validation errors above to enable training.</p>}
    </form>
  );
}

// --------------------------------------------------------------------------- runs

function RunsList({ datasetId, version }: { datasetId: string; version: number }) {
  const { announce, refreshAdapters } = useApp();
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const prevStatus = useRef<Record<string, string>>({});

  const load = useCallback(async () => {
    let page;
    try {
      page = await api.listTrainingRuns({ dataset_id: datasetId, limit: 20 });
      setError(null);
    } catch (e) {
      setError(errorMessage(e));
      return;
    }
    for (const r of page.items) {
      const before = prevStatus.current[r.id];
      if (before && before !== r.job.status && isTerminal(r.job.status)) {
        announce(`Training ${r.adapter_name} ${r.job.status}.`);
        if (r.job.status === "completed") void refreshAdapters();
      }
      prevStatus.current[r.id] = r.job.status;
    }
    setRuns(page.items);
  }, [datasetId, announce, refreshAdapters]);

  useEffect(() => {
    setLoading(true);
    load().finally(() => setLoading(false));
  }, [load, version]);

  const active = runs.some((r) => !isTerminal(r.job.status));
  usePolling(load, 1500, active);

  return (
    <section className="card stack" aria-labelledby="runs-head">
      <h3 id="runs-head" className="h3">
        Training runs
      </h3>
      {error && <Notice kind="error">Could not load training runs: {error}</Notice>}
      {loading ? (
        <Spinner />
      ) : runs.length === 0 ? (
        !error && <p className="muted small">No training runs for this project yet.</p>
      ) : (
        <ul className="runs">
          {runs.map((r) => (
            <RunItem key={r.id} run={r} onChanged={() => void load()} />
          ))}
        </ul>
      )}
    </section>
  );
}

function RunItem({ run, onChanged }: { run: TrainingRun; onChanged: () => void }) {
  const [showLogs, setShowLogs] = useState(!isTerminal(run.job.status));
  const [lines, setLines] = useState<string[]>([]);
  const logRef = useRef<HTMLPreElement>(null);
  const running = !isTerminal(run.job.status);

  const [logError, setLogError] = useState<string | null>(null);

  const loadLogs = useCallback(async () => {
    let res;
    try {
      res = await api.trainingLogs(run.id, 300);
      setLogError(null);
    } catch (e) {
      setLogError(errorMessage(e));
      return;
    }
    setLines(res.lines);
    requestAnimationFrame(() => {
      if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
    });
  }, [run.id]);

  useEffect(() => {
    if (showLogs) void loadLogs();
  }, [showLogs, loadLogs, run.job.status]);
  usePolling(loadLogs, 2000, showLogs && running);

  const cancel = async () => {
    await api.cancelTrainingRun(run.id).catch(() => undefined);
    onChanged();
  };

  const cfg = run.config as Record<string, string | number>;
  return (
    <li className="run">
      <div className="row-between wrap">
        <div className="row wrap">
          <strong>{run.adapter_name}</strong>
          <StatusBadge status={run.job.status} />
          {run.job.simulated && <SimBadge />}
          <span className="small muted">{formatTime(run.created_at)}</span>
        </div>
        <div className="row">
          {running && (
            <Button size="sm" variant="danger" onClick={() => void cancel()} disabled={run.job.cancel_requested}>
              {run.job.cancel_requested ? "Cancelling…" : "Cancel"}
            </Button>
          )}
          <Button size="sm" variant="ghost" aria-expanded={showLogs} onClick={() => setShowLogs((v) => !v)}>
            {showLogs ? "Hide logs" : "Show logs"}
          </Button>
        </div>
      </div>
      <p className="small muted">
        {run.base_model_id} · {cfg.resolution}px · rank {cfg.rank} · lr {cfg.learning_rate} · {cfg.max_train_steps} steps · seed{" "}
        {cfg.seed}
      </p>
      {running && (
        <div className="job-progress">
          <ProgressBar value={run.job.progress} label={`Training progress for ${run.adapter_name}`} />
          <span className="small muted">{run.job.status === "queued" ? "Waiting for worker…" : run.job.message}</span>
        </div>
      )}
      {run.job.status === "failed" && (
        <Notice kind="error" title={run.job.error_code ?? "Failed"}>
          {run.job.error}
        </Notice>
      )}
      {run.job.status === "completed" && run.adapter_id && (
        <p className="small text-ok">Adapter created. Activate it in the Adapters panel to use it for generation.</p>
      )}
      {run.checkpoints.length > 0 && (
        <details>
          <summary className="small">{run.checkpoints.length} checkpoint(s)</summary>
          <table className="table small">
            <caption className="sr-only">Checkpoints</caption>
            <thead>
              <tr>
                <th scope="col">Step</th>
                <th scope="col">Loss</th>
                <th scope="col">Size</th>
                <th scope="col">Saved</th>
              </tr>
            </thead>
            <tbody>
              {run.checkpoints.map((c) => (
                <tr key={c.id}>
                  <td>{c.step}</td>
                  <td>{c.loss?.toFixed(4) ?? "—"}</td>
                  <td>{formatBytes(c.size_bytes)}</td>
                  <td>{formatTime(c.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      {showLogs && logError && <p className="small text-warn">Could not refresh the log: {logError}</p>}
      {showLogs && (
        <pre ref={logRef} className="logs" tabIndex={0} aria-label="Training log">
          {lines.length ? lines.join("\n") : "No log output yet."}
        </pre>
      )}
    </li>
  );
}

// --------------------------------------------------------------------------- adapters

function AdaptersPanel() {
  const { adapters, refreshAdapters, announce, hasKey } = useApp();
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const act = async (id: string, fn: () => Promise<unknown>, msg: string) => {
    setBusy(id);
    setError(null);
    try {
      await fn();
      await refreshAdapters();
      announce(msg);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <aside className="adapters" aria-labelledby="adapters-head">
      <h2 id="adapters-head" className="h3">
        Adapters
      </h2>
      {error && <Notice kind="error">{error}</Notice>}
      {!hasKey ? null : adapters.length === 0 ? (
        <p className="small muted">Completed training runs produce adapters here.</p>
      ) : (
        <ul className="adapter-list">
          {adapters.map((a) => (
            <li key={a.id} className="adapter">
              <div className="row-between">
                <strong className="ellipsis" title={a.name}>
                  {a.name}
                </strong>
                {a.is_active ? <span className="badge badge-completed">Active</span> : <span className="badge">Inactive</span>}
              </div>
              <span className="small muted">
                {a.base_model_id} · rank {a.rank} · {formatBytes(a.size_bytes)}
                {a.trigger_word ? ` · “${a.trigger_word}”` : ""}
              </span>
              {a.simulated && <SimBadge />}
              <div className="row">
                {a.is_active ? (
                  <Button
                    size="sm"
                    busy={busy === a.id}
                    onClick={() => void act(a.id, () => api.deactivateAdapter(a.id), `${a.name} deactivated.`)}
                  >
                    Deactivate
                  </Button>
                ) : (
                  <>
                    <Button
                      size="sm"
                      variant="primary"
                      busy={busy === a.id}
                      onClick={() => void act(a.id, () => api.activateAdapter(a.id), `${a.name} activated.`)}
                    >
                      Activate
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        if (window.confirm(`Delete adapter “${a.name}” and its files?`))
                          void act(a.id, () => api.deleteAdapter(a.id), `${a.name} deleted.`);
                      }}
                      aria-label={`Delete adapter ${a.name}`}
                    >
                      Delete
                    </Button>
                  </>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </aside>
  );
}

/** What the last upload did. Descriptions can be reviewed and edited on the images below before training. */
function ImportReport({ summary: s }: { summary: ImportSummary }) {
  const lists: [string, string[]][] = [
    ["No description found", s.missing_captions],
    ["Several possible caption files, none used", s.ambiguous_captions],
    ["Already in this project, skipped", s.duplicates],
  ];
  const problems = s.missing_captions.length + s.ambiguous_captions.length + s.duplicates.length + s.invalid;
  return (
    <Notice kind={problems ? "warn" : "info"} title="Import summary">
      <dl className="import-stats small">
        <div>
          <dt>Imported</dt>
          <dd>{s.images_imported}</dd>
        </div>
        <div>
          <dt>With description</dt>
          <dd>{s.captions_matched}</dd>
        </div>
        <div>
          <dt>Missing description</dt>
          <dd>{s.missing_captions.length + s.ambiguous_captions.length}</dd>
        </div>
        <div>
          <dt>Duplicates</dt>
          <dd>{s.duplicates.length}</dd>
        </div>
        <div>
          <dt>Invalid</dt>
          <dd>{s.invalid}</dd>
        </div>
      </dl>
      {lists.map(([title, names]) =>
        names.length ? (
          <details key={title} className="small">
            <summary>
              {title} ({names.length})
            </summary>
            <ul>
              {names.map((n, i) => (
                <li key={`${n}-${i}`}>{n}</li>
              ))}
            </ul>
          </details>
        ) : null,
      )}
      {s.images_imported > 0 && (
        <p className="small">Review the images and their descriptions below, then start training when ready.</p>
      )}
    </Notice>
  );
}
