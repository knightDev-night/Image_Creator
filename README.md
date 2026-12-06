# Image_Creator

Local-first image generation and LoRA training. A React + TypeScript web app on top of a FastAPI REST API, with a separate Python worker that runs inference and training on your own GPU. Nothing is uploaded anywhere. There are no analytics and no cloud calls.

```
React UI ─┐                       ┌─ SQLite/PostgreSQL (jobs, images, datasets, runs, adapters, API key hashes)
          ├─► FastAPI REST API ───┤
Scripts / ┘   (/api/v1, Bearer)   └─ job queue (DB rows) ─► Python worker ─► diffusers + LoRA (local GPU)
assistants                                                         └─► data/ (images, datasets, models)
```

- **Creating Image**: prompt composer, negative prompt, model and LoRA picker, aspect presets, image count, seed (fixed or random), advanced sampler settings, live progress, cancel, and a persistent gallery with metadata, download, delete and "reuse settings".
- **Training Model**: training projects, image and caption upload (single files or a whole dataset as one ZIP), dataset validation, LoRA settings with safe defaults, start/cancel, live progress and logs, checkpoints, and adapter activation.
- **REST API**: versioned, authenticated, documented with OpenAPI. Long work always runs as a job (HTTP 202 + polling).

---

## Download and start (Windows, one click)

1. Install **Python 3.13** from [python.org](https://www.python.org/downloads/windows/), ticking "Add python.exe to PATH". You only need to do this once.
2. Download `Image_Creator-<version>-windows.zip` from the repository's **Releases** page and unzip it anywhere.
3. Double-click **`Start Image Creator.bat`**.

On the first start the launcher:
- creates its own Python environment;
- checks your GPU;
- if your GPU can run real generation, asks once whether to download the AI libraries (about 3 GB) and the Stable Diffusion 1.5 model (about 2.6 GB), and shows the model license before the model download.

On later starts, the launcher opens your browser already signed in within a few seconds.

**Keep the launcher window open while you use the app.** Press Ctrl+C or close the window to stop it. Everything (downloads, caches, your images and trained adapters) stays inside the unzipped folder. Your data is in `data\`.

| What you want | How |
|---|---|
| Switch between real generation and demo mode | Edit `IMAGE_CREATOR_RUNTIME` in `.env` (`diffusers` or `demo`), then restart |
| Try it without downloads | Run `"Start Image Creator.bat" -Demo` from a terminal |
| Use another port | Run `"Start Image Creator.bat" -Port 8010` |
| Find out why something failed | See `data\logs\launcher-api.log` and `data\logs\launcher-worker.log` |

The launcher signs the browser in with its own API key, stored in `data\.launcher_key`. Anyone who can read your `data\` folder can use the app (they could read your images there anyway). To invalidate the key, find the one named "launcher (this computer)" with `backend\.venv\Scripts\image-creator keys list`, then run `image-creator keys revoke <key_id>`. A new key is created on the next start.

**Publishing a release (maintainers):** push a version tag, for example `git tag v0.2.0` then `git push origin v0.2.0`. The **Release** workflow runs the tests, builds the web page, packs the zip with `scripts/make_release.py` and attaches it to a GitHub release. The zip contains no model weights, `.env`, `data/` or caches.

---

## Quick start from source (developers; demo mode, no GPU or model needed)

Requirements: Python 3.11+, Node 20+. (Developers can also just run `Start Image Creator.bat`: in a source checkout it builds the web page with npm on first start.)

```powershell
# Backend
cd backend
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\image-creator init-db
.venv\Scripts\image-creator keys create --name browser     # copy the printed ic_... key

# Terminal 1: API
.venv\Scripts\python -m uvicorn image_creator.main:app --host 127.0.0.1 --port 8000

# Terminal 2: worker (runs the jobs)
.venv\Scripts\python -m image_creator.worker

# Terminal 3: UI
cd ..\frontend
npm install
npm run dev            # http://localhost:5173, then paste the key when asked
```

Or start all three at once with `powershell -ExecutionPolicy Bypass -File scripts\dev.ps1`.

On Linux/macOS use `.venv/bin/...` in place of `.venv\Scripts\...`.

**Single-process hosting:** after `npm run build`, FastAPI serves `frontend/dist` itself at http://127.0.0.1:8000, so the Vite dev server is only needed during development.

### Demo mode is simulated

With `IMAGE_CREATOR_RUNTIME=demo` (the default), the worker draws procedural placeholder images and simulates training. This lets you exercise the whole app without a GPU. Demo output is **never presented as real inference**:

- Every demo image has a "SIMULATED - DEMO MODE" stamp burned in. This stamp cannot be switched off.
- `simulated: true` is set on jobs, images and adapters in the API.
- The UI shows a demo-mode banner and "Simulated" badges.
- Demo adapters contain only a JSON manifest, no weights.

---

## Real model setup

Real generation and training use Hugging Face `diffusers` with PyTorch on the worker.

### 1. Check your hardware first

```powershell
backend\.venv\Scripts\image-creator hardware
backend\.venv\Scripts\image-creator models list
```

| Model | Download | Inference VRAM (est.) | LoRA training VRAM (est.) | Built-in trainer |
|---|---|---|---|---|
| `sd15`: Stable Diffusion 1.5 (fp16) | ~2.6 GB | ~4 GB | ~6 GB (512 px, batch 1, grad. checkpointing) | yes |
| `rv51`: Realistic Vision V5.1, photorealistic SD 1.5 fine-tune (+ recommended VAE) | ~4.3 GB | ~4 GB | ~6 GB (same as SD 1.5) | yes |
| `sdxl`: SDXL 1.0 base (fp16) | ~7 GB | ~6 GB with CPU offload (slow), 10 GB+ without | ~12 GB+ | no |

These numbers are conservative estimates, not guarantees. The API refuses work whose estimate exceeds the VRAM the worker reports (`insufficient_memory`), and it reports real out-of-memory errors cleanly.

*On the development machine (RTX 3060 Laptop, 6 GB VRAM, 32 GB RAM), SD 1.5 inference fits comfortably. SD 1.5 LoRA training sits right at the estimate, so close other GPU apps and keep batch size 1, fp16 and gradient checkpointing on. SDXL generation works only via CPU offload, and SDXL training is not possible on this card.*

### 2. Install the ML dependencies (about 3 GB, mostly PyTorch)

Install the PyTorch build that matches your NVIDIA driver (see https://pytorch.org/get-started/locally/), for example:

```powershell
backend\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
backend\.venv\Scripts\pip install -e "backend[ml]"
```

### 3. Download base weights (explicit, with a confirmation prompt)

```powershell
backend\.venv\Scripts\image-creator models download sd15
# Optional, for photorealistic images (~4.3 GB): Realistic Vision V5.1 with its recommended VAE
backend\.venv\Scripts\image-creator models download rv51
```

The command prints the size, free disk space and VRAM fit, then asks for confirmation. Read the model's license on Hugging Face before you accept. Weights go to `data/models/base/<id>/`, and the app only ever opens that directory read-only. See [docs/MODELS.md](docs/MODELS.md) for a summary of each base model's license, limitations and training data, and [docs/SMOKE_TEST.md](docs/SMOKE_TEST.md) for the end-to-end test on real weights.

### 4. Switch the runtime and restart the worker

In `.env` (copy it from `.env.example`):

```
IMAGE_CREATOR_RUNTIME=diffusers
```

Health (`GET /api/v1/health`) and the sidebar now show the worker's device and per-model readiness.

---

## Storage layout

```
data/
  image_creator.db            SQLite database (default)
  outputs/images/             generated PNGs (with synthetic-image metadata unless policy.json turns it off)
  datasets/<dataset_id>/      uploaded training images (re-encoded, EXIF stripped)
  models/base/<model_id>/     base model weights: read-only, never written by training
  models/checkpoints/<run_id>/step-NNNNNN/   intermediate LoRA checkpoints
  models/adapters/<run_id>/   final LoRA adapters
  logs/runs/<run_id>.log      training logs
```

Each training run writes to new, empty directories. The worker refuses to start if an output path already has files in it or overlaps the base-model directory.

---

## API keys

Image_Creator has its **own** API keys. They are not OpenAI or Anthropic keys, and local generation never needs an OpenAI or Anthropic key.

```powershell
backend\.venv\Scripts\image-creator keys create --name my-script   # shows the key once
backend\.venv\Scripts\image-creator keys list
backend\.venv\Scripts\image-creator keys revoke key_abc123...       # or the displayed prefix
```

- The database stores only an HMAC-SHA256 hash of each key, optionally peppered with `IMAGE_CREATOR_API_KEY_PEPPER`.
- Keys never appear in API responses or logs. The log formatter also redacts anything that looks like a bearer token.
- Clients send `Authorization: Bearer <IMAGE_CREATOR_API_KEY>`.
- The browser UI keeps its key in `localStorage` on your machine.

---

## Calling the API from other tools

See [docs/API.md](docs/API.md) for the full guide with curl examples. In short:

```bash
export IMAGE_CREATOR_URL=http://127.0.0.1:8000
export IMAGE_CREATOR_API_KEY=ic_...          # keep it in the environment, not in code

curl -s -X POST "$IMAGE_CREATOR_URL/api/v1/images" \
  -H "Authorization: Bearer $IMAGE_CREATOR_API_KEY" -H "Content-Type: application/json" \
  -d '{"prompt":"a watercolor lighthouse at dawn","seed":42}'
# -> 202 {"id":"job_...","status":"queued",...}; poll GET /api/v1/jobs/{id}
```

A ready-made client lives at [examples/generate.py](examples/generate.py) and uses only the Python standard library.

- Interactive docs: http://127.0.0.1:8000/api/docs
- OpenAPI schema: http://127.0.0.1:8000/api/v1/openapi.json (a copy is checked in at [docs/openapi.json](docs/openapi.json); regenerate it with `python backend/scripts/export_openapi.py`)

This is plain HTTP, with no MCP server involved. Any script, automation tool or AI assistant that can make HTTP requests can use it.

---

## Content rules (`policy.json`)

The program has no content rules of its own. Everything it enforces comes from **`policy.json`** in the project folder, which you can edit. Changes apply to the next request, with no restart. The file that ships with the app contains these defaults:

| Section | What it controls | Shipped default |
|---|---|---|
| `prompt_rules` | Lists of word patterns (regular expressions). `"action": "block"` refuses a matching prompt with your `message` and `code`. `"action": "stamp"` allows it and stamps `stamp_text` across the image | Blocks realistic IDs, passports, bank statements, checks, banknotes and official records, plus deepfake/impersonation wording. Stamps "FICTIONAL PROP" on newspaper, letter, poster and similar prompts |
| `training` | `require_rights_confirmation`, `require_consent_for_real_person`: which confirmations a new training project needs. The UI shows only the required checkboxes | both `true` |
| `images.safety_checker` | Runs the model's built-in NSFW safety checker on every real image. When `false`, the model loads without it, which also saves about 0.6 GB of GPU memory | `true` |
| `images.visible_label_default` | Whether the visible "AI-GENERATED" label is ticked by default (each request can still choose) | `true` |
| `images.metadata_label` | Writes `synthetic=true` / `ai_generated=true` and the generation details (model, seed, steps…) into each PNG. When `false`, images are saved as plain PNGs | `true` |
| `summary` | The text shown under **Content policy** in the app | describes the defaults |

- To remove a rule, delete it from the list. To switch a check off, set it to `false`.
- To run with no rules at all, delete the file or empty it.
- To keep your rules somewhere else, set `IMAGE_CREATOR_POLICY_FILE` in `.env`.
- A file with a mistake (bad JSON, a broken pattern, a misspelled section) is reported as `policy_file_invalid` instead of being silently ignored.
- Unzipping a newer release over your folder replaces `policy.json`, so keep a copy of your edits.

Prompt rules are keyword checks: they catch obvious requests but can be evaded by rewording, and they sometimes block harmless prompts. You remain responsible for how you use the outputs.

---

## Configuration

All settings are environment variables with the `IMAGE_CREATOR_` prefix, read from `.env` in the repo root or in `backend/`. See [.env.example](.env.example). Key settings:

| Variable | Default | Purpose |
|---|---|---|
| `RUNTIME` | `demo` | `demo` or `diffusers` |
| `DATABASE_URL` | SQLite in `data/` | any SQLAlchemy URL (PostgreSQL works) |
| `DATA_DIR` | `./data` | root for all files |
| `CORS_ORIGINS` | `http://localhost:5173,...` | browser origins allowed to call the API |
| `REQUIRE_AUTH` | `true` | keep on |
| `MAX_UPLOAD_MB` | `20` | per-file upload limit |
| `MIN_FREE_DISK_GB` | `5` | training is refused below this |
| `POLICY_FILE` | `policy.json` | the content rules file (see above) |
| `MAX_ZIP_MB` / `MAX_ZIP_EXTRACT_MB` / `MAX_ZIP_FILES` | `1024` / `4096` / `10000` | limits for ZIP dataset imports |

## Reliability notes

- Jobs live in the database. Restarting the API loses nothing.
- If the worker dies mid-job, the job is marked `failed` with `worker_interrupted`. The next worker start (or a periodic check) does this, and the job is not retried silently.
- Cancellation: queued jobs cancel immediately. Running jobs stop at the next diffusion or training step. Checkpoints written before a cancel are kept.
- Only one training run can be queued or running at a time, because there is a single GPU.
- Logs are structured JSON. They never contain prompts, uploaded image data or API keys.

## Database migrations

The schema is managed with Alembic, and the migrations ship inside the package (`backend/image_creator/migrations/`). The API, the worker and `image-creator init-db` each bring the database to the latest revision at startup, under a lock so two processes never migrate at once. A database created by an older version without migrations is adopted as revision `0001` with its data intact.

To change a model, edit `orm.py`, then generate a migration and review it:

```powershell
cd backend
.venv\Scripts\alembic revision --autogenerate -m "describe the change"
```

A test fails if the models and the migrations drift apart.

## Development checks

```powershell
cd backend;  .venv\Scripts\python -m pytest -q;  .venv\Scripts\ruff check .
cd frontend; npm run typecheck; npm run lint; npm test; npm run build
```

GitHub Actions runs all of these on every push and pull request (`.github/workflows/ci.yml`), plus the end-to-end suite against a demo-mode backend.

### End-to-end tests (Playwright)

`frontend/e2e/` drives the built UI in a real browser. It covers the API key dialog, keyboard navigation, generation, the refusal of document prompts, a training project with attestations and uploads, training, adapter activation, and generation with the adapter. Every page and dialog is also scanned with axe for WCAG 2.2 AA problems, in both the light and the dark theme.

```powershell
# API (serving the built UI) and worker already running
cd frontend; npm run build
$env:E2E_API_KEY = "ic_..."          # image-creator keys create --name e2e
$env:E2E_BROWSER_CHANNEL = "msedge"  # use the installed Edge, or run: npx playwright install chromium
npx playwright test
# On a GPU, against the real model:  $env:E2E_MODEL = "sd15"; $env:E2E_TRAIN_STEPS = "20"
```

The tests create real projects, images and adapters in whatever data directory the backend uses. Point them at a throwaway `IMAGE_CREATOR_DATA_DIR` unless you want to keep the results.

`backend/scripts/smoke_real.py` covers the real-model pipeline: SD 1.5 generation, LoRA training, activation, and generation with the adapter. Results are in [docs/SMOKE_TEST.md](docs/SMOKE_TEST.md).

## Known limitations

- The real SD 1.5 inference and LoRA training paths have been verified on one machine (RTX 3060 Laptop, 6 GB; see [docs/SMOKE_TEST.md](docs/SMOKE_TEST.md)), but not in CI, which has no GPU. CI covers the demo runtime, the full API and the UI.
- The built-in trainer supports SD 1.5-family models only (attention-layer LoRA on the UNet; no text-encoder training). SDXL is inference-only and has not been tested on real weights here.
- Accessibility is checked automatically (axe at WCAG 2.2 AA, in both themes) and with keyboard-only tests. No person has tested it with a screen reader.
- The server binds to `127.0.0.1` by default. If you expose it on a network, put it behind TLS.
- The one-click launcher is Windows-only. It has been tested from a freshly unzipped release (demo mode) and in GPU mode on a machine that already had PyTorch and the model; its first-time PyTorch and model download step uses the same commands as the manual setup but has not been run end to end through the launcher. On Linux and macOS, follow the from-source steps. The launcher and the zip are not code-signed, so Windows SmartScreen may warn the first time you run the `.bat`.
