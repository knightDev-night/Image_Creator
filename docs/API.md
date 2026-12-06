# Image_Creator REST API

Base URL: `http://127.0.0.1:8000/api/v1`. The interactive docs are at `/api/docs` and the schema at `/api/v1/openapi.json`.

## Authentication

Every endpoint except `GET /health` and `GET /policy` requires an Image_Creator API key:

```
Authorization: Bearer <IMAGE_CREATOR_API_KEY>
```

Create a key with `image-creator keys create --name <tool>`. Image_Creator keys start with `ic_`; OpenAI and Anthropic keys will not work. Keep the key in an environment variable:

```bash
export IMAGE_CREATOR_URL=http://127.0.0.1:8000
export IMAGE_CREATOR_API_KEY=ic_...
AUTH="Authorization: Bearer $IMAGE_CREATOR_API_KEY"
```

## Conventions

- **Jobs:** `POST /images` and `POST /training-runs` return immediately with HTTP **202** and a job. Poll `GET /jobs/{job_id}` until `status` is `completed`, `failed` or `cancelled`. A job moves through `queued → running → completed | failed | cancelled`.
- **Pagination:** list endpoints accept `?limit=` (1–100, default 20) and `?offset=`, and return `{items, total, limit, offset}`.
- **Errors:** errors use the shape `{"error": {"code": "...", "message": "...", "details": ...}}`.

| HTTP | Typical `code` | Meaning |
|---|---|---|
| 401 | `unauthorized` | missing, invalid or revoked key |
| 404 | `not_found` | unknown id |
| 409 | `adapter_inactive`, `training_busy`, `training_running`, `adapter_active`, `job_active` | state conflict |
| 410 | `file_missing`, `adapter_files_missing` | record exists but its file is gone |
| 413 | `payload_too_large` | request body over the limit |
| 422 | `invalid_request`, the `code` of a blocking rule in `policy.json` (shipped: `blocked_document`, `blocked_impersonation`), `rights_not_confirmed`, `consent_required`, `dataset_invalid`, `insufficient_memory`, `unknown_model`, `adapter_incompatible` | invalid input or refused by `policy.json` |
| 503 | `model_missing`, `ml_deps_missing`, `runtime_demo` | model not installed / worker not configured for it |
| 500 | `policy_file_invalid` | `policy.json` has a mistake; the message says where |
| 507 | `insufficient_storage` | not enough free disk for training outputs |

Failed jobs carry `error_code` and `error`, for example `insufficient_memory`, `worker_interrupted`, `safety_filtered` (only when `policy.json` turns the safety checker on) or `training_diverged`.

- **Simulated output:** `simulated: true` on a job, image or adapter means the demo runtime produced it, not real inference.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API, worker and per-model readiness, hardware, disk, queue (no auth) |
| GET | `/policy` | what `policy.json` currently enforces, and its summary text (no auth) |
| GET | `/models` | base models with install/readiness and VRAM estimates |
| POST | `/images` | queue generation → job |
| GET | `/images` | generated images, newest first (`?job_id=` filter) |
| GET | `/images/{id}` | image metadata |
| GET | `/images/{id}/file` | PNG (`?download=true` for attachment) |
| DELETE | `/images/{id}` | delete image and file |
| GET | `/jobs` | jobs (`?kind=generate\|train&status=`) |
| GET | `/jobs/{id}` | job status, progress, result |
| POST | `/jobs/{id}/cancel` | cancel a job |
| DELETE | `/jobs/{id}` | delete a finished image generation with its images and files (409 `job_active` while it runs, `job_is_training` for training jobs) |
| DELETE | `/jobs?kind=generate` | clear the generation history: every finished generation and its images; queued and running ones are kept |
| POST | `/datasets` | create a training dataset (with the confirmations `policy.json` requires) |
| GET | `/datasets` | list datasets |
| GET/DELETE | `/datasets/{id}` | get / delete a training project: deleting also removes its training runs, checkpoints, logs and the adapters trained from it (images already generated are kept) |
| POST | `/datasets/{id}/images` | multipart upload of images (+ `.txt` captions), or `.zip` datasets; returns an import `summary` (see below) |
| GET | `/datasets/{id}/images` | list dataset images |
| PATCH/DELETE | `/datasets/{id}/images/{image_id}` | edit caption / remove image |
| GET | `/datasets/{id}/images/{image_id}/file` | dataset image |
| GET | `/datasets/{id}/validation` | training readiness check (`?resolution=`) |
| POST | `/training-runs` | validate and queue LoRA training |
| GET | `/training-runs` | list runs (`?dataset_id=`) |
| GET | `/training-runs/{id}` | run with job status and checkpoints |
| POST | `/training-runs/{id}/cancel` | cancel a run |
| GET | `/training-runs/{id}/logs` | tail the log (`?tail=`) |
| GET | `/training-runs/{id}/checkpoints` | checkpoints |
| GET | `/adapters` | adapters (`?base_model_id=&active=`) |
| GET/DELETE | `/adapters/{id}` | get / delete (inactive only) |
| POST | `/adapters/{id}/activate` | make usable for generation |
| POST | `/adapters/{id}/deactivate` | hide from generation |

## Examples

### Health and models

```bash
curl -s $IMAGE_CREATOR_URL/api/v1/health
curl -s $IMAGE_CREATOR_URL/api/v1/models -H "$AUTH"
```

### Generate, poll and download

```bash
JOB=$(curl -s -X POST $IMAGE_CREATOR_URL/api/v1/images -H "$AUTH" -H "Content-Type: application/json" -d '{
  "prompt": "a watercolor lighthouse on a cliff at dawn",
  "negative_prompt": "blurry, low quality",
  "model_id": "sd15",
  "width": 768, "height": 512,
  "num_images": 2,
  "seed": 1234,
  "steps": 25, "guidance_scale": 7, "sampler": "euler_a"
}' | jq -r .id)

curl -s $IMAGE_CREATOR_URL/api/v1/jobs/$JOB -H "$AUTH"
# {"status":"running","progress":0.42,"message":"Image 1/2, step 21/25",...}
# ... later: {"status":"completed","result":{"image_ids":["img_...","img_..."],"seed":1234},...}

curl -s -o out.png "$IMAGE_CREATOR_URL/api/v1/images/img_.../file" -H "$AUTH"
```

If you omit `seed`, a random one is chosen and returned in `result.seed`. Image *n* in a request uses `seed + n`. The same seed, settings, model and hardware reproduce the same image.

### Cancel

```bash
curl -s -X POST $IMAGE_CREATOR_URL/api/v1/jobs/$JOB/cancel -H "$AUTH"
```

### Dataset → training → adapter

```bash
DS=$(curl -s -X POST $IMAGE_CREATOR_URL/api/v1/datasets -H "$AUTH" -H "Content-Type: application/json" -d '{
  "name": "My watercolor style", "trigger_word": "mywtrclr",
  "rights_confirmed": true, "contains_real_person": false
}' | jq -r .id)

# Images plus same-named .txt captions (cat01.png + cat01.txt), and/or a captions JSON map:
curl -s -X POST $IMAGE_CREATOR_URL/api/v1/datasets/$DS/images -H "$AUTH" \
  -F files=@cat01.png -F files=@cat01.txt -F files=@cat02.jpg \
  --form-string 'captions={"cat02.jpg":"a cat in loose watercolor"}'

curl -s "$IMAGE_CREATOR_URL/api/v1/datasets/$DS/validation?resolution=512" -H "$AUTH"

RUN=$(curl -s -X POST $IMAGE_CREATOR_URL/api/v1/training-runs -H "$AUTH" -H "Content-Type: application/json" -d "{
  \"dataset_id\": \"$DS\", \"base_model_id\": \"sd15\", \"adapter_name\": \"Watercolor v1\",
  \"resolution\": 512, \"rank\": 8, \"learning_rate\": 0.0001, \"max_train_steps\": 1000,
  \"checkpoint_every\": 250, \"mixed_precision\": \"fp16\", \"gradient_checkpointing\": true
}" | jq -r .id)

curl -s $IMAGE_CREATOR_URL/api/v1/training-runs/$RUN -H "$AUTH"          # job status + checkpoints
curl -s "$IMAGE_CREATOR_URL/api/v1/training-runs/$RUN/logs?tail=50" -H "$AUTH"

ADAPTER=$(curl -s $IMAGE_CREATOR_URL/api/v1/training-runs/$RUN -H "$AUTH" | jq -r .adapter_id)
curl -s -X POST $IMAGE_CREATOR_URL/api/v1/adapters/$ADAPTER/activate -H "$AUTH"

curl -s -X POST $IMAGE_CREATOR_URL/api/v1/images -H "$AUTH" -H "Content-Type: application/json" \
  -d "{\"prompt\":\"mywtrclr, a fox in a forest\",\"model_id\":\"sd15\",\"adapter_id\":\"$ADAPTER\",\"adapter_scale\":0.8}"
```

LoRA defaults: rank 8, alpha = rank, lr 1e-4, 800 steps, batch 1, fp16, gradient checkpointing on. Allowed ranges: rank 1–128 (powers of two), lr 1e-6 to 1e-2, steps 10–20000, resolution 256–1024 (multiple of 64, capped at the model's native size).

## Using the API from AI assistants and automation

- **Local scripts and agents:** any tool that can make HTTP requests works the same way: read `IMAGE_CREATOR_URL` and `IMAGE_CREATOR_API_KEY` from the environment, `POST /images`, then poll `/jobs/{id}`. See `examples/generate.py`.
- **Assistant "actions" and function calling:** import `docs/openapi.json` (or the live `/api/v1/openapi.json`) as the tool schema and configure Bearer auth with your Image_Creator key. Cloud-hosted assistants cannot reach `127.0.0.1`. You would have to expose the server deliberately through a tunnel or reverse proxy with TLS, which puts your GPU on the network; restrict access and keep `REQUIRE_AUTH=true` if you do.
- **Credentials:** an assistant's own provider key (OpenAI or Anthropic) is separate from the Image_Creator key and is never sent to this API.

## Importing a dataset from a ZIP

Send a `.zip` as one of the `files` of `POST /datasets/{id}/images`:

```bash
curl -s -X POST "$IMAGE_CREATOR_URL/api/v1/datasets/$DS/images" -H "$AUTH" -F "files=@dataset.zip"
```

Supported layouts, which can be mixed and nested in one top folder:

| Layout | Example |
|---|---|
| Captions next to the images | `image_001.jpg` + `image_001.txt` |
| Separate folders | `images/image_001.jpg` + `captions/image_001.txt` |
| Metadata file | `images/...` + `metadata.jsonl`, one `{"file_name": "images/image_001.jpg", "text": "..."}` per line (paths relative to the metadata file; `file`, `image` or `path` and `caption`, `description` or `prompt` also work) |

**How descriptions are matched:** `metadata.jsonl` first, then a `.txt` with the same path and name, then one in a parallel captions folder, then the only `.txt` of that name in the archive. An image with several equally likely `.txt` files gets no caption and is listed in `summary.ambiguous_captions`.

**What gets reported:** each image is checked like a normal upload. Images already in the project, or repeated in the archive, are skipped and listed in `summary.duplicates`; their existing captions are kept. Damaged, unsupported, encrypted and nested-ZIP files are listed in `rejected`, and so is any entry with an unsafe path (absolute, or containing `..`). macOS `__MACOSX` and `.DS_Store` entries are ignored.

**Safety:** nothing is extracted to disk. Each entry is read into memory up to the per-image limit, even if the archive misstates its sizes. Limits are set in `.env`: `IMAGE_CREATOR_MAX_ZIP_MB` (archive size, default 1024), `IMAGE_CREATOR_MAX_ZIP_EXTRACT_MB` (total unpacked size, default 4096) and `IMAGE_CREATOR_MAX_ZIP_FILES` (default 10000). An archive whose images would leave less than `MIN_FREE_DISK_GB` free is refused. Importing never starts training.

