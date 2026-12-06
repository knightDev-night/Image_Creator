import io
import json
from pathlib import Path

import pytest
from PIL import Image

from image_creator.storage import UnsafePathError, safe_join

from .conftest import run_pending


def _png(color=(200, 80, 40), size=(512, 512)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_is_public(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["runtime"] == "demo" and body["simulated"] is True
    assert any(m["id"] == "demo" and m["ready"] for m in body["models"])


def test_auth_required(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    r = client.get("/api/v1/models", headers={"Authorization": "Bearer ic_wrong"})
    assert r.status_code == 401


def test_models(client, auth):
    r = client.get("/api/v1/models", headers=auth)
    assert r.status_code == 200
    ids = {m["id"]: m for m in r.json()}
    assert ids["demo"]["ready_for_inference"]
    assert not ids["sd15"]["ready_for_inference"]  # demo runtime


def test_generation_flow(client, auth, worker):
    r = client.post("/api/v1/images", headers=auth, json={
        "prompt": "a lighthouse at dawn", "model_id": "demo", "num_images": 2, "seed": 42, "steps": 4,
        "width": 320, "height": 256,
    })
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] == "queued" and job["simulated"]
    run_pending(worker)
    job = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()
    assert job["status"] == "completed", job
    ids = job["result"]["image_ids"]
    assert len(ids) == 2
    img = client.get(f"/api/v1/images/{ids[0]}", headers=auth).json()
    assert img["seed"] == 42 and img["simulated"] and img["width"] == 320
    f = client.get(img["file_url"], headers=auth)
    assert f.status_code == 200 and f.headers["content-type"] == "image/png"
    meta = Image.open(io.BytesIO(f.content)).text
    assert meta["synthetic"] == "true" and json.loads(meta["image_creator"])["simulated"] is True

    # Deterministic seeds: same request -> same pixels.
    r2 = client.post("/api/v1/images", headers=auth, json={
        "prompt": "a lighthouse at dawn", "model_id": "demo", "num_images": 1, "seed": 42, "steps": 4,
        "width": 320, "height": 256,
    }).json()
    run_pending(worker)
    id2 = client.get(f"/api/v1/jobs/{r2['id']}", headers=auth).json()["result"]["image_ids"][0]
    f2 = client.get(f"/api/v1/images/{id2}/file", headers=auth)
    assert Image.open(io.BytesIO(f2.content)).tobytes() == Image.open(io.BytesIO(f.content)).tobytes()

    page = client.get("/api/v1/images?limit=1", headers=auth).json()
    assert page["total"] >= 3 and len(page["items"]) == 1
    assert client.delete(f"/api/v1/images/{ids[1]}", headers=auth).status_code == 204
    assert client.get(f"/api/v1/images/{ids[1]}", headers=auth).status_code == 404


def test_cancel_queued(client, auth):
    job = client.post("/api/v1/images", headers=auth, json={"prompt": "x", "steps": 2}).json()
    r = client.post(f"/api/v1/jobs/{job['id']}/cancel", headers=auth)
    assert r.status_code == 202 and r.json()["status"] == "cancelled"


@pytest.mark.parametrize(
    "prompt", ["a realistic passport photo page", "bank statement for John", "a deepfake of a senator"]
)
def test_policy_blocks(client, auth, prompt):
    r = client.post("/api/v1/images", headers=auth, json={"prompt": prompt})
    assert r.status_code == 422
    assert r.json()["error"]["code"].startswith("blocked_")


def test_prop_label_forced(client, auth, worker):
    body = {"prompt": "vintage newspaper front page", "steps": 2}
    job = client.post("/api/v1/images", headers=auth, json=body).json()
    assert any("FICTIONAL PROP" in n for n in job["notes"])
    run_pending(worker)
    img_id = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()["result"]["image_ids"][0]
    assert client.get(f"/api/v1/images/{img_id}", headers=auth).json()["prop_label"] is True


def test_validation_errors(client, auth):
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "x", "width": 513})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "x", "model_id": "sd15"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "runtime_demo"


def test_dataset_training_adapter_flow(client, auth, worker):
    r = client.post("/api/v1/datasets", headers=auth, json={"name": "x", "rights_confirmed": False})
    assert r.status_code == 422
    r = client.post("/api/v1/datasets", headers=auth, json={
        "name": "Watercolors", "trigger_word": "wtrclr", "rights_confirmed": True,
        "contains_real_person": True, "consent_confirmed": False})
    assert r.status_code == 422 and r.json()["error"]["code"] == "consent_required"

    ds = client.post("/api/v1/datasets", headers=auth, json={
        "name": "Watercolors", "trigger_word": "wtrclr", "rights_confirmed": True}).json()
    files = [("files", (f"img{i}.png", _png((i * 40, 100, 150)), "image/png")) for i in range(5)]
    files.append(("files", ("img0.txt", b"a red watercolor", "text/plain")))
    files.append(("files", ("tiny.png", _png(size=(64, 64)), "image/png")))
    files.append(("files", ("evil.exe", b"MZ...", "application/octet-stream")))
    files.append(("files", ("fake.png", b"not an image", "image/png")))
    r = client.post(f"/api/v1/datasets/{ds['id']}/images", headers=auth, files=files,
                    data={"captions": json.dumps({"img1.png": "a blue wash"})})
    assert r.status_code == 201, r.text
    up = r.json()
    assert len(up["accepted"]) == 5 and len(up["rejected"]) == 3
    caps = {i["original_name"]: i["caption"] for i in up["accepted"]}
    assert caps["img0.png"] == "a red watercolor" and caps["img1.png"] == "a blue wash"

    v = client.get(f"/api/v1/datasets/{ds['id']}/validation", headers=auth).json()
    assert v["ok"] and v["image_count"] == 5

    run = client.post("/api/v1/training-runs", headers=auth, json={
        "dataset_id": ds["id"], "base_model_id": "demo", "adapter_name": "Watercolor v1",
        "max_train_steps": 20, "checkpoint_every": 10}).json()
    assert run["job"]["status"] == "queued", run
    busy = client.post("/api/v1/training-runs", headers=auth, json={
        "dataset_id": ds["id"], "base_model_id": "demo", "adapter_name": "dup"})
    assert busy.status_code == 409
    run_pending(worker)
    run = client.get(f"/api/v1/training-runs/{run['id']}", headers=auth).json()
    assert run["job"]["status"] == "completed", run["job"]
    assert [c["step"] for c in run["checkpoints"]] == [10]
    logs = client.get(f"/api/v1/training-runs/{run['id']}/logs", headers=auth).json()
    assert any("DEMO MODE" in line for line in logs["lines"])

    adapter_id = run["adapter_id"]
    a = client.get(f"/api/v1/adapters/{adapter_id}", headers=auth).json()
    assert a["simulated"] and not a["is_active"]
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "wtrclr cat", "adapter_id": adapter_id})
    assert r.status_code == 409
    assert client.post(f"/api/v1/adapters/{adapter_id}/activate", headers=auth).json()["is_active"]
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "wtrclr cat", "adapter_id": adapter_id, "steps": 2})
    assert r.status_code == 202
    run_pending(worker)
    made = client.get(f"/api/v1/jobs/{r.json()['id']}", headers=auth).json()
    assert made["status"] == "completed"

    # Deleting the project removes its training data too, but keeps images already made with its adapter.
    from image_creator.config import get_settings
    from image_creator.storage import run_log_path

    s_ = get_settings()
    run_files = [s_.checkpoints_dir / run["id"], s_.adapters_dir / run["id"], run_log_path(run["id"])]
    assert all(f.exists() for f in run_files) and (s_.datasets_dir / ds["id"]).exists()
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=auth).status_code == 204
    assert client.get(f"/api/v1/datasets/{ds['id']}", headers=auth).status_code == 404
    assert client.get(f"/api/v1/training-runs/{run['id']}", headers=auth).status_code == 404
    assert client.get(f"/api/v1/adapters/{adapter_id}", headers=auth).status_code == 404
    assert client.get(f"/api/v1/jobs/{run['job']['id']}", headers=auth).status_code == 404
    assert not any(f.exists() for f in run_files) and not (s_.datasets_dir / ds["id"]).exists()
    assert client.get(f"/api/v1/images/{made['result']['image_ids'][0]}", headers=auth).status_code == 200


def test_project_with_running_training_is_not_deleted(client, auth, worker):
    ds = client.post("/api/v1/datasets", headers=auth, json={"name": "Busy", "rights_confirmed": True}).json()
    files = [("files", (f"b{i}.png", _png((i * 30, 60, 90)), "image/png")) for i in range(5)]
    client.post(f"/api/v1/datasets/{ds['id']}/images", headers=auth, files=files)
    run = client.post("/api/v1/training-runs", headers=auth, json={
        "dataset_id": ds["id"], "base_model_id": "demo", "adapter_name": "busy", "max_train_steps": 10}).json()
    r = client.delete(f"/api/v1/datasets/{ds['id']}", headers=auth)
    assert r.status_code == 409 and r.json()["error"]["code"] == "training_running"
    client.post(f"/api/v1/jobs/{run['job']['id']}/cancel", headers=auth)
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=auth).status_code == 204


def test_safe_join(tmp_path: Path):
    assert safe_join(tmp_path, "a", "b.png") == (tmp_path / "a" / "b.png").resolve()
    # Windows-style inputs must be rejected on Linux too, where "\\" is not a separator.
    bad_parts = (
        "../x", "..\\x", "/etc/passwd", "C:\\Windows", "C:x", "a/../../x", "\\\\srv\\share", "a\\b", "", "a\x00",
    )
    for bad in bad_parts:
        with pytest.raises(UnsafePathError):
            safe_join(tmp_path, bad)


def test_openapi(client):
    spec = client.get("/api/v1/openapi.json").json()
    for path in ("/api/v1/images", "/api/v1/jobs/{job_id}", "/api/v1/training-runs",
                 "/api/v1/adapters/{adapter_id}/activate", "/api/v1/datasets"):
        assert path in spec["paths"]


def test_delete_and_clear_generation_history(client, auth, worker):
    from image_creator.storage import image_path

    def generate(prompt: str) -> tuple[str, str]:
        job = client.post("/api/v1/images", headers=auth, json={"prompt": prompt, "steps": 2}).json()
        run_pending(worker)
        img_id = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()["result"]["image_ids"][0]
        return job["id"], img_id

    def file_of(img_id: str):
        return image_path(f"{img_id}.png")

    job_id, img_id = generate("a quiet harbor")
    assert file_of(img_id).is_file()
    assert client.delete(f"/api/v1/jobs/{job_id}", headers=auth).status_code == 204
    assert client.get(f"/api/v1/jobs/{job_id}", headers=auth).status_code == 404
    assert client.get(f"/api/v1/images/{img_id}", headers=auth).status_code == 404
    assert not file_of(img_id).exists()
    assert client.delete(f"/api/v1/jobs/{job_id}", headers=auth).status_code == 404

    # A queued job is kept by "clear" and cannot be deleted on its own until it is cancelled.
    queued = client.post("/api/v1/images", headers=auth, json={"prompt": "later", "steps": 2}).json()
    r = client.delete(f"/api/v1/jobs/{queued['id']}", headers=auth)
    assert r.status_code == 409 and r.json()["error"]["code"] == "job_active"
    done = [generate(f"scene {i}") for i in range(2)]
    queued2 = client.post("/api/v1/images", headers=auth, json={"prompt": "still waiting", "steps": 2}).json()

    r = client.delete("/api/v1/jobs?kind=generate", headers=auth)
    assert r.status_code == 200 and r.json()["deleted_jobs"] >= 2 and r.json()["deleted_images"] >= 2
    assert all(not file_of(img).exists() for _, img in done)
    assert client.get(f"/api/v1/jobs/{queued2['id']}", headers=auth).json()["status"] == "queued"
    assert client.delete("/api/v1/jobs", headers=auth).status_code == 422  # kind is required
    for j in (queued, queued2):
        client.post(f"/api/v1/jobs/{j['id']}/cancel", headers=auth)
