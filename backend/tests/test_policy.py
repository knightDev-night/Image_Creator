"""The rules live in the policy file only: none in the program, edits apply without a restart."""

import io
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from image_creator import policy
from image_creator.config import PROJECT_ROOT

from .conftest import run_pending

DATASET = {"name": "Mine", "trigger_word": "mne"}


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    monkeypatch.setattr(policy, "policy_path", lambda: path)
    version = iter(range(1, 1000))

    def write(data: dict | str | None) -> Path:
        if data is None:
            path.unlink(missing_ok=True)
            return path
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        t = 1_700_000_000 + next(version)  # a new mtime each write, so the change is always seen
        os.utime(path, (t, t))
        return path

    return write


def test_no_policy_file_means_no_rules(client, auth, policy_file):
    policy_file(None)
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "a realistic passport, deepfake", "steps": 2})
    assert r.status_code == 202 and not any("stamp" in n for n in r.json()["notes"])
    assert client.post("/api/v1/datasets", headers=auth, json={**DATASET, "rights_confirmed": False}).status_code == 201
    p = client.get("/api/v1/policy").json()
    assert p["rules"] == [] and not p["require_rights_confirmation"] and not p["safety_checker"]
    assert not p["visible_label_default"] and not p["metadata_label"]


def test_own_rules_apply_without_restart(client, auth, worker, policy_file):
    policy_file({"prompt_rules": [
        {"name": "no cats", "action": "block", "code": "no_cats", "message": "Cats are off today.",
         "patterns": ["cats?"]},
        {"name": "concept", "action": "stamp", "stamp_text": "CONCEPT ART", "patterns": ["castle"]},
    ]})
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "A Cat on a sofa"})
    assert r.status_code == 422
    assert (r.json()["error"]["code"], r.json()["error"]["message"]) == ("no_cats", "Cats are off today.")
    assert client.post("/api/v1/images", headers=auth, json={"prompt": "a passport", "steps": 2}).status_code == 202

    job = client.post("/api/v1/images", headers=auth, json={"prompt": "a castle on a hill", "steps": 2}).json()
    assert any("CONCEPT ART" in n for n in job["notes"])
    run_pending(worker)
    img_id = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()["result"]["image_ids"][0]
    img = client.get(f"/api/v1/images/{img_id}", headers=auth).json()
    assert img["prop_label"] is True and img["visible_label"] is False  # file sets no label default

    policy_file({"prompt_rules": []})  # edited: cats are fine now
    assert client.post("/api/v1/images", headers=auth, json={"prompt": "a cat", "steps": 2}).status_code == 202


def test_training_and_label_switches(client, auth, worker, policy_file):
    policy_file({"training": {"require_rights_confirmation": True}, "images": {"visible_label_default": True}})
    r = client.post("/api/v1/datasets", headers=auth, json={**DATASET, "rights_confirmed": False})
    assert r.status_code == 422 and r.json()["error"]["code"] == "rights_not_confirmed"
    r = client.post("/api/v1/datasets", headers=auth, json={
        **DATASET, "rights_confirmed": True, "contains_real_person": True, "consent_confirmed": False})
    assert r.status_code == 201  # consent switch is off
    job = client.post("/api/v1/images", headers=auth, json={"prompt": "x", "steps": 2}).json()
    run_pending(worker)
    img_id = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()["result"]["image_ids"][0]
    assert client.get(f"/api/v1/images/{img_id}", headers=auth).json()["visible_label"] is True


def test_metadata_label_switch(client, auth, worker, policy_file):
    def png_text() -> dict:
        job = client.post("/api/v1/images", headers=auth, json={"prompt": "a lighthouse", "steps": 2}).json()
        run_pending(worker)
        img_id = client.get(f"/api/v1/jobs/{job['id']}", headers=auth).json()["result"]["image_ids"][0]
        f = client.get(f"/api/v1/images/{img_id}/file", headers=auth)
        return Image.open(io.BytesIO(f.content)).text

    policy_file({"images": {"metadata_label": True}})
    assert png_text()["ai_generated"] == "true"
    policy_file({"images": {"metadata_label": False}})
    assert png_text() == {}  # plain PNG: no labels, no generation details


def test_invalid_policy_file_is_reported_not_ignored(client, auth, policy_file):
    policy_file('{"prompt_rules": [{"name": "x", "action": "block", "patterns": ["(unclosed"]}]}')
    r = client.post("/api/v1/images", headers=auth, json={"prompt": "anything"})
    assert r.status_code == 500 and r.json()["error"]["code"] == "policy_file_invalid"
    assert "invalid pattern" in r.json()["error"]["message"]
    policy_file('{"prompt_rules": [], "typo_section": {}}')  # unknown sections are mistakes, not silently ignored
    assert client.post("/api/v1/images", headers=auth, json={"prompt": "x"}).json()["error"]["code"] == \
        "policy_file_invalid"


def test_shipped_policy_file_is_valid():
    shipped = policy.Policy.model_validate(json.loads((PROJECT_ROOT / "policy.json").read_text(encoding="utf-8")))
    assert shipped.prompt_rules and shipped.images.safety_checker
