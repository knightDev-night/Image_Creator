"""Model installation without the network: a fake snapshot_download stands in for Hugging Face."""

import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from image_creator.model_install import SAFETY_FILES, enable_safety_checker, install
from image_creator.registry import MODELS, is_installed, model_dir

NO_SAFETY_INDEX = {"_class_name": "StableDiffusionPipeline", "safety_checker": [None, None],
                   "feature_extractor": [None, None], "requires_safety_checker": None,
                   "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}


def _write(path: Path, data: bytes | str = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


@pytest.fixture
def fake_hub(monkeypatch):
    """Records snapshot_download calls and writes plausible files for each repo."""
    calls: list[dict] = []

    def snapshot_download(repo_id, revision=None, local_dir=None, allow_patterns=None):
        calls.append({"repo": repo_id, "revision": revision, "allow": allow_patterns})
        root = Path(local_dir)
        if repo_id == MODELS["rv51"].hf_repo:
            _write(root / "model_index.json", json.dumps(NO_SAFETY_INDEX))
            _write(root / "unet" / "diffusion_pytorch_model.safetensors")
            _write(root / "README.md", "license: creativeml-openrail-m")
        elif repo_id == MODELS["rv51"].vae_repo[0]:
            _write(root / "config.json", "{}")
            _write(root / "diffusion_pytorch_model.safetensors", b"ft-mse")
        else:  # the SD 1.5 repo, asked only for the safety checker files
            for f in SAFETY_FILES:
                _write(root / f)
        return str(root)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    shutil.rmtree(model_dir("rv51"), ignore_errors=True)
    shutil.rmtree(model_dir("sd15"), ignore_errors=True)
    yield calls
    shutil.rmtree(model_dir("rv51"), ignore_errors=True)
    shutil.rmtree(model_dir("sd15"), ignore_errors=True)


def test_enable_safety_checker():
    out = enable_safety_checker(NO_SAFETY_INDEX)
    assert out["safety_checker"] == ["stable_diffusion", "StableDiffusionSafetyChecker"]
    assert out["feature_extractor"] == ["transformers", "CLIPImageProcessor"]
    assert out["requires_safety_checker"] is True and out["unet"] == NO_SAFETY_INDEX["unet"]


def test_install_realistic_vision_with_vae_and_safety_checker(fake_hub):
    spec = MODELS["rv51"]
    assert not is_installed("rv51")
    root = install(spec)

    # Pinned revisions, and only the diffusers folders: no 4 GB single-file checkpoints, no repo VAE.
    model_call = fake_hub[0]
    assert model_call["revision"] == spec.hf_revision and "unet/*" in model_call["allow"]
    assert not any(p.endswith((".ckpt", "*.safetensors")) and "/" not in p for p in model_call["allow"])
    assert "vae/*" not in model_call["allow"]
    assert fake_hub[1]["repo"] == "stabilityai/sd-vae-ft-mse" and fake_hub[1]["revision"] == spec.vae_repo[1]

    assert (root / "vae" / "diffusion_pytorch_model.safetensors").read_bytes() == b"ft-mse"
    assert (root / "safety_checker" / "model.safetensors").is_file()
    assert not (root / "safety_checker" / "model.fp16.safetensors").exists()
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    assert index["safety_checker"][0] == "stable_diffusion" and index["requires_safety_checker"] is True
    assert (root / "README.md").is_file()  # the license travels with the weights
    assert is_installed("rv51")


def test_safety_checker_is_copied_from_installed_sd15(fake_hub):
    sd15 = model_dir("sd15")
    _write(sd15 / "model_index.json", "{}")
    _write(sd15 / "unet" / "diffusion_pytorch_model.fp16.safetensors")
    _write(sd15 / "vae" / "diffusion_pytorch_model.fp16.safetensors")
    for f in SAFETY_FILES:
        _write(sd15 / f, b"local copy")
    assert is_installed("sd15")

    install(MODELS["rv51"])
    assert [c["repo"] for c in fake_hub] == [MODELS["rv51"].hf_repo, "stabilityai/sd-vae-ft-mse"]  # no 3rd download
    assert (model_dir("rv51") / "safety_checker" / "model.safetensors").read_bytes() == b"local copy"


def test_partial_download_is_not_installed(fake_hub):
    root = model_dir("rv51")
    _write(root / "model_index.json", "{}")  # written first by Hugging Face, before any weights
    assert not is_installed("rv51")
    _write(root / "unet" / "diffusion_pytorch_model.safetensors")
    _write(root / "vae" / "diffusion_pytorch_model.safetensors")
    assert not is_installed("rv51")  # still missing the safety checker it needs
    _write(root / "safety_checker" / "model.safetensors")
    assert is_installed("rv51")
