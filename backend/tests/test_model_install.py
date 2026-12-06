"""Model installation without the network: a fake snapshot_download stands in for Hugging Face."""

import json
import shutil
import struct
import sys
import types
from pathlib import Path

import pytest

from image_creator.model_install import SAFETY_FILES, enable_safety_checker, install, to_half_precision
from image_creator.registry import MODELS, is_installed, model_dir

NO_SAFETY_INDEX = {"_class_name": "StableDiffusionPipeline", "safety_checker": [None, None],
                   "feature_extractor": [None, None], "requires_safety_checker": None,
                   "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}


def _write(path: Path, data: bytes | str = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


def _safetensors(tensors: dict[str, tuple[str, list[int], bytes]], meta: dict | None = None) -> bytes:
    """A .safetensors file built by hand: 8-byte header length, JSON header, then the raw tensor data."""
    header: dict = {"__metadata__": meta} if meta else {}
    data, offset = b"", 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        data, offset = data + raw, offset + len(raw)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h + data


def _read_safetensors(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8:8 + n]), raw[8 + n:]


F32_UNET = _safetensors({"w": ("F32", [3], struct.pack("<3f", 1.0, -2.5, 0.125))})


@pytest.fixture
def fake_hub(monkeypatch):
    """Records snapshot_download calls and writes plausible files for each repo."""
    calls: list[dict] = []

    def snapshot_download(repo_id, revision=None, local_dir=None, allow_patterns=None):
        calls.append({"repo": repo_id, "revision": revision, "allow": allow_patterns})
        root = Path(local_dir)
        if repo_id == MODELS["rv51"].hf_repo:
            _write(root / "model_index.json", json.dumps(NO_SAFETY_INDEX))
            _write(root / "unet" / "diffusion_pytorch_model.safetensors", F32_UNET)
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
    header, _ = _read_safetensors(root / "unet" / "diffusion_pytorch_model.safetensors")
    assert header["w"]["dtype"] == "F16"  # converted to half precision, last
    assert is_installed("rv51")

    # Running it again downloads nothing: Hugging Face would replace the converted files.
    calls = len(fake_hub)
    install(spec)
    assert len(fake_hub) == calls


def test_half_precision_conversion_streams_and_keeps_values(tmp_path):
    np = pytest.importorskip("numpy")
    weights = np.arange(-6, 6, dtype="<f4") / 4
    ids = struct.pack("<2q", 7, -1)
    f = tmp_path / "model.safetensors"
    f.write_bytes(_safetensors({"ids": ("I64", [2], ids), "w": ("F32", [3, 4], weights.tobytes())},
                               meta={"format": "pt"}))

    assert to_half_precision(f, chunk_bytes=8) is True  # small chunks: tensors span several reads
    header, data = _read_safetensors(f)
    assert header["__metadata__"] == {"format": "pt"}
    assert header["ids"] == {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]}  # original order kept
    assert header["w"] == {"dtype": "F16", "shape": [3, 4], "data_offsets": [16, 40]}
    assert data[0:16] == ids
    assert (np.frombuffer(data[16:40], "<f2") == weights).all()
    assert (8 + struct.unpack("<Q", f.read_bytes()[:8])[0]) % 8 == 0

    before = f.read_bytes()
    assert to_half_precision(f) is False and f.read_bytes() == before  # already fp16: untouched
    assert not list(tmp_path.glob("*.tmp"))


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
