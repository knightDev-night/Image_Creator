"""Download a base model into data/models/base/<id> as one ready-to-load diffusers folder.

Besides the model repo itself this can (per ModelSpec):
  * replace its vae/ with a separate, recommended VAE repo;
  * add the standard Stable Diffusion safety checker when the repo ships without one, so the app's
    "safety checker filtered this output" protection applies to every real model;
  * rewrite full-precision weights as fp16, halving the RAM needed to load them.
README.md / LICENSE files are kept next to the weights so each license travels with them.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

from .registry import MODELS, ModelSpec, is_installed, model_dir

SAFETY_FILES = ("safety_checker/config.json", "safety_checker/model.fp16.safetensors",
                "feature_extractor/preprocessor_config.json")


def download_patterns(spec: ModelSpec) -> list[str]:
    if spec.hf_allow:
        return list(spec.hf_allow)
    patterns = ["*.json", "*.txt", "tokenizer/*", "scheduler/*", "README.md", "LICENSE*", "*.md"]
    patterns += [f"*/*.{spec.hf_variant}.safetensors"] if spec.hf_variant else ["*/*.safetensors"]
    return patterns


def enable_safety_checker(model_index: dict) -> dict:
    """Point a pipeline's model_index.json at the standard safety checker and feature extractor."""
    out = dict(model_index)
    out["safety_checker"] = ["stable_diffusion", "StableDiffusionSafetyChecker"]
    out["feature_extractor"] = ["transformers", "CLIPImageProcessor"]
    out["requires_safety_checker"] = True
    return out


def to_half_precision(path: Path, chunk_bytes: int = 64 << 20) -> bool:
    """Rewrite the F32 tensors of a .safetensors file as F16, streaming, so memory use stays small.

    Returns False (and leaves the file alone) when it holds no F32 tensors, so it is safe to run again.
    """
    import numpy as np

    assert chunk_bytes % 4 == 0
    with path.open("rb") as src:
        (header_len,) = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(header_len))
        meta = header.pop("__metadata__", None)
        if not any(t["dtype"] == "F32" for t in header.values()):
            return False
        data_start = 8 + header_len
        tensors = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
        out: dict[str, dict] = {"__metadata__": meta} if meta is not None else {}
        offset = 0
        for name, t in tensors:
            begin, end = t["data_offsets"]
            half = t["dtype"] == "F32"
            size = (end - begin) // 2 if half else end - begin
            out[name] = {"dtype": "F16" if half else t["dtype"], "shape": t["shape"],
                         "data_offsets": [offset, offset + size]}
            offset += size
        out_header = json.dumps(out, separators=(",", ":")).encode()
        out_header += b" " * (-len(out_header) % 8)  # the format pads the header to 8 bytes
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as dst:
            dst.write(struct.pack("<Q", len(out_header)) + out_header)
            for _name, t in tensors:
                begin, end = t["data_offsets"]
                src.seek(data_start + begin)
                left = end - begin
                while left:
                    buf = src.read(min(left, chunk_bytes))
                    if not buf:
                        raise OSError(f"{path} is truncated")
                    left -= len(buf)
                    if t["dtype"] == "F32":
                        buf = np.frombuffer(buf, "<f4").astype("<f2").tobytes()
                    dst.write(buf)
    tmp.replace(path)
    return True


def _install_safety_checker(spec: ModelSpec, target: Path) -> None:
    assert spec.safety_checker_from
    repo, revision = spec.safety_checker_from
    # Reuse the copy inside an installed model from the same repo (e.g. sd15) instead of downloading it again.
    local = next((model_dir(m.id) for m in MODELS.values()
                  if m.hf_repo == repo and m.id != spec.id and is_installed(m.id)), None)
    if local and all((local / f).is_file() for f in SAFETY_FILES):
        for f in SAFETY_FILES:
            (target / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local / f, target / f)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo, revision=revision, local_dir=str(target), allow_patterns=list(SAFETY_FILES))
    # The model's own weights have no variant suffix, so the pipeline loads without variant="fp16": give the
    # (fp16) safety checker the plain file name it will look for. It is cast to the pipeline dtype on load.
    fp16 = target / "safety_checker" / "model.fp16.safetensors"
    fp16.replace(target / "safety_checker" / "model.safetensors")


def _finish(spec: ModelSpec, target: Path) -> None:
    """Local steps after the download. Each is idempotent, so they also upgrade an existing install."""
    for folder in spec.half_precision:
        for f in sorted((target / folder).glob("*.safetensors")):
            to_half_precision(f)


def install(spec: ModelSpec) -> Path:
    assert spec.hf_repo
    target = model_dir(spec.id)
    if is_installed(spec.id):
        # Never call Hugging Face again here: it re-downloads files that the local steps have rewritten.
        _finish(spec, target)
        return target

    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=spec.hf_repo, revision=spec.hf_revision, local_dir=str(target),
                      allow_patterns=download_patterns(spec))
    if spec.vae_repo:
        repo, revision = spec.vae_repo
        shutil.rmtree(target / "vae", ignore_errors=True)
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(target / "vae"),
                          allow_patterns=["config.json", "diffusion_pytorch_model.safetensors", "README.md"])
    if spec.safety_checker_from:
        _install_safety_checker(spec, target)
        index_path = target / "model_index.json"
        index = enable_safety_checker(json.loads(index_path.read_text(encoding="utf-8")))
        index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    # Last, once nothing more will be fetched from the model repo (it would replace rewritten files).
    _finish(spec, target)
    return target
