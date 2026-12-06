"""Model registry: known base models, their local paths, memory requirements and readiness.

Memory figures are conservative estimates for fp16 diffusers pipelines at the default resolution.
They are used to refuse work that will not fit, not to promise that work will fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import get_settings
from .hardware import HardwareInfo, detect_hardware
from .storage import safe_join


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str  # sd15 | sdxl | demo
    hf_repo: str | None
    hf_variant: str | None
    default_size: int
    download_gb: float
    min_vram_inference_gb: float
    min_vram_training_gb: float
    supports_training: bool
    notes: str
    license: str = ""
    # Pinned Hugging Face revision (commit sha) so every download gets the same files.
    hf_revision: str | None = None
    # Files to fetch from hf_repo; None = the standard diffusers layout (see cli.download_patterns).
    hf_allow: tuple[str, ...] | None = None
    # (repo, revision) of a separate VAE that replaces the repo's own vae/ folder.
    vae_repo: tuple[str, str] | None = None
    # (repo, revision) to take the standard SD safety checker from, for repos that ship without one.
    safety_checker_from: tuple[str, str] | None = None
    # Folders whose full-precision (F32) weights are rewritten as F16 after download. Generation runs in fp16
    # anyway; this halves the RAM needed to load the model and its disk use.
    half_precision: tuple[str, ...] = ()


MODELS: dict[str, ModelSpec] = {
    "demo": ModelSpec(
        id="demo",
        name="Demo renderer (simulated, no model weights)",
        family="demo",
        hf_repo=None,
        hf_variant=None,
        default_size=512,
        download_gb=0,
        min_vram_inference_gb=0,
        min_vram_training_gb=0,
        supports_training=True,
        notes="Procedural placeholder images stamped SIMULATED. Not real inference.",
    ),
    "sd15": ModelSpec(
        id="sd15",
        name="Stable Diffusion 1.5",
        family="sd15",
        hf_repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
        hf_variant="fp16",
        default_size=512,
        download_gb=2.6,
        min_vram_inference_gb=4.0,
        # fp16 weights + LoRA-only grads + gradient checkpointing + 8-bit-free AdamW at 512px, batch 1.
        min_vram_training_gb=6.0,
        supports_training=True,
        notes="Best fit for 6-8 GB GPUs. Check the model license on Hugging Face before downloading.",
        license="CreativeML OpenRAIL-M",
    ),
    "rv51": ModelSpec(
        id="rv51",
        name="Realistic Vision V5.1 (photorealistic)",
        family="sd15",  # an SD 1.5 fine-tune: same architecture, memory needs and LoRA trainer
        hf_repo="SG161222/Realistic_Vision_V5.1_noVAE",
        hf_variant=None,  # the diffusers folders are full precision; they load as fp16 on the GPU
        default_size=512,
        download_gb=4.3,
        min_vram_inference_gb=4.0,
        min_vram_training_gb=6.0,
        supports_training=True,
        notes="Community SD 1.5 fine-tune for photorealistic images, with Stability's sd-vae-ft-mse VAE as its "
        "author recommends. Author's tips: DPM++ 2M sampler, guidance 3.5-7, and a negative prompt such as "
        "'cartoon, cgi, 3d, render, deformed, blurry, bad anatomy'.",
        license="CreativeML OpenRAIL-M (model); MIT (VAE)",
        hf_revision="1e9f017a7b1eaefb63a1900ea6c5953d2739fd21",
        hf_allow=("model_index.json", "README.md", "scheduler/*", "text_encoder/*", "tokenizer/*", "unet/*"),
        vae_repo=("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493"),
        safety_checker_from=("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"),
        half_precision=("unet", "text_encoder"),
    ),
    "sdxl": ModelSpec(
        id="sdxl",
        name="Stable Diffusion XL 1.0",
        family="sdxl",
        hf_repo="stabilityai/stable-diffusion-xl-base-1.0",
        hf_variant="fp16",
        default_size=1024,
        download_gb=7.0,
        # Below ~10 GB the pipeline runs with model CPU offload (slower).
        min_vram_inference_gb=6.0,
        min_vram_training_gb=12.0,
        supports_training=False,  # trainer currently implements SD1.5-family only
        notes="Inference uses CPU offload below 10 GB VRAM. LoRA training not supported by the built-in trainer.",
        license="CreativeML Open RAIL++-M",
    ),
}


def model_dir(model_id: str) -> Path:
    return safe_join(get_settings().base_models_dir, model_id)


def is_installed(model_id: str) -> bool:
    spec = MODELS.get(model_id)
    if spec is None:
        return False
    if spec.family == "demo":
        return True
    root = model_dir(model_id)
    # Hugging Face writes each file under a temporary name and renames it when complete, so finished weight
    # files mean the download finished; model_index.json alone appears first and proves nothing.
    parts = ["unet", "vae"] + (["safety_checker"] if spec.safety_checker_from else [])
    return (root / "model_index.json").is_file() and all(any((root / p).glob("*.safetensors")) for p in parts)


def readiness(
    model_id: str, purpose: str = "inference", hw: HardwareInfo | None = None, runtime: str | None = None
) -> tuple[bool, str | None, str | None]:
    """Return (ready, error_code, message) for using a model in the configured runtime.

    ``hw``/``runtime`` should come from the live worker heartbeat when available, because the worker
    (not the API process) runs the model."""
    settings = get_settings()
    spec = MODELS.get(model_id)
    if spec is None:
        return False, "unknown_model", f"Unknown model '{model_id}'."
    if spec.family == "demo":
        return True, None, None
    if (runtime or settings.runtime) == "demo":
        return False, "runtime_demo", (
            "The worker is running in demo mode. Set IMAGE_CREATOR_RUNTIME=diffusers to use real models, "
            "or choose the 'demo' model."
        )
    if purpose == "training" and not spec.supports_training:
        return False, "training_unsupported", f"LoRA training is not supported for {spec.name}."
    if not is_installed(model_id):
        return False, "model_missing", (
            f"{spec.name} weights are not installed. Run: image-creator models download {model_id} "
            f"(about {spec.download_gb} GB)."
        )
    hw = hw or detect_hardware()
    if not hw.diffusers_installed or not hw.torch_installed:
        return False, "ml_deps_missing", "torch/diffusers are not installed. See README 'Real model setup'."
    if purpose == "training" and not hw.peft_installed:
        return False, "ml_deps_missing", "peft is not installed. See README 'Real model setup'."
    need = spec.min_vram_training_gb if purpose == "training" else spec.min_vram_inference_gb
    have = hw.best_vram_gb
    if not hw.cuda_available:
        if purpose == "training":
            return False, "insufficient_memory", "LoRA training requires a CUDA GPU; none is available to torch."
        return True, None, "No CUDA GPU available to torch: inference will run on CPU and be very slow."
    if have + 0.25 < need:
        return False, "insufficient_memory", (
            f"{spec.name} {purpose} needs about {need:g} GB VRAM; this GPU reports {have:g} GB."
        )
    return True, None, None
