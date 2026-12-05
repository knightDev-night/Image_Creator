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
    return (model_dir(model_id) / "model_index.json").is_file()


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
