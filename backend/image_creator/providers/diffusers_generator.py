"""Real local inference with Hugging Face diffusers. Weights are loaded from data/models/base only
(``local_files_only=True``): this provider never downloads anything."""

from __future__ import annotations

import logging
from typing import Any

from ..policy import load_policy
from ..registry import MODELS, model_dir
from .base import GeneratedOutput, GenerationRequest, ImageGenerator, JobCancelled, ProviderError

log = logging.getLogger(__name__)

SAMPLERS = {
    "euler_a": "EulerAncestralDiscreteScheduler",
    "euler": "EulerDiscreteScheduler",
    "dpmpp_2m": "DPMSolverMultistepScheduler",
    "ddim": "DDIMScheduler",
}

# The noise schedule the model was trained with. Only these settings carry over when the sampler changes:
# solver-specific ones from a model's own scheduler (e.g. Realistic Vision ships DEIS with
# algorithm_type="deis") are invalid for other samplers.
SCHEDULE_KEYS = ("num_train_timesteps", "beta_start", "beta_end", "beta_schedule", "trained_betas",
                 "prediction_type", "steps_offset", "set_alpha_to_one", "clip_sample", "timestep_spacing",
                 "rescale_betas_zero_snr")


def sampler_config(model_config: Any) -> dict[str, Any]:
    return {k: model_config[k] for k in SCHEDULE_KEYS if k in model_config}


def resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class DiffusersImageGenerator(ImageGenerator):
    simulated = False

    def __init__(self, device: str = "auto") -> None:
        self.device_pref = device
        self._pipe: Any = None
        self._model_id: str | None = None
        self._lora_loaded: str | None = None
        self._safety: bool | None = None

    # ------------------------------------------------------------------ loading
    def _load(self, model_id: str) -> Any:
        safety = load_policy().images.safety_checker  # from the policy file; changing it reloads the model
        if self._pipe is not None and self._model_id == model_id and self._safety == safety:
            return self._pipe
        self.unload()
        import torch
        from diffusers import AutoPipelineForText2Image

        spec = MODELS[model_id]
        device = resolve_device(self.device_pref)
        dtype = torch.float16 if device == "cuda" else torch.float32
        path = model_dir(model_id)
        log.info("loading base model", extra={"model_id": model_id, "device": device})
        kwargs: dict[str, Any] = {"torch_dtype": dtype, "local_files_only": True, "use_safetensors": True}
        if spec.family == "sd15" and not safety:
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        if spec.hf_variant:  # downloaded files are fp16-variant; they upcast fine for CPU fp32
            kwargs["variant"] = spec.hf_variant
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(str(path), **kwargs)
        except (OSError, ValueError):
            kwargs.pop("variant", None)
            pipe = AutoPipelineForText2Image.from_pretrained(str(path), **kwargs)

        vram = 0.0
        if device == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if device == "cuda" and spec.family == "sdxl" and vram < 10:
            pipe.enable_model_cpu_offload()  # keeps peak VRAM ~5-6 GB at the cost of speed
        else:
            pipe.to(device)
        if device == "cuda" and vram < 8:
            pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        self._pipe, self._model_id, self._safety = pipe, model_id, safety
        return pipe

    def unload(self) -> None:
        if self._pipe is None:
            return
        import gc

        import torch

        self._pipe = None
        self._model_id = None
        self._lora_loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _set_sampler(self, pipe: Any, sampler: str) -> None:
        import diffusers

        cls = getattr(diffusers, SAMPLERS.get(sampler, "EulerAncestralDiscreteScheduler"))
        pipe.scheduler = cls.from_config(sampler_config(pipe.scheduler.config))

    def _set_lora(self, pipe: Any, req: GenerationRequest) -> None:
        wanted = str(req.adapter_path) if req.adapter_path else None
        if self._lora_loaded and self._lora_loaded != wanted:
            pipe.unload_lora_weights()
            self._lora_loaded = None
        if wanted and self._lora_loaded != wanted:
            weight = req.adapter_path / "pytorch_lora_weights.safetensors"  # type: ignore[operator]
            if not weight.is_file():
                raise ProviderError("adapter_missing", "Adapter weights file not found on disk.")
            pipe.load_lora_weights(str(req.adapter_path), weight_name=weight.name, adapter_name="active")
            self._lora_loaded = wanted
        if wanted:
            pipe.set_adapters(["active"], adapter_weights=[req.adapter_scale])

    # --------------------------------------------------------------- generation
    def generate(self, req: GenerationRequest, progress):  # type: ignore[no-untyped-def,override]
        import torch

        try:
            pipe = self._load(req.model_id)
            self._set_sampler(pipe, req.sampler)
            self._set_lora(pipe, req)
            gen_device = "cpu" if self.device_pref == "cpu" or not torch.cuda.is_available() else "cuda"
            outputs: list[GeneratedOutput] = []
            for i in range(req.num_images):
                seed = req.seed + i

                def on_step(_pipe: Any, step: int, _t: Any, kw: dict[str, Any], i: int = i) -> dict[str, Any]:
                    frac = (i + (step + 1) / req.steps) / req.num_images
                    progress(frac, f"Image {i + 1}/{req.num_images}, step {step + 1}/{req.steps}")
                    return kw

                result = pipe(
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt or None,
                    width=req.width,
                    height=req.height,
                    num_inference_steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    generator=torch.Generator(device=gen_device).manual_seed(seed),
                    callback_on_step_end=on_step,
                )
                nsfw = getattr(result, "nsfw_content_detected", None)
                if nsfw and nsfw[0]:
                    raise ProviderError(
                        "safety_filtered", "The model's safety checker filtered this output. Adjust the prompt."
                    )
                outputs.append(GeneratedOutput(image=result.images[0], seed=seed))
            return outputs
        except JobCancelled:
            raise
        except torch.cuda.OutOfMemoryError as e:
            self.unload()
            raise ProviderError(
                "insufficient_memory",
                "The GPU ran out of memory. Lower the resolution or number of images, or close other GPU apps.",
            ) from e
        except MemoryError as e:
            self.unload()
            raise ProviderError(
                "insufficient_memory",
                "The computer ran out of memory (RAM) while loading the model. Close other memory-heavy programs "
                "and try again.",
            ) from e
