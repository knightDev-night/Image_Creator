"""LoRA training for SD1.5-family models with diffusers + peft.

Memory strategy for small GPUs (6-8 GB):
* Latents and text embeddings are pre-computed once, then the VAE and text encoder are freed.
* Only the UNet (fp16, frozen) stays on the GPU; LoRA parameters are fp32 and trained under autocast.
* Gradient checkpointing is on by default.

The base model directory is opened read-only (local_files_only) and is never written to. Checkpoints and
the final adapter are written to separate directories supplied by the worker.
"""

from __future__ import annotations

import gc
import logging
import math
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..registry import MODELS, model_dir
from .base import JobCancelled, LoraTrainer, ProviderError, TrainingCallbacks, TrainingRequest, TrainingResult

log = logging.getLogger(__name__)


def _load_image(path: Path, size: int, flip: bool) -> Any:
    import numpy as np
    import torch

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.LANCZOS)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        im = im.crop((left, top, left + size, top + size))
        if flip:
            im = ImageOps.mirror(im)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _save_lora(unet: Any, out_dir: Path) -> None:
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    out_dir.mkdir(parents=True, exist_ok=True)
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(out_dir), unet_lora_layers=state, safe_serialization=True
    )


class DiffusersLoraTrainer(LoraTrainer):
    simulated = False

    def __init__(self, device: str = "auto") -> None:
        self.device_pref = device

    def train(self, req: TrainingRequest, cb: TrainingCallbacks) -> TrainingResult:
        import torch

        if not torch.cuda.is_available():
            raise ProviderError("insufficient_memory", "LoRA training requires a CUDA GPU.")
        spec = MODELS[req.base_model_id]
        if spec.family != "sd15":
            raise ProviderError("training_unsupported", f"The built-in trainer supports SD1.5 models, not {spec.name}.")
        try:
            return self._train(req, cb)
        except JobCancelled:
            raise
        except torch.cuda.OutOfMemoryError as e:
            raise ProviderError(
                "insufficient_memory",
                "GPU out of memory during training. Lower resolution/rank/batch size or close other GPU apps.",
            ) from e
        except MemoryError as e:
            raise ProviderError(
                "insufficient_memory",
                "The computer ran out of memory (RAM) during training. Close other memory-heavy programs "
                "and try again.",
            ) from e
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    def _train(self, req: TrainingRequest, cb: TrainingCallbacks) -> TrainingResult:
        import torch
        import torch.nn.functional as F
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from transformers import CLIPTextModel, CLIPTokenizer

        spec = MODELS[req.base_model_id]
        path = str(model_dir(req.base_model_id))
        device = "cuda"
        weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(req.mixed_precision, torch.float32)
        torch.manual_seed(req.seed)
        rng = random.Random(req.seed)

        def load(cls: Any, sub: str, **kw: Any) -> Any:
            try:
                return cls.from_pretrained(path, subfolder=sub, local_files_only=True, variant=spec.hf_variant, **kw)
            except (OSError, ValueError):
                return cls.from_pretrained(path, subfolder=sub, local_files_only=True, **kw)

        # ---- 1. Pre-compute text embeddings, then free the text encoder.
        cb.log("Loading tokenizer and text encoder (read-only)...")
        tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer", local_files_only=True)
        text_encoder = load(CLIPTextModel, "text_encoder", torch_dtype=weight_dtype).to(device)
        text_encoder.requires_grad_(False)
        embeds = []
        with torch.no_grad():
            for item in req.images:
                ids = tokenizer(item.caption, padding="max_length", max_length=tokenizer.model_max_length,
                                truncation=True, return_tensors="pt").input_ids.to(device)
                embeds.append(text_encoder(ids)[0][0].to("cpu", dtype=weight_dtype))
        del text_encoder
        torch.cuda.empty_cache()
        cb.progress(0.0, "Encoded captions")

        # ---- 2. Pre-compute latents (original + horizontal flip), then free the VAE.
        cb.log("Encoding images to latents...")
        vae = load(AutoencoderKL, "vae", torch_dtype=torch.float32).to(device)
        vae.requires_grad_(False)
        latents: list[tuple[Any, Any]] = []
        with torch.no_grad():
            for n, item in enumerate(req.images):
                pair = []
                for flip in (False, True):
                    px = _load_image(item.path, req.resolution, flip).unsqueeze(0).to(device)
                    lat = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
                    pair.append(lat[0].to("cpu", dtype=weight_dtype))
                latents.append((pair[0], pair[1]))
                cb.progress(0.0, f"Encoded image {n + 1}/{len(req.images)}")
        del vae
        torch.cuda.empty_cache()

        # ---- 3. UNet + LoRA.
        cb.log(f"Loading UNet ({req.mixed_precision}) and attaching LoRA rank={req.rank} alpha={req.alpha}...")
        noise_scheduler = DDPMScheduler.from_pretrained(path, subfolder="scheduler", local_files_only=True)
        unet = load(UNet2DConditionModel, "unet", torch_dtype=weight_dtype)
        unet.requires_grad_(False)
        unet.to(device)
        unet.add_adapter(
            LoraConfig(r=req.rank, lora_alpha=req.alpha, init_lora_weights="gaussian",
                       target_modules=["to_k", "to_q", "to_v", "to_out.0"])
        )
        params = []
        for p in unet.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
                params.append(p)
        if req.gradient_checkpointing:
            unet.enable_gradient_checkpointing()
        unet.train()
        optimizer = torch.optim.AdamW(params, lr=req.learning_rate, weight_decay=1e-2)
        use_scaler = weight_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        warmup = max(1, int(req.max_train_steps * 0.05))
        n_params = sum(p.numel() for p in params)
        cb.log(f"Trainable LoRA parameters: {n_params:,}. Peak VRAM so far: "
               f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

        # ---- 4. Training loop.
        loss_ema: float | None = None
        for step in range(1, req.max_train_steps + 1):
            lr = req.learning_rate * min(1.0, step / warmup)
            for g in optimizer.param_groups:
                g["lr"] = lr
            step_loss = 0.0
            for _ in range(req.gradient_accumulation_steps):
                idx = [rng.randrange(len(latents)) for _ in range(req.batch_size)]
                lat = torch.stack([latents[i][rng.random() < 0.5] for i in idx]).to(device, torch.float32)
                enc = torch.stack([embeds[i] for i in idx]).to(device)
                noise = torch.randn_like(lat)
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (lat.shape[0],), device=device).long()
                noisy = noise_scheduler.add_noise(lat, noise, t)
                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(lat, noise, t)
                else:
                    target = noise
                with torch.autocast("cuda", dtype=weight_dtype, enabled=weight_dtype != torch.float32):
                    pred = unet(noisy.to(weight_dtype), t, enc, return_dict=False)[0]
                loss = F.mse_loss(pred.float(), target.float()) / req.gradient_accumulation_steps
                scaler.scale(loss).backward()
                step_loss += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if not math.isfinite(step_loss):
                raise ProviderError("training_diverged",
                                    f"Loss became non-finite at step {step}. Lower the learning rate.")
            loss_ema = step_loss if loss_ema is None else 0.98 * loss_ema + 0.02 * step_loss

            cb.progress(step / req.max_train_steps, f"Step {step}/{req.max_train_steps}, loss {loss_ema:.4f}")
            if step % 25 == 0 or step == 1:
                cb.log(f"step={step} loss={loss_ema:.4f} lr={lr:.2e} "
                       f"vram_peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GB")
            if req.checkpoint_every and step % req.checkpoint_every == 0 and step < req.max_train_steps:
                ck = req.checkpoints_dir / f"step-{step:06d}"
                _save_lora(unet, ck)
                cb.checkpoint(step, ck, loss_ema)
                cb.log(f"Saved checkpoint at step {step}")

        _save_lora(unet, req.adapter_out_dir)
        cb.log("Saved final adapter.")
        del unet, optimizer
        return TrainingResult(adapter_dir=req.adapter_out_dir, final_loss=loss_ema, steps=req.max_train_steps)
