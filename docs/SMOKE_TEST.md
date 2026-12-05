# End-to-end smoke test on real weights

**Purpose: pipeline test only.** It shows that real generation, LoRA training, adapter activation and
generation with an adapter work end to end on local hardware. The adapter it produces is not a usable model,
and the dataset is synthetic. See [MODELS.md](MODELS.md) for the base model's license and limitations;
synthetic training images do not remove those licensing questions.

## How to run

```bash
# API and worker running with IMAGE_CREATOR_RUNTIME=diffusers, sd15 installed
image-creator keys create --name smoke-real
IMAGE_CREATOR_API_KEY=ic_... python backend/scripts/smoke_real.py --steps 100
```

The script writes `data/smoke/report.json`, `data/smoke/training.log`, the synthetic images and two comparison
images. It exits 0 only if all four checks pass.

## What it does

1. **Generation:** 8 images of "a small ceramic teapot with a blue glaze" in different settings (SD 1.5,
   512x512, 25 steps, DPM++ 2M, fixed seeds). The visible badge is off so the LoRA does not learn it; PNG
   metadata still marks every image `synthetic=true`, `ai_generated=true`.
2. **Training:** a dataset named "SYNTHETIC smoke-test dataset (SD1.5-generated)" (trigger `smksynth`,
   captions prefixed "synthetic image, "), then a LoRA named "PIPELINE TEST ONLY - 100-step LoRA (not a usable
   model)": rank 4, lr 1e-4, 100 steps, fp16, gradient checkpointing, checkpoint at step 50.
3. **Activation** of the resulting adapter.
4. **Generation with the adapter** vs. without it, same prompt and seed, with the mean absolute pixel
   difference between the two.

## Result (2026-12-05)

Hardware: RTX 3060 Laptop GPU, 6 GB VRAM (about 5 GB free at start), 32 GB RAM, Windows 11, PyTorch 2.11.0+cu128,
diffusers 0.43.0, peft 0.22.0.

| Check | Result | Details |
|---|---|---|
| Generation | PASS | 8/8 images, not simulated. First image 70.6 s (includes loading the pipeline), then 8.1 s each |
| Training | PASS | 100 steps in 106.8 s, checkpoint at step 50, final loss 0.106, peak VRAM 3.18 GB |
| Adapter activation | PASS | HTTP 200, adapter file 3.2 MB (`pytorch_lora_weights.safetensors`) |
| Generation with adapter | PASS | 8.1 s; mean absolute pixel difference vs. no adapter (same seed) 17.55 / 255 |

The pixel difference only shows that the adapter is loaded and changes the output. It says nothing about quality:
100 steps on 8 images is far too little to learn a concept.

Peak training VRAM (3.18 GB) was well under the conservative 6 GB estimate in the registry, thanks to
precomputed latents and text embeddings, an fp16 UNet and gradient checkpointing.
