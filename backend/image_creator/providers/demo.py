"""Demo providers: deterministic procedural output for running without a GPU or model weights.

Everything produced here is marked simulated: images get a burned-in 'SIMULATED' badge and metadata,
adapters contain only a JSON manifest (no weights) and are flagged simulated in the database.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time

from PIL import Image, ImageDraw, ImageFilter

from .base import (
    GeneratedOutput,
    GenerationRequest,
    ImageGenerator,
    LoraTrainer,
    TrainingCallbacks,
    TrainingRequest,
    TrainingResult,
)


def _render(prompt: str, seed: int, width: int, height: int) -> Image.Image:
    digest = int(hashlib.sha256(f"{seed}:{prompt}".encode()).hexdigest()[:16], 16)
    rng = random.Random(digest)
    base_hue = rng.random()

    def hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
        i = int(h * 6) % 6
        f = h * 6 - int(h * 6)
        p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
        r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
        return int(r * 255), int(g * 255), int(b * 255)

    # Small canvas, then upscale + blur: fast and smooth.
    sw, sh = max(16, width // 4), max(16, height // 4)
    img = Image.new("RGB", (sw, sh), hsv(base_hue, 0.5, 0.25))
    draw = ImageDraw.Draw(img)
    for y in range(sh):
        c = hsv((base_hue + y / sh * 0.15) % 1, 0.55, 0.2 + 0.5 * y / sh)
        draw.line([(0, y), (sw, y)], fill=c)
    for _ in range(rng.randint(6, 14)):
        cx, cy = rng.uniform(0, sw), rng.uniform(0, sh)
        r = rng.uniform(min(sw, sh) * 0.05, min(sw, sh) * 0.35)
        col = hsv((base_hue + rng.uniform(-0.2, 0.2)) % 1, rng.uniform(0.4, 0.9), rng.uniform(0.5, 1.0))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    for _ in range(rng.randint(2, 5)):
        pts = [(x, sh * (0.5 + 0.25 * math.sin(x / sw * math.tau * rng.uniform(0.5, 2) + rng.random() * 6)))
               for x in range(0, sw + 1, 2)]
        draw.line(pts, fill=hsv((base_hue + 0.5) % 1, 0.3, 0.95), width=max(2, sw // 40))
    img = img.resize((width, height), Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=max(3, min(width, height) // 80))
    )
    return img


class DemoImageGenerator(ImageGenerator):
    simulated = True

    def generate(self, req: GenerationRequest, progress):  # type: ignore[no-untyped-def,override]
        outputs: list[GeneratedOutput] = []
        total = req.num_images * req.steps
        done = 0
        for i in range(req.num_images):
            seed = req.seed + i
            # Simulate step latency so progress/cancel can be exercised (~1.5 s per image).
            for _ in range(req.steps):
                time.sleep(min(0.05, 1.5 / max(req.steps, 1)))
                done += 1
                progress(done / total, f"Image {i + 1}/{req.num_images} (simulated)")
            outputs.append(GeneratedOutput(image=_render(req.prompt, seed, req.width, req.height), seed=seed))
        return outputs


class DemoLoraTrainer(LoraTrainer):
    simulated = True

    def train(self, req: TrainingRequest, cb: TrainingCallbacks) -> TrainingResult:
        cb.log("DEMO MODE: no model weights are loaded and no real training happens.")
        cb.log(f"Simulating {req.max_train_steps} steps on {len(req.images)} images at {req.resolution}px, "
               f"rank={req.rank}, lr={req.learning_rate}.")
        rng = random.Random(req.seed)
        loss = 0.25
        delay = min(0.05, 15.0 / max(req.max_train_steps, 1))
        for step in range(1, req.max_train_steps + 1):
            time.sleep(delay)
            loss = max(0.02, loss * 0.997 + rng.uniform(-0.01, 0.01))
            cb.progress(step / req.max_train_steps, f"Step {step}/{req.max_train_steps} (simulated)")
            if step % 25 == 0 or step == req.max_train_steps:
                cb.log(f"step={step} loss={loss:.4f} (simulated)")
            if req.checkpoint_every and step % req.checkpoint_every == 0 and step < req.max_train_steps:
                ck = req.checkpoints_dir / f"step-{step:06d}"
                ck.mkdir(parents=True, exist_ok=True)
                (ck / "SIMULATED_CHECKPOINT.json").write_text(
                    json.dumps({"simulated": True, "step": step, "loss": loss}), encoding="utf-8"
                )
                cb.checkpoint(step, ck, loss)
        req.adapter_out_dir.mkdir(parents=True, exist_ok=True)
        (req.adapter_out_dir / "SIMULATED_ADAPTER.json").write_text(
            json.dumps(
                {"simulated": True, "note": "Demo-mode adapter. Contains no weights.", "rank": req.rank,
                 "steps": req.max_train_steps, "base_model_id": req.base_model_id},
                indent=2,
            ),
            encoding="utf-8",
        )
        return TrainingResult(adapter_dir=req.adapter_out_dir, final_loss=loss, steps=req.max_train_steps)
