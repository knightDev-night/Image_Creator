"""Provider factory. Heavy ML imports happen lazily inside the diffusers providers."""

from __future__ import annotations

from .base import ImageGenerator, LoraTrainer


def get_generator(model_family: str, device: str) -> ImageGenerator:
    if model_family == "demo":
        from .demo import DemoImageGenerator

        return DemoImageGenerator()
    from .diffusers_generator import DiffusersImageGenerator

    return DiffusersImageGenerator(device=device)


def get_trainer(model_family: str, device: str) -> LoraTrainer:
    if model_family == "demo":
        from .demo import DemoLoraTrainer

        return DemoLoraTrainer()
    from .diffusers_lora import DiffusersLoraTrainer

    return DiffusersLoraTrainer(device=device)
