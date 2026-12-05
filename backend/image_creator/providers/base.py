"""Provider interfaces. Implementations: demo (simulated) and diffusers (real local inference/training)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


class JobCancelled(Exception):
    """Raised by providers when the job's cancel flag is observed."""


class ProviderError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# (fraction 0..1, message) -> None ; raises JobCancelled when cancellation was requested.
ProgressFn = Callable[[float, str], None]
LogFn = Callable[[str], None]


@dataclass
class GenerationRequest:
    model_id: str
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    num_images: int
    seed: int
    steps: int
    guidance_scale: float
    sampler: str
    adapter_path: Path | None = None
    adapter_scale: float = 0.8


@dataclass
class GeneratedOutput:
    image: Image.Image
    seed: int


class ImageGenerator(ABC):
    simulated: bool = False

    @abstractmethod
    def generate(self, req: GenerationRequest, progress: ProgressFn) -> list[GeneratedOutput]: ...

    def unload(self) -> None:  # noqa: B027 - optional hook
        """Free model memory (e.g. before training)."""


@dataclass
class TrainingImage:
    path: Path
    caption: str


@dataclass
class TrainingRequest:
    base_model_id: str
    images: list[TrainingImage]
    resolution: int
    rank: int
    alpha: int
    learning_rate: float
    max_train_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    checkpoint_every: int
    seed: int
    mixed_precision: str
    gradient_checkpointing: bool
    checkpoints_dir: Path
    adapter_out_dir: Path


@dataclass
class TrainingCallbacks:
    progress: ProgressFn
    log: LogFn
    # (step, path_of_checkpoint_dir, loss) -> None
    checkpoint: Callable[[int, Path, float | None], None]


@dataclass
class TrainingResult:
    adapter_dir: Path
    final_loss: float | None
    steps: int
    extra: dict[str, object] = field(default_factory=dict)


class LoraTrainer(ABC):
    simulated: bool = False

    @abstractmethod
    def train(self, req: TrainingRequest, cb: TrainingCallbacks) -> TrainingResult: ...
