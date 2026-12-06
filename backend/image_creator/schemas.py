"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

T = TypeVar("T")

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
Sampler = Literal["euler_a", "euler", "dpmpp_2m", "ddim"]


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


# ----------------------------------------------------------------------------- health / models
class WorkerStatus(BaseModel):
    online: bool
    worker_id: str | None = None
    runtime: str | None = None
    device: str | None = None
    current_job_id: str | None = None
    last_seen_at: datetime | None = None


class ModelReadiness(BaseModel):
    id: str
    ready: bool
    code: str | None = None
    message: str | None = None


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    api: Literal["ok"] = "ok"
    runtime: str
    simulated: bool = Field(description="True when the worker produces simulated (demo) output only.")
    worker: WorkerStatus
    models: list[ModelReadiness]
    hardware: dict[str, Any]
    storage: dict[str, Any]
    queue: dict[str, int]


class ModelOut(BaseModel):
    id: str
    name: str
    family: str
    installed: bool
    ready_for_inference: bool
    ready_for_training: bool
    readiness_code: str | None
    readiness_message: str | None
    training_readiness_message: str | None
    default_size: int
    download_gb: float
    min_vram_inference_gb: float
    min_vram_training_gb: float
    supports_training: bool
    simulated: bool
    notes: str


# ----------------------------------------------------------------------------- jobs
class ClearedOut(BaseModel):
    deleted_jobs: int
    deleted_images: int


class JobOut(ORMModel):
    id: str
    kind: Literal["generate", "train"]
    status: JobStatus
    progress: float
    message: str | None
    error_code: str | None
    error: str | None
    simulated: bool
    cancel_requested: bool
    result: dict[str, Any] | None
    label: str | None = Field(default=None, description="Prompt excerpt or adapter name")
    notes: list[str] = []
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


# ----------------------------------------------------------------------------- images
class ImageCreate(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str | None = Field(default=None, max_length=2000)
    model_id: str = Field(default="demo", max_length=80)
    adapter_id: str | None = Field(default=None, max_length=40)
    adapter_scale: float = Field(default=0.8, ge=0.0, le=1.5)
    width: int = Field(default=512, ge=256, le=2048)
    height: int = Field(default=512, ge=256, le=2048)
    num_images: int = Field(default=1, ge=1, le=8)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1, description="Omit for a random seed.")
    steps: int = Field(default=25, ge=1, le=150)
    guidance_scale: float = Field(default=7.0, ge=0.0, le=30.0)
    sampler: Sampler = "euler_a"
    visible_label: bool | None = Field(
        default=None, description="Stamp a visible 'AI-GENERATED' label on outputs. Default: the policy file's "
        "images.visible_label_default.")

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_8(cls, v: int) -> int:
        if v % 8:
            raise ValueError("must be a multiple of 8")
        return v

    @field_validator("prompt")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("prompt must not be blank")
        return v

    @model_validator(mode="after")
    def _pixels(self) -> ImageCreate:
        if self.width * self.height > 2048 * 2048:
            raise ValueError("width*height too large")
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prompt": "a watercolor lighthouse on a cliff at dawn",
                "negative_prompt": "blurry, low quality",
                "model_id": "demo",
                "width": 768,
                "height": 512,
                "num_images": 2,
                "seed": 1234,
                "steps": 25,
                "guidance_scale": 7,
            }
        }
    )


class ImageOut(ORMModel):
    id: str
    job_id: str
    prompt: str
    negative_prompt: str | None
    model_id: str
    adapter_id: str | None
    adapter_scale: float | None
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    sampler: str
    simulated: bool
    visible_label: bool
    prop_label: bool
    created_at: datetime
    file_url: str


# ----------------------------------------------------------------------------- datasets
class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=2000)
    trigger_word: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_\-]{1,60}$")
    rights_confirmed: bool = Field(description="I own these images or have permission to use them for training.")
    contains_real_person: bool = False
    consent_confirmed: bool = Field(default=False, description="Required when an identifiable real person is depicted.")


class DatasetOut(ORMModel):
    id: str
    name: str
    description: str | None
    trigger_word: str | None
    rights_confirmed: bool
    contains_real_person: bool
    consent_confirmed: bool
    image_count: int
    captioned_count: int
    total_bytes: int
    created_at: datetime


class DatasetImageOut(ORMModel):
    id: str
    dataset_id: str
    original_name: str
    caption: str
    width: int
    height: int
    size_bytes: int
    created_at: datetime
    file_url: str


class CaptionUpdate(BaseModel):
    caption: str = Field(max_length=1000)


class RejectedUpload(BaseModel):
    file_name: str
    reason: str


class ImportSummary(BaseModel):
    """What an upload (files or ZIP archives) did."""

    images_imported: int
    captions_matched: int
    missing_captions: list[str] = Field(description="Imported images with no description found")
    ambiguous_captions: list[str] = Field(description="Imported images with several possible caption files")
    duplicates: list[str] = Field(description="Skipped: the same image is already in the dataset")
    invalid: int = Field(description="Files rejected; see `rejected` for the reasons")


class UploadResult(BaseModel):
    accepted: list[DatasetImageOut]
    rejected: list[RejectedUpload]
    summary: ImportSummary


class ValidationIssue(BaseModel):
    level: Literal["error", "warning"]
    code: str
    message: str
    image_id: str | None = None


class DatasetValidation(BaseModel):
    ok: bool
    image_count: int
    captioned_count: int
    issues: list[ValidationIssue]


# ----------------------------------------------------------------------------- training
class TrainingRunCreate(BaseModel):
    dataset_id: str = Field(max_length=40)
    base_model_id: str = Field(default="demo", max_length=80)
    adapter_name: str = Field(min_length=1, max_length=100)
    resolution: int = Field(default=512, ge=256, le=1024)
    rank: int = Field(default=8, ge=1, le=128)
    alpha: int | None = Field(default=None, ge=1, le=256, description="Defaults to rank.")
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-2)
    max_train_steps: int = Field(default=800, ge=10, le=20000)
    batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=16)
    checkpoint_every: int = Field(default=200, ge=0, le=20000, description="0 disables intermediate checkpoints.")
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    mixed_precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    gradient_checkpointing: bool = True

    @field_validator("resolution")
    @classmethod
    def _res(cls, v: int) -> int:
        if v % 64:
            raise ValueError("must be a multiple of 64")
        return v

    @field_validator("rank")
    @classmethod
    def _rank(cls, v: int) -> int:
        if v not in (1, 2, 4, 8, 16, 32, 64, 128):
            raise ValueError("must be a power of two between 1 and 128")
        return v


class CheckpointOut(ORMModel):
    id: str
    step: int
    loss: float | None
    size_bytes: int
    created_at: datetime


class TrainingRunOut(BaseModel):
    id: str
    dataset_id: str
    base_model_id: str
    adapter_name: str
    config: dict[str, Any]
    adapter_id: str | None
    created_at: datetime
    job: JobOut
    checkpoints: list[CheckpointOut]


class RunLogs(BaseModel):
    lines: list[str]
    total_lines: int


# ----------------------------------------------------------------------------- adapters
class AdapterOut(ORMModel):
    id: str
    name: str
    base_model_id: str
    run_id: str | None
    trigger_word: str | None
    rank: int
    size_bytes: int
    simulated: bool
    is_active: bool
    created_at: datetime


class PolicyOut(BaseModel):
    """What the policy file (policy.json) currently enforces."""

    usage: str
    rules: list[str]
    limitations: str
    require_rights_confirmation: bool
    require_consent_for_real_person: bool
    safety_checker: bool
    visible_label_default: bool
    metadata_label: bool
