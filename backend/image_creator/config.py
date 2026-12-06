"""Application configuration, loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="IMAGE_CREATOR_",
        env_file=(PROJECT_ROOT / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Server ---
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    log_level: str = "INFO"

    # --- Storage ---
    data_dir: Path = PROJECT_ROOT / "data"
    database_url: str | None = None  # defaults to sqlite in data_dir

    # --- Auth ---
    # When false, requests without a key are accepted. Only for isolated local dev.
    require_auth: bool = True
    # Optional server-side pepper mixed into key hashes. Keep it in the environment, never in git.
    api_key_pepper: str = ""

    # --- Worker / runtime ---
    # "demo": simulated outputs, no GPU needed. "diffusers": real local inference/training.
    runtime: Literal["demo", "diffusers"] = "demo"
    worker_poll_seconds: float = 1.0
    worker_heartbeat_timeout_seconds: float = 15.0
    device: str = "auto"  # auto | cuda | cpu

    # --- Limits ---
    max_upload_mb: int = 20
    max_dataset_images: int = 500
    min_dataset_images: int = 5
    min_image_side: int = 256
    max_image_side: int = 8192
    max_images_per_request: int = 8
    max_generation_side: int = 2048
    min_free_disk_gb: float = 5.0
    # ZIP dataset imports: archive size, total unpacked size, number of files.
    max_zip_mb: int = 1024
    max_zip_extract_mb: int = 4096
    max_zip_files: int = 10000

    # --- Content rules ---
    # JSON file with every rule the app enforces (prompt rules, training attestations, safety checker, labels).
    # Relative paths are resolved from the project folder. A missing file means no rules.
    policy_file: Path = Path("policy.json")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip().startswith("["):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @property
    def policy_path(self) -> Path:
        return self.policy_file if self.policy_file.is_absolute() else PROJECT_ROOT / self.policy_file

    @property
    def db_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'image_creator.db').as_posix()}"

    # Separate, clearly named directories. Base model weights are never written by training.
    @property
    def images_dir(self) -> Path:
        return self.data_dir / "outputs" / "images"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def base_models_dir(self) -> Path:
        return self.data_dir / "models" / "base"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "models" / "checkpoints"

    @property
    def adapters_dir(self) -> Path:
        return self.data_dir / "models" / "adapters"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.images_dir,
            self.datasets_dir,
            self.base_models_dir,
            self.checkpoints_dir,
            self.adapters_dir,
            self.logs_dir / "runs",
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir = s.data_dir.resolve()
    s.ensure_dirs()
    return s
