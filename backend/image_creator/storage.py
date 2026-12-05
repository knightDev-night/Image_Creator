"""Local file storage helpers with path-traversal protection."""

from __future__ import annotations

import re
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

from .config import get_settings

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class UnsafePathError(ValueError):
    pass


def safe_join(root: Path, *parts: str) -> Path:
    """Join parts under root and guarantee the result stays inside root."""
    root = root.resolve()
    for p in parts:
        # Reject the same inputs on every OS: a backslash or drive letter is a separator/absolute path on Windows
        # but a plain character on Linux. Stored relative paths always use "/" and are split before they get here.
        if (not p or "\x00" in p or "\\" in p or PurePosixPath(p).is_absolute()
                or PureWindowsPath(p).is_absolute() or PureWindowsPath(p).drive):
            raise UnsafePathError("invalid path component")
    candidate = root.joinpath(*parts).resolve()
    if candidate != root and root not in candidate.parents:
        raise UnsafePathError("path escapes storage root")
    return candidate


def sanitize_filename(name: str, max_len: int = 80) -> str:
    base = Path(name).name  # drop any directory components
    base = _SAFE_NAME.sub("_", base).strip("._") or "file"
    return base[:max_len]


def disk_free_gb(path: Path | None = None) -> float:
    target = path or get_settings().data_dir
    return shutil.disk_usage(target).free / (1024**3)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def image_path(file_name: str) -> Path:
    return safe_join(get_settings().images_dir, file_name)


def dataset_dir(dataset_id: str) -> Path:
    return safe_join(get_settings().datasets_dir, dataset_id)


def dataset_image_path(dataset_id: str, file_name: str) -> Path:
    return safe_join(get_settings().datasets_dir, dataset_id, file_name)


def checkpoint_path(rel_path: str) -> Path:
    return safe_join(get_settings().checkpoints_dir, *Path(rel_path).parts)


def adapter_path(rel_path: str) -> Path:
    return safe_join(get_settings().adapters_dir, *Path(rel_path).parts)


def run_log_path(run_id: str) -> Path:
    return safe_join(get_settings().logs_dir / "runs", f"{sanitize_filename(run_id)}.log")
