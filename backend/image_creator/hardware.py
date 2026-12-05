"""Hardware discovery. Never imports torch unless it is installed; falls back to nvidia-smi."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache


@dataclass
class GpuInfo:
    name: str
    total_vram_gb: float
    source: str


@dataclass
class HardwareInfo:
    torch_installed: bool
    diffusers_installed: bool
    peft_installed: bool
    cuda_available: bool
    gpus: list[GpuInfo]

    @property
    def best_vram_gb(self) -> float:
        return max((g.total_vram_gb for g in self.gpus), default=0.0)

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["best_vram_gb"] = self.best_vram_gb
        return d


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _nvidia_smi() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, _, mem = line.rpartition(",")
        try:
            gpus.append(GpuInfo(name=name.strip(), total_vram_gb=round(float(mem) / 1024, 2), source="nvidia-smi"))
        except ValueError:
            continue
    return gpus


@lru_cache
def detect_hardware(use_torch: bool = False) -> HardwareInfo:
    """Probe hardware. The API process passes use_torch=False so it never creates a CUDA context;
    the worker passes True and publishes the result in its heartbeat."""
    torch_ok = _has("torch")
    gpus: list[GpuInfo] = []
    cuda = False
    if torch_ok and use_torch:
        try:
            import torch

            cuda = bool(torch.cuda.is_available())
            if cuda:
                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    gpus.append(GpuInfo(name=p.name, total_vram_gb=round(p.total_memory / 1024**3, 2), source="torch"))
        except Exception:  # noqa: BLE001 - hardware probing must never crash startup
            cuda = False
    if not gpus:
        gpus = _nvidia_smi()
        if not use_torch:
            cuda = torch_ok and bool(gpus)  # best guess without touching CUDA
    return HardwareInfo(
        torch_installed=torch_ok,
        diffusers_installed=_has("diffusers"),
        peft_installed=_has("peft"),
        cuda_available=cuda,
        gpus=gpus,
    )


def hardware_from_dict(d: dict[str, object]) -> HardwareInfo:
    gpus = [GpuInfo(**g) for g in d.get("gpus", [])]  # type: ignore[arg-type,union-attr]
    return HardwareInfo(
        torch_installed=bool(d.get("torch_installed")),
        diffusers_installed=bool(d.get("diffusers_installed")),
        peft_installed=bool(d.get("peft_installed")),
        cuda_available=bool(d.get("cuda_available")),
        gpus=gpus,
    )
