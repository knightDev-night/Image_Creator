"""Health, model registry and policy endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from .. import __version__
from ..config import get_settings
from ..hardware import HardwareInfo, detect_hardware, hardware_from_dict
from ..policy import load_policy
from ..registry import MODELS, is_installed, readiness
from ..schemas import HealthOut, ModelOut, ModelReadiness, PolicyOut
from ..services.jobs import live_worker, queue_counts, worker_status
from ..storage import disk_free_gb
from .deps import AuthDep, SessionDep

router = APIRouter(tags=["system"])


def runtime_context(session: SessionDep) -> tuple[HardwareInfo, str]:
    """Hardware + runtime as reported by the live worker; falls back to a CUDA-free local probe."""
    hb = live_worker(session)
    if hb and isinstance(hb.info, dict) and "hardware" in hb.info:
        return hardware_from_dict(hb.info["hardware"]), hb.runtime
    return detect_hardware(use_torch=False), get_settings().runtime


@router.get("/health", response_model=HealthOut, summary="Backend, worker and model readiness (no auth)")
def health(session: SessionDep) -> HealthOut:
    hw, runtime = runtime_context(session)
    worker = worker_status(session)
    models = []
    for mid in MODELS:
        ok, code, msg = readiness(mid, "inference", hw, runtime)
        models.append(ModelReadiness(id=mid, ready=ok, code=code, message=msg))
    free = disk_free_gb()
    degraded = not worker.online or free < get_settings().min_free_disk_gb
    return HealthOut(
        status="degraded" if degraded else "ok",
        version=__version__,
        runtime=runtime,
        simulated=runtime == "demo",
        worker=worker,
        models=models,
        hardware=hw.to_dict(),
        storage={"free_gb": round(free, 2), "min_free_gb": get_settings().min_free_disk_gb},
        queue=queue_counts(session),
    )


@router.get("/models", response_model=list[ModelOut], dependencies=[AuthDep], summary="List base models")
def list_models(session: SessionDep) -> list[ModelOut]:
    hw, runtime = runtime_context(session)
    out = []
    for spec in MODELS.values():
        ok_i, code, msg = readiness(spec.id, "inference", hw, runtime)
        ok_t, _, msg_t = readiness(spec.id, "training", hw, runtime)
        out.append(ModelOut(
            id=spec.id, name=spec.name, family=spec.family, installed=is_installed(spec.id),
            ready_for_inference=ok_i, ready_for_training=ok_t and spec.supports_training,
            readiness_code=code, readiness_message=msg, training_readiness_message=msg_t,
            default_size=spec.default_size, download_gb=spec.download_gb,
            min_vram_inference_gb=spec.min_vram_inference_gb, min_vram_training_gb=spec.min_vram_training_gb,
            supports_training=spec.supports_training, simulated=spec.family == "demo", notes=spec.notes,
        ))
    return out


@router.get("/policy", response_model=PolicyOut, summary="Content and training policy (no auth)")
def policy() -> PolicyOut:
    p = load_policy()
    return PolicyOut(usage=p.summary.usage, rules=p.summary.rules, limitations=p.summary.limitations,
                     require_rights_confirmation=p.training.require_rights_confirmation,
                     require_consent_for_real_person=p.training.require_consent_for_real_person,
                     safety_checker=p.images.safety_checker, visible_label_default=p.images.visible_label_default,
                     metadata_label=p.images.metadata_label)
