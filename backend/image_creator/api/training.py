"""LoRA training runs."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from ..config import get_settings
from ..errors import APIError, not_found
from ..orm import Dataset, Job, TrainingRun
from ..registry import MODELS, readiness
from ..schemas import CheckpointOut, ErrorResponse, Page, RunLogs, TrainingRunCreate, TrainingRunOut
from ..services.datasets import validate_dataset
from ..services.jobs import as_utc, create_job, job_out, request_cancel
from ..storage import disk_free_gb, run_log_path
from .deps import AuthDep, PageDep, SessionDep
from .system import runtime_context

router = APIRouter(prefix="/training-runs", tags=["training"], dependencies=[AuthDep])

# Rough size of an SD1.5 attention-only LoRA in fp32: ~0.8 MB per rank unit.
_MB_PER_RANK = 0.8


def run_out(run: TrainingRun) -> TrainingRunOut:
    return TrainingRunOut(
        id=run.id, dataset_id=run.dataset_id, base_model_id=run.base_model_id, adapter_name=run.adapter_name,
        config=run.config, adapter_id=run.adapter_id, created_at=as_utc(run.created_at),  # type: ignore[arg-type]
        job=job_out(run.job),
        checkpoints=[CheckpointOut.model_validate(c) for c in run.checkpoints],
    )


def _get(session: SessionDep, run_id: str) -> TrainingRun:
    run = session.get(TrainingRun, run_id)
    if run is None:
        raise not_found("Training run")
    return run


@router.post(
    "",
    response_model=TrainingRunOut,
    status_code=202,
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
               507: {"model": ErrorResponse}},
    summary="Validate and queue a LoRA training run",
)
def create_run(body: TrainingRunCreate, session: SessionDep) -> TrainingRunOut:
    s = get_settings()
    ds = session.get(Dataset, body.dataset_id)
    if ds is None:
        raise APIError(422, "unknown_dataset", "Dataset not found.")
    spec = MODELS.get(body.base_model_id)
    if spec is None:
        raise APIError(422, "unknown_model", f"Unknown model '{body.base_model_id}'.")
    if not spec.supports_training:
        raise APIError(422, "training_unsupported", f"LoRA training is not supported for {spec.name}.")
    if spec.family != "demo" and body.resolution > spec.default_size:
        raise APIError(422, "invalid_settings",
                       f"Resolution above {spec.default_size}px is not supported for {spec.name}.")

    validation = validate_dataset(ds, body.resolution)
    if not validation.ok:
        raise APIError(422, "dataset_invalid", "Dataset failed validation.",
                       [i.model_dump() for i in validation.issues if i.level == "error"])

    hw, runtime = runtime_context(session)
    ok, code, msg = readiness(body.base_model_id, "training", hw, runtime)
    if not ok:
        raise APIError(503 if code in ("model_missing", "ml_deps_missing", "runtime_demo") else 422,
                       code or "model_not_ready", msg or "Model not ready for training.")

    # Storage: final adapter + every intermediate checkpoint + safety margin.
    n_ckpt = body.max_train_steps // body.checkpoint_every if body.checkpoint_every else 0
    need_gb = (n_ckpt + 1) * body.rank * _MB_PER_RANK / 1024
    free = disk_free_gb()
    if free - need_gb < s.min_free_disk_gb:
        raise APIError(507, "insufficient_storage",
                       f"Need ~{need_gb:.2f} GB plus a {s.min_free_disk_gb} GB reserve; {free:.1f} GB free.")

    busy = session.scalar(select(func.count(Job.id)).where(Job.kind == "train", Job.status.in_(["queued", "running"])))
    if busy:
        raise APIError(409, "training_busy", "Another training run is queued or running. Cancel it or wait.")

    config = body.model_dump()
    config["alpha"] = body.alpha or body.rank
    config["seed"] = body.seed if body.seed is not None else secrets.randbelow(2**32)
    config["trigger_word"] = ds.trigger_word
    job = create_job(session, "train", {"config": config}, simulated=spec.family == "demo")
    run = TrainingRun(job_id=job.id, dataset_id=ds.id, base_model_id=spec.id, adapter_name=body.adapter_name.strip(),
                      config=config)
    run.job = job
    session.add(run)
    session.flush()
    job.params = {**job.params, "run_id": run.id}
    if spec.family == "demo":
        job.params["policy_notes"] = ["Demo model: training is simulated and the adapter contains no weights."]
    session.commit()
    return run_out(run)


@router.get("", response_model=Page[TrainingRunOut], summary="List training runs")
def list_runs(session: SessionDep, page: PageDep, dataset_id: str | None = None) -> Page[TrainingRunOut]:
    q = select(TrainingRun)
    if dataset_id:
        q = q.where(TrainingRun.dataset_id == dataset_id)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(TrainingRun.created_at.desc()).limit(page.limit).offset(page.offset)).all()
    return Page(items=[run_out(r) for r in rows], total=total, limit=page.limit, offset=page.offset)


@router.get("/{run_id}", response_model=TrainingRunOut, responses={404: {"model": ErrorResponse}},
            summary="Get a training run with job status and checkpoints")
def get_run(run_id: str, session: SessionDep) -> TrainingRunOut:
    return run_out(_get(session, run_id))


@router.post("/{run_id}/cancel", response_model=TrainingRunOut, status_code=202, summary="Cancel a training run")
def cancel_run(run_id: str, session: SessionDep) -> TrainingRunOut:
    run = _get(session, run_id)
    request_cancel(session, run.job)
    session.refresh(run)
    return run_out(run)


@router.get("/{run_id}/logs", response_model=RunLogs, summary="Tail the training log")
def run_logs(run_id: str, session: SessionDep, tail: Annotated[int, Query(ge=1, le=2000)] = 200) -> RunLogs:
    _get(session, run_id)
    path = run_log_path(run_id)
    if not path.is_file():
        return RunLogs(lines=[], total_lines=0)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return RunLogs(lines=lines[-tail:], total_lines=len(lines))


@router.get("/{run_id}/checkpoints", response_model=list[CheckpointOut], summary="List checkpoints for a run")
def run_checkpoints(run_id: str, session: SessionDep) -> list[CheckpointOut]:
    return [CheckpointOut.model_validate(c) for c in _get(session, run_id).checkpoints]
